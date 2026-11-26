"""
The orchestrator. This part is a plain, predictable WORKFLOW (normal Python).
Only the inner "write tests for this one file" part is the AGENT (LLM decides).

    measure baseline coverage
      -> pick files below target, lowest coverage first
        -> for each file: run a FRESH agent (small context, cheaper, no confusion)
        -> run that file's tests; quarantine them if they still fail
      -> measure final coverage
    -> write report (before/after table, possible bugs, cost)

Splitting "workflow" from "agent" like this is a key design idea: use the LLM only
where judgement is needed, and plain code everywhere else.
"""
from __future__ import annotations

import ast
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from core import Agent

from .prompts import SYSTEM_PROMPT, task_prompt
from .sandbox import GENERATED_PREFIX, Sandbox, compress_lines
from .tools import build_tools


@dataclass
class FileResult:
    file: str
    before: float
    after: float
    test_file: str
    status: str            # done | quarantined | skipped
    agent_steps: int = 0
    stopped_reason: str = ""
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    agent_summary: str = ""


@dataclass
class Report:
    project: str
    target: int
    before_total: float
    after_total: float = 0.0
    files: list[FileResult] = field(default_factory=list)
    before_files: dict = field(default_factory=dict)
    after_files: dict = field(default_factory=dict)
    tests_passed: int = 0
    tests_failed: int = 0
    tests_xfailed: int = 0
    possible_bugs: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def generated_test_name(source_file: str) -> str:
    stem = Path(source_file).with_suffix("").as_posix().replace("/", "_")
    if stem.startswith("src_"):
        stem = stem[4:]
    clean = "".join(c if c.isalnum() else "_" for c in stem.lower())
    return f"{GENERATED_PREFIX}{clean}.py"


def run(project: str | Path, llm, target: int = 80, max_files: int | None = None,
        only: list[str] | None = None, max_steps: int = 20, source: str | None = None,
        verbose: bool = True) -> Report:
    t0 = time.time()
    sb = Sandbox(project, source=source)
    out_dir = sb.root / ".testwriter"
    out_dir.mkdir(exist_ok=True)

    log = print if verbose else (lambda *a, **k: None)
    if hasattr(llm, "ping"):
        log(f"Checking the model connection ({getattr(llm, 'model', '?')}) ...")
        llm.ping()  # raises LLMSetupError with a clear hint if .env is wrong
    log(f"Measuring baseline coverage for {sb.root.name} (source: {sb.source}) ...")
    baseline = sb.coverage()
    report = Report(project=str(sb.root), target=target, before_total=baseline["total"],
                    before_files=baseline["files"])
    log(f"Baseline: {baseline['total']}%")

    # Pick files: below target, has code, lowest coverage first.
    candidates = []
    for f in sb.source_files():
        if only and f not in only:
            continue
        info = baseline["files"].get(f, {"percent": 0.0, "missing": []})
        if (sb.root / f).read_text(encoding="utf-8").strip() == "" or _is_trivial(sb.root / f):
            continue
        if info["percent"] < target:
            candidates.append((info["percent"], f, info))
    candidates.sort()
    if max_files:
        candidates = candidates[:max_files]

    for percent, f, info in candidates:
        module = sb.module_name(f)
        test_file = generated_test_name(f)
        log(f"\n▶ {f}  ({percent}% -> goal {target}%)  writing {test_file}")

        agent = Agent(
            llm=llm,
            tools=build_tools(sb),
            system_prompt=SYSTEM_PROMPT.format(test_filename=test_file, target=target,
                                               module=module),
            max_steps=max_steps,
            trace_dir=out_dir / "traces",
            verbose=verbose,
        )
        res = agent.run(task_prompt(f, module, percent, compress_lines(info["missing"]), target))

        fr = FileResult(file=f, before=percent, after=percent, test_file=test_file,
                        status="done", agent_steps=len(res.steps),
                        stopped_reason=res.stopped_reason, seconds=round(res.seconds, 1),
                        input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                        agent_summary=res.answer.strip())
        report.input_tokens += res.input_tokens
        report.output_tokens += res.output_tokens

        # Guardrail: never leave a red test suite behind. Code checks this, not the LLM.
        path = sb.tests_dir / test_file
        if not path.exists():
            fr.status = "skipped"
            log("  agent did not write a test file")
        else:
            check = sb.run_tests([path.relative_to(sb.root).as_posix()])
            if not check.ok:
                qdir = out_dir / "quarantine"
                qdir.mkdir(exist_ok=True)
                shutil.move(str(path), qdir / test_file)
                fr.status = "quarantined"
                log(f"  tests still failing -> moved to .testwriter/quarantine/{test_file}")
            else:
                log(f"  ✓ {check.passed} passed, {check.xfailed} xfailed")
        report.files.append(fr)

    # Final measurement over the whole suite.
    final = sb.coverage()
    report.after_total = final["total"]
    report.after_files = final["files"]
    for fr in report.files:
        fr.after = final["files"].get(fr.file, {}).get("percent", fr.before)

    gen = sb.test_files(generated_only=True)
    if gen:
        r = sb.run_tests(gen)
        report.tests_passed, report.tests_failed, report.tests_xfailed = r.passed, r.failed, r.xfailed
    report.possible_bugs = find_possible_bugs(sb.root / t for t in gen)

    report.seconds = round(time.time() - t0, 1)
    if hasattr(llm, "cost"):
        report.cost_usd = round(llm.cost(report.input_tokens, report.output_tokens), 4)

    (out_dir / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"\nCoverage: {report.before_total}% -> {report.after_total}%")
    log(f"Report: {out_dir / 'report.md'}")
    return report


def _is_trivial(path: Path) -> bool:
    """Skip files with no executable code (e.g. an __init__.py with only a docstring)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    body = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    return not body


def find_possible_bugs(paths) -> list[dict]:
    """Find tests the agent marked @pytest.mark.xfail(reason="POSSIBLE BUG: ...")."""
    bugs = []
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == "xfail":
                    for kw in dec.keywords:
                        if (kw.arg == "reason" and isinstance(kw.value, ast.Constant)
                                and "POSSIBLE BUG" in str(kw.value.value).upper()):
                            bugs.append({"test": f"{Path(path).name}::{node.name}",
                                         "reason": kw.value.value})
    return bugs


def render_markdown(r: Report) -> str:
    lines = [
        "# Test Writer Agent report", "",
        f"**Project:** `{Path(r.project).name}`  ",
        f"**Coverage:** {r.before_total}% → **{r.after_total}%** (target {r.target}%)  ",
        f"**Generated tests:** {r.tests_passed} passed, {r.tests_failed} failed, "
        f"{r.tests_xfailed} marked as possible bugs  ",
        f"**Time:** {r.seconds}s · **Tokens:** {r.input_tokens:,} in / {r.output_tokens:,} out"
        + (f" · **Cost:** ${r.cost_usd}" if r.cost_usd else ""), "",
        "## Coverage per file", "",
        "| File | Before | After | Status | Agent steps |",
        "|---|---:|---:|---|---:|",
    ]
    worked = {fr.file: fr for fr in r.files}
    for f, info in sorted(r.after_files.items()):
        before = r.before_files.get(f, {}).get("percent", 0.0)
        fr = worked.get(f)
        lines.append(f"| `{f}` | {before}% | {info['percent']}% | "
                     f"{fr.status if fr else 'not needed'} | {fr.agent_steps if fr else '-'} |")
    lines += ["", "## Possible bugs found", ""]
    if r.possible_bugs:
        lines += [f"- `{b['test']}`: {b['reason']}" for b in r.possible_bugs]
    else:
        lines.append("None flagged.")
    quarantined = [fr for fr in r.files if fr.status == "quarantined"]
    if quarantined:
        lines += ["", "## Quarantined test files", "",
                  "These still failed after the agent finished, so they were moved to "
                  "`.testwriter/quarantine/` instead of being left in your test suite.", ""]
        lines += [f"- `{fr.test_file}`" for fr in quarantined]
    lines += ["", "## Agent summaries", ""]
    for fr in r.files:
        lines += [f"### `{fr.file}`", "", "```", fr.agent_summary or "(no summary)", "```", ""]
    return "\n".join(lines)
