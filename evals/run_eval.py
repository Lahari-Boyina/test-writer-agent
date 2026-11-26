"""
End-to-end evaluation on sample_project.

    python evals/run_eval.py          # uses your real LLM from .env
    python evals/run_eval.py --demo   # uses the scripted reference run (no API key)

It checks four things and prints a scorecard:
  1. Coverage gain        (before -> after)
  2. Test health          (generated tests all pass, nothing quarantined)
  3. Mutation score       (do the tests catch planted bugs? human tests vs. with agent)
  4. Bug detection        (did the agent flag the real bug hidden in pricing.py?)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.mutation import mutation_score  # noqa: E402
from testwriter.runner import run  # noqa: E402
from testwriter.sandbox import Sandbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use the scripted reference agent")
    ap.add_argument("--target", type=int, default=80)
    args = ap.parse_args()

    if args.demo:
        from evals.reference_script import reference_llm
        llm = reference_llm()
    else:
        from core import LLM
        llm = LLM()

    # Work on a fresh copy so the original sample stays at its starting coverage.
    run_dir = ROOT / "evals" / "runs" / time.strftime("%Y%m%d-%H%M%S")
    project = run_dir / "sample_project"
    shutil.copytree(ROOT / "sample_project", project,
                    ignore=shutil.ignore_patterns(".testwriter", "__pycache__", "test_gen_*"))

    from core import LLMSetupError
    try:
        report = run(project, llm, target=args.target, verbose=True)
    except LLMSetupError as e:
        print(f"\nSTOPPED: problem with the AI model setup.\n  {e}")
        shutil.rmtree(run_dir, ignore_errors=True)
        sys.exit(1)

    sb = Sandbox(project)
    human = [t for t in sb.test_files() if t not in sb.test_files(generated_only=True)]
    print("\nRunning mutation tests (12 planted bugs, twice)...")
    mut_before = mutation_score(project, ROOT / "evals" / "mutants.json", human)
    mut_after = mutation_score(project, ROOT / "evals" / "mutants.json", sb.test_files())

    found_bug = any("bulk" in b["reason"].lower() or "50" in b["reason"]
                    for b in report.possible_bugs)
    quarantined = [f.file for f in report.files if f.status == "quarantined"]

    results = {
        "mode": "demo (scripted)" if args.demo else f"llm: {getattr(llm, 'model', '?')}",
        "coverage_before": report.before_total,
        "coverage_after": report.after_total,
        "target_met": report.after_total >= args.target,
        "generated_tests_passed": report.tests_passed,
        "generated_tests_failed": report.tests_failed,
        "possible_bugs_flagged": report.tests_xfailed,
        "quarantined_files": quarantined,
        "mutation_score_human_tests": mut_before["score"],
        "mutation_score_with_agent_tests": mut_after["score"],
        "surviving_mutants": mut_after["survivors"],
        "found_planted_bug": found_bug,
        "seconds": report.seconds,
        "input_tokens": report.input_tokens,
        "output_tokens": report.output_tokens,
        "cost_usd": report.cost_usd,
        "run_folder": str(run_dir.relative_to(ROOT)),
    }
    (run_dir / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    ok = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    print("\n================ SCORECARD ================")
    print(f"Mode:            {results['mode']}")
    print(f"Coverage:        {report.before_total}% -> {report.after_total}%   "
          f"[{ok(results['target_met'])}: target {args.target}%]")
    print(f"Test health:     {report.tests_passed} passed, {report.tests_failed} failed, "
          f"{len(quarantined)} quarantined   [{ok(report.tests_failed == 0 and not quarantined)}]")
    print(f"Mutation score:  {mut_before['score']}% (human tests) -> "
          f"{mut_after['score']}% (with agent tests)   "
          f"[{ok(mut_after['score'] >= 80)}: goal 80%]")
    for s in mut_after["survivors"]:
        print(f"   survived: {s}")
    print(f"Planted bug:     {'found' if found_bug else 'missed'}   [{ok(found_bug)}]")
    print(f"Cost/time:       {report.input_tokens:,} in / {report.output_tokens:,} out tokens, "
          f"${report.cost_usd}, {report.seconds}s")
    print(f"Saved:           {results['run_folder']}/eval_results.json")


if __name__ == "__main__":
    main()
