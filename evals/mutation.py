"""
Mutation testing: does the test suite actually CATCH bugs?

Coverage only says a line RAN during tests. A test with no assertions gives 100%
coverage and catches nothing. So we plant small bugs ("mutants") one at a time
and check whether the tests fail. Mutation score = mutants caught / total.

This is how we prove the agent's tests are useful, not just coverage-gaming.
(For real repos, use a full tool like `mutmut` or `cosmic-ray`.)
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from testwriter.sandbox import Sandbox


def mutation_score(project: Path, mutants_file: Path, test_files: list[str],
                   source: str | None = None) -> dict:
    mutants = json.loads(Path(mutants_file).read_text(encoding="utf-8"))["mutants"]
    results = []
    for m in mutants:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "proj"
            shutil.copytree(project, copy, ignore=shutil.ignore_patterns(".testwriter", "__pycache__"))
            target = copy / m["file"]
            code = target.read_text(encoding="utf-8")
            if code.count(m["old"]) != 1:
                raise ValueError(f"mutant text must appear exactly once in {m['file']}: {m['old']!r}")
            target.write_text(code.replace(m["old"], m["new"]), encoding="utf-8")
            run = Sandbox(copy, source=source, timeout=60).run_tests(test_files)
            results.append({**m, "killed": not run.ok})
    killed = sum(r["killed"] for r in results)
    return {"killed": killed, "total": len(results),
            "score": round(100 * killed / len(results), 1) if results else 0.0,
            "survivors": [f"{r['file']}: {r['old']} -> {r['new']}" for r in results if not r["killed"]]}
