"""Full runs of the orchestrator with a scripted LLM (no API key needed)."""
from pathlib import Path

import pytest

from core import LLMSetupError
from core.testing import ScriptedLLM, call, say
from evals.mutation import mutation_score
from evals.reference_script import reference_llm
from testwriter.runner import find_possible_bugs, run, generated_test_name
from testwriter.sandbox import Sandbox

ROOT = Path(__file__).resolve().parents[1]


def test_reference_run_reaches_target_and_finds_bug(project):
    report = run(project, reference_llm(), target=80, verbose=False)
    assert report.before_total < 45
    assert report.after_total >= 80
    assert report.tests_failed == 0
    assert all(f.status == "done" for f in report.files)
    assert any("bulk_discount_percent" in b["reason"] for b in report.possible_bugs)
    assert (project / ".testwriter" / "report.md").exists()
    assert (project / ".testwriter" / "report.json").exists()


def test_generated_tests_catch_planted_bugs(project):
    run(project, reference_llm(), target=80, verbose=False)
    sb = Sandbox(project)
    result = mutation_score(project, ROOT / "evals" / "mutants.json", sb.test_files())
    assert result["score"] >= 80, result["survivors"]


def test_failing_tests_are_quarantined_not_left_in_suite(project):
    bad = "def test_wrong():\n    assert 1 == 2\n"
    llm = ScriptedLLM([
        call("write_test_file", 1, filename="test_gen_shopkit_pricing.py", content=bad),
        say("gave up"),
    ])
    report = run(project, llm, target=80, only=["shopkit/pricing.py"], verbose=False)
    assert report.files[0].status == "quarantined"
    assert not (project / "tests" / "test_gen_shopkit_pricing.py").exists()
    assert (project / ".testwriter" / "quarantine" / "test_gen_shopkit_pricing.py").exists()
    assert Sandbox(project).run_tests().ok  # suite is still green


def test_files_already_above_target_are_skipped(project):
    report = run(project, ScriptedLLM([]), target=10, verbose=False)
    assert report.files == []


def test_helpers(tmp_path):
    assert generated_test_name("shopkit/cart.py") == "test_gen_shopkit_cart.py"
    assert generated_test_name("src/pkg/sub/a.py") == "test_gen_pkg_sub_a.py"
    f = tmp_path / "test_gen_x.py"
    f.write_text('import pytest\n@pytest.mark.xfail(reason="POSSIBLE BUG: off by one")\n'
                 'def test_a(): pass\n@pytest.mark.xfail(reason="flaky")\ndef test_b(): pass\n', encoding="utf-8")
    assert find_possible_bugs([f]) == [{"test": "test_gen_x.py::test_a",
                                        "reason": "POSSIBLE BUG: off by one"}]


def test_bad_model_setup_stops_before_any_work(project):
    class BrokenLLM(ScriptedLLM):
        def ping(self):
            raise LLMSetupError("Model 'x' was not found")
    with pytest.raises(LLMSetupError):
        run(project, BrokenLLM([]), verbose=False)
    assert not list((project / "tests").glob("test_gen_*.py"))


def test_run_tests_tool_accepts_a_path_or_a_name(project):
    from testwriter.tools import build_tools
    tools = {t.name: t.fn for t in build_tools(Sandbox(project))}
    tools["write_test_file"]("tests/test_gen_x.py", "def test_a():\n    assert True\n")
    assert tools["run_tests"]("tests/test_gen_x.py").startswith("ALL GOOD")
    assert tools["run_tests"]("test_gen_x.py").startswith("ALL GOOD")
