"""Tests for the safety rules and the pytest/coverage plumbing."""
import os

import pytest

from testwriter.sandbox import Sandbox, _parse_pytest_summary, compress_lines


def test_finds_package_and_source_files(project):
    sb = Sandbox(project)
    assert sb.source == "shopkit"
    assert "shopkit/cart.py" in sb.source_files()
    assert not any("test" in f for f in sb.source_files())


def test_baseline_coverage(project):
    cov = Sandbox(project).coverage()
    assert 40 <= cov["total"] <= 45
    assert cov["files"]["shopkit/pricing.py"]["missing"]  # has uncovered lines


def test_cannot_read_outside_project(project):
    with pytest.raises(PermissionError):
        Sandbox(project).read_file("../../etc/passwd")


@pytest.mark.parametrize("name", ["test_cart.py", "../shopkit/cart.py", "conftest.py",
                                  "test_gen_Bad-Name.py", "test_gen_x.txt"])
def test_can_only_write_generated_test_files(project, name):
    with pytest.raises(PermissionError):
        Sandbox(project).write_test_file(name, "x = 1\n")


def test_existing_human_tests_are_untouched(project):
    before = (project / "tests" / "test_cart.py").read_text(encoding="utf-8")
    sb = Sandbox(project)
    sb.write_test_file("test_gen_cart.py", "def test_ok():\n    assert True\n")
    assert (project / "tests" / "test_cart.py").read_text(encoding="utf-8") == before


def test_syntax_errors_are_rejected_before_saving(project):
    with pytest.raises(SyntaxError, match="line 1"):
        Sandbox(project).write_test_file("test_gen_x.py", "def broken(:\n")
    assert not (project / "tests" / "test_gen_x.py").exists()


def test_run_tests_reports_pass_and_fail(project):
    sb = Sandbox(project)
    sb.write_test_file("test_gen_x.py",
                       "import pytest\n"
                       "def test_a(): assert 1 == 1\n"
                       "def test_b(): assert 1 == 2\n"
                       "@pytest.mark.xfail(strict=True)\n"
                       "def test_c(): assert False\n")
    r = sb.run_tests(["tests/test_gen_x.py"])
    assert (r.passed, r.failed, r.xfailed) == (1, 1, 1) and not r.ok


def test_counts_survive_the_projects_own_pytest_config(project):
    """Regression: a project's pytest.ini with addopts = -qq once broke our counting."""
    (project / "pytest.ini").write_text("[pytest]\naddopts = -qq\n", encoding="utf-8")
    sb = Sandbox(project)
    sb.write_test_file("test_gen_x.py",
                       "import pytest\n"
                       "def test_a(): assert True\n"
                       "def test_b(): assert False\n"
                       "@pytest.mark.xfail(strict=True)\n"
                       "def test_c(): assert True\n")   # strict xfail that passes = XPASS
    r = sb.run_tests(["tests/test_gen_x.py"])
    assert (r.passed, r.failed, r.xpassed) == (1, 1, 1) and not r.ok


def test_import_errors_count_as_errors(project):
    sb = Sandbox(project)
    sb.write_test_file("test_gen_x.py", "from shopkit.nothing import x\ndef test_a(): pass\n")
    r = sb.run_tests(["tests/test_gen_x.py"])
    assert r.errors >= 1 and not r.ok


def test_infinite_loops_time_out(project):
    sb = Sandbox(project, timeout=3)
    sb.write_test_file("test_gen_loop.py", "def test_loop():\n    while True: pass\n")
    r = sb.run_tests(["tests/test_gen_loop.py"])
    assert r.timed_out and not r.ok


def test_secrets_are_hidden_from_generated_tests(project, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-super-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-secret")
    sb = Sandbox(project)
    sb.write_test_file("test_gen_env.py",
                       "import os\n"
                       "def test_no_secrets():\n"
                       "    assert 'LLM_API_KEY' not in os.environ\n"
                       "    assert 'GITHUB_TOKEN' not in os.environ\n")
    assert sb.run_tests(["tests/test_gen_env.py"]).ok
    assert os.environ["LLM_API_KEY"] == "sk-super-secret"  # our own process unchanged


def test_helpers():
    assert compress_lines([3, 4, 5, 9, 10, 15]) == "3-5, 9-10, 15"
    assert compress_lines([]) == "none"
    assert _parse_pytest_summary("2 failed, 10 passed, 1 xfailed in 0.2s") == (10, 2, 0, 1, 0)
