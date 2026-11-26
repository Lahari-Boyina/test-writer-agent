"""
Everything that touches the target project goes through this class.

Safety rules it enforces (these are NOT left to the LLM):
  1. The agent can READ files only inside the project folder.
  2. The agent can WRITE only new test files named tests/test_gen_*.py.
     It can never edit your source code or your hand-written tests.
  3. Tests run in a subprocess with a timeout, so an infinite loop can't hang us.
  4. The subprocess gets an environment WITHOUT your API keys/tokens, so
     generated test code can't read or leak them.

Note: generated tests are still arbitrary code running on your machine.
For untrusted repos, run the whole agent inside Docker (see README).
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GENERATED_PREFIX = "test_gen_"
_GENERATED_NAME = re.compile(r"^test_gen_[a-z0-9_]+\.py$")
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)
_SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "node_modules", "build",
              "dist", ".tox", ".mypy_cache", ".pytest_cache", ".testwriter", "site-packages"}


@dataclass
class TestRun:
    passed: int
    failed: int
    errors: int
    xfailed: int
    xpassed: int
    output: str
    timed_out: bool = False
    returncode: int = 0

    @property
    def ok(self) -> bool:
        # pytest's exit code is the source of truth: 0 means everything passed.
        return (self.returncode == 0 and self.failed == 0 and self.errors == 0
                and not self.timed_out)


class Sandbox:
    def __init__(self, project_root: str | Path, source: str | None = None,
                 tests_dir: str = "tests", timeout: int = 120):
        self.root = Path(project_root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"project folder not found: {self.root}")
        self.tests_dir = self.root / tests_dir
        self.tests_dir.mkdir(parents=True, exist_ok=True)
        # What to measure coverage on: a package name like "shopkit", or "." for everything.
        self.source = source or self._guess_source()
        self.timeout = timeout
        self._check_dependencies()

    def _check_dependencies(self):
        """Fail fast with a clear message instead of silently reporting 0% coverage."""
        missing = []
        for module in ("pytest", "coverage"):
            p = subprocess.run([sys.executable, "-c", f"import {module}"],
                               capture_output=True, text=True)
            if p.returncode != 0:
                missing.append(module)
        if missing:
            raise RuntimeError(
                f"Missing package(s): {', '.join(missing)} for {sys.executable}\n"
                f"Fix: activate your virtual environment, then run:\n"
                f"    python -m pip install -r requirements.txt")

    # ------------------------------------------------------------------ helpers
    def _guess_source(self) -> str:
        for candidate in [self.root / "src", self.root]:
            if not candidate.is_dir():
                continue
            pkgs = [p.name for p in candidate.iterdir()
                    if p.is_dir() and (p / "__init__.py").exists()
                    and p.name not in _SKIP_DIRS and p.name != self.tests_dir.name]
            if len(pkgs) == 1:
                return str((candidate / pkgs[0]).relative_to(self.root))
        return "."

    def _safe_path(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise PermissionError(f"{rel} is outside the project folder")
        return path

    def _clean_env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"  # Windows: avoid crashes printing ₹ etc.
        env["PYTHONUTF8"] = "1"
        # Make `import yourpackage` work from the project root (and src/ layouts).
        extra = [str(self.root)] + ([str(self.root / "src")] if (self.root / "src").is_dir() else [])
        env["PYTHONPATH"] = os.pathsep.join(extra + [env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        return env

    def _run(self, args: list[str], extra_env: dict | None = None) -> tuple[int, str, bool]:
        env = self._clean_env() | (extra_env or {})
        try:
            p = subprocess.run([sys.executable, *args], cwd=self.root, env=env,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=self.timeout)
            return p.returncode, p.stdout + p.stderr, False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else ""
            return -1, out + f"\nTIMEOUT after {self.timeout}s", True

    # -------------------------------------------------------------- read side
    def source_files(self) -> list[str]:
        base = self.root if self.source == "." else self.root / self.source
        files = []
        for p in sorted(base.rglob("*.py")):
            rel = p.relative_to(self.root)
            if set(rel.parts) & _SKIP_DIRS or rel.parts[0] == self.tests_dir.name:
                continue
            if p.name.startswith("test_") or p.name == "conftest.py" or p.name == "setup.py":
                continue
            files.append(rel.as_posix())
        return files

    def read_file(self, rel: str) -> str:
        path = self._safe_path(rel)
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {rel}")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(f"{i:4d} | {line}" for i, line in enumerate(lines, 1))

    def module_name(self, rel: str) -> str:
        """shopkit/pricing.py -> shopkit.pricing ; src/pkg/a.py -> pkg.a"""
        parts = list(Path(rel).with_suffix("").parts)
        if parts and parts[0] == "src":
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    def test_files(self, generated_only: bool = False) -> list[str]:
        files = sorted(self.tests_dir.rglob("test_*.py"))
        if generated_only:
            files = [f for f in files if f.name.startswith(GENERATED_PREFIX)]
        return [f.relative_to(self.root).as_posix() for f in files]

    # ------------------------------------------------------------- write side
    def write_test_file(self, filename: str, content: str) -> Path:
        name = Path(filename).name
        if not _GENERATED_NAME.match(name):
            raise PermissionError(
                f"'{filename}' not allowed. Test files must be named test_gen_<something>.py "
                "(lowercase letters, digits, underscores).")
        try:
            ast.parse(content)
        except SyntaxError as e:
            raise SyntaxError(f"your test file has a syntax error on line {e.lineno}: {e.msg}")
        path = self.tests_dir / name
        path.write_text(content, encoding="utf-8")
        return path

    # --------------------------------------------------------------- run side
    def run_tests(self, test_files: list[str] | None = None) -> TestRun:
        targets = test_files or [self.tests_dir.relative_to(self.root).as_posix()]
        for t in targets:
            self._safe_path(t)
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "results.xml"
            code, out, timed_out = self._run(
                ["-m", "pytest", *targets, "-rfEx", "--tb=short", "-p", "no:cacheprovider",
                 "--color=no", f"--junitxml={junit}"])
            # Counts come from pytest's machine-readable JUnit XML, not from parsing the
            # printed text, because a project's own pytest.ini (e.g. addopts = -q) changes
            # how the text looks.
            counts = _parse_junit(junit) if junit.exists() else _parse_pytest_summary(out)
        return TestRun(*counts, output=out, timed_out=timed_out, returncode=code)

    def coverage(self, test_files: list[str] | None = None) -> dict:
        """Run the tests under coverage.py. Returns
        {"total": 43.9, "files": {"shopkit/cart.py": {"percent": 57.1, "missing": [12, 13]}}}"""
        with tempfile.TemporaryDirectory() as tmp:
            data_file = Path(tmp) / ".coverage"
            json_file = Path(tmp) / "cov.json"
            env = {"COVERAGE_FILE": str(data_file)}
            targets = test_files or [self.tests_dir.relative_to(self.root).as_posix()]
            self._run(["-m", "coverage", "run", f"--source={self.source}", "-m", "pytest",
                       *targets, "-q", "-p", "no:cacheprovider"], env)
            self._run(["-m", "coverage", "json", "-o", str(json_file), "-q"], env)
            if not json_file.exists():
                return {"total": 0.0, "files": {f: {"percent": 0.0, "missing": []}
                                                for f in self.source_files()}}
            data = json.loads(json_file.read_text(encoding="utf-8"))
        files = {}
        for path, info in data["files"].items():
            rel = (Path(path).resolve().relative_to(self.root) if Path(path).is_absolute() else Path(path)).as_posix()
            files[rel] = {"percent": round(info["summary"]["percent_covered"], 1),
                          "missing": info["missing_lines"]}
        for f in self.source_files():  # files never imported by any test count as 0%
            files.setdefault(f, {"percent": 0.0, "missing": []})
        return {"total": round(data["totals"]["percent_covered"], 1), "files": files}


def _parse_junit(path: Path) -> tuple[int, int, int, int, int]:
    """Count passed / failed / errors / xfailed / xpassed from pytest's --junitxml file."""
    import xml.etree.ElementTree as ET

    passed = failed = errors = xfailed = xpassed = 0
    for case in ET.parse(path).iter("testcase"):
        failure, error, skipped = case.find("failure"), case.find("error"), case.find("skipped")
        if failure is not None:
            if (failure.get("message") or "").startswith("[XPASS"):
                xpassed += 1  # strict xfail that unexpectedly passed
            else:
                failed += 1
        elif error is not None:
            errors += 1       # includes import errors during collection
        elif skipped is not None:
            if skipped.get("type") == "pytest.xfail":
                xfailed += 1
        else:
            passed += 1
    return passed, failed, errors, xfailed, xpassed


def _parse_pytest_summary(out: str) -> tuple[int, int, int, int, int]:
    """Fallback: pull counts from pytest's last line, e.g. '3 failed, 10 passed in 0.2s'."""
    counts = {"passed": 0, "failed": 0, "error": 0, "xfailed": 0, "xpassed": 0}
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    for n, word in re.findall(r"(\d+) (passed|failed|errors?|xfailed|xpassed)", tail):
        counts["error" if word.startswith("error") else word] += int(n)
    if not any(counts.values()) and ("error" in out.lower() or "Traceback" in out):
        counts["error"] = 1  # e.g. import error during collection
    return (counts["passed"], counts["failed"], counts["error"],
            counts["xfailed"], counts["xpassed"])


def compress_lines(lines: list[int]) -> str:
    """[3,4,5,9,10,15] -> '3-5, 9-10, 15' (shorter for the LLM to read)."""
    if not lines:
        return "none"
    out, start, prev = [], lines[0], lines[0]
    for n in lines[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(f"{start}-{prev}" if start != prev else str(start))
        if n is not None:
            start = prev = n
    return ", ".join(out)
