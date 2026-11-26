"""
The tools the LLM can call. Each one is a thin wrapper around Sandbox that
turns results into SHORT, readable text, because the LLM reads every word
(and you pay for every word).
"""
from __future__ import annotations

from pathlib import Path

from core import Tool

from .sandbox import Sandbox, compress_lines


def build_tools(sb: Sandbox) -> list[Tool]:

    def read_file(path: str) -> str:
        return sb.read_file(path)

    def list_test_files() -> str:
        files = sb.test_files()
        return "\n".join(files) if files else "No test files yet."

    def write_test_file(filename: str, content: str) -> str:
        path = sb.write_test_file(Path(filename).name, content)
        return f"Saved {path.relative_to(sb.root).as_posix()} ({len(content.splitlines())} lines). Now run it with run_tests."

    def run_tests(filename: str) -> str:
        # Accept "test_gen_x.py" or "tests/test_gen_x.py": models send both.
        rel = (sb.tests_dir / Path(filename).name).relative_to(sb.root).as_posix()
        r = sb.run_tests([rel])
        head = (f"passed={r.passed} failed={r.failed} errors={r.errors} "
                f"xfailed={r.xfailed} xpassed={r.xpassed}")
        if r.timed_out:
            return f"TIMEOUT: tests took longer than {sb.timeout}s. Remove slow or looping tests.\n{head}"
        if r.ok:
            return f"ALL GOOD. {head}"
        # Only the failure section is useful to the model; skip the noise.
        out = r.output
        cut = max(out.find("= FAILURES ="), out.find("= ERRORS ="))
        details = out[cut:] if cut != -1 else out
        return f"SOME TESTS FAILED. {head}\n\n{details[-3500:]}"

    def measure_coverage(file: str) -> str:
        cov = sb.coverage()
        info = cov["files"].get(file)
        if info is None:
            return f"ERROR: {file} is not a source file. Source files: {', '.join(cov['files'])}"
        return (f"{file}: {info['percent']}% covered. "
                f"Uncovered lines: {compress_lines(info['missing'])}. "
                f"(Whole project: {cov['total']}%)")

    return [
        Tool("read_file", "Read a file from the project, with line numbers. Use it for the "
             "source file you are testing, its imports, and existing tests.",
             {"type": "object", "properties": {"path": {"type": "string",
              "description": "Path relative to project root, e.g. shopkit/cart.py"}},
              "required": ["path"]}, read_file),
        Tool("list_test_files", "List the existing test files in the project.",
             {"type": "object", "properties": {}}, list_test_files),
        Tool("write_test_file",
             "Create or overwrite a pytest file in the tests folder. The name MUST start with "
             "test_gen_ (e.g. test_gen_cart.py). Always send the COMPLETE file content.",
             {"type": "object", "properties": {
                 "filename": {"type": "string"}, "content": {"type": "string"}},
              "required": ["filename", "content"]}, write_test_file, max_output_chars=500),
        Tool("run_tests", "Run one test file with pytest. Returns counts and failure details.",
             {"type": "object", "properties": {"filename": {"type": "string",
              "description": "e.g. test_gen_cart.py"}}, "required": ["filename"]}, run_tests),
        Tool("measure_coverage",
             "Run ALL tests under coverage and report the percent covered and the uncovered "
             "line numbers for one source file.",
             {"type": "object", "properties": {"file": {"type": "string",
              "description": "Source file path, e.g. shopkit/cart.py"}}, "required": ["file"]},
             measure_coverage),
    ]
