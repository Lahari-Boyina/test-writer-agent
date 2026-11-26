"""Command line entry point:

    python -m testwriter sample_project --target 80
    python -m testwriter path/to/repo --source mypackage --max-files 3
    python -m testwriter sample_project --baseline-only     # no LLM needed
"""
import argparse
import sys

from .sandbox import Sandbox, compress_lines


def main(argv=None):
    p = argparse.ArgumentParser(prog="testwriter", description="AI agent that writes pytest tests.")
    p.add_argument("project", help="path to the Python project to test")
    p.add_argument("--target", type=int, default=80, help="coverage goal per file (default 80)")
    p.add_argument("--source", help="package/folder to measure, e.g. mypackage (auto-detected)")
    p.add_argument("--max-files", type=int, help="only work on the N least-covered files")
    p.add_argument("--only", nargs="*", help="only these source files, e.g. shopkit/cart.py")
    p.add_argument("--max-steps", type=int, default=20, help="agent step limit per file")
    p.add_argument("--baseline-only", action="store_true", help="just show current coverage")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.baseline_only:
        sb = Sandbox(args.project, source=args.source)
        cov = sb.coverage()
        print(f"Total coverage: {cov['total']}%")
        for f, info in sorted(cov["files"].items()):
            print(f"  {info['percent']:5.1f}%  {f}   missing: {compress_lines(info['missing'])}")
        return 0

    from core import LLM, LLMSetupError
    from .runner import run

    try:
        llm = LLM()
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    try:
        report = run(args.project, llm, target=args.target, max_files=args.max_files,
                     only=args.only, max_steps=args.max_steps, source=args.source,
                     verbose=not args.quiet)
    except LLMSetupError as e:
        print(f"\nSTOPPED: problem with the AI model setup.\n  {e}")
        return 1
    return 0 if report.tests_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
