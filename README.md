# 🧪 Test Writer Agent

An AI agent that **reads Python code, writes pytest tests, runs them, fixes the
failures, and reports coverage before and after**. It also flags code that looks
buggy instead of writing tests that hide the bug.

It's built **from scratch** (no agent framework) so every part of the agent loop is
visible and explained. It works with **any OpenAI-compatible LLM**, including free
ones (Ollama, Groq, Gemini).

```
$ python evals/run_eval.py          # real run, openai/gpt-oss-120b on Groq

▶ shopkit/pricing.py  (21.1% -> goal 80%)
  [1] read_file  [2] write_test_file  [3] run_tests -> 1 FAILED
  [4] write_test_file (fixed)  [5] run_tests -> ALL GOOD
  [6] measure_coverage -> 100%
  ✓ 21 passed, 1 xfailed (flagged as POSSIBLE BUG)
▶ shopkit/cart.py  (57.1% -> goal 80%)
  [3-5] (model sent a malformed tool call; asking it to retry) x3
  [6] write_test_file  [7] run_tests -> ALL GOOD
...
Coverage: 42.7% -> 100.0%
```

## Results on the sample project

Real run with **`openai/gpt-oss-120b` on Groq's free tier** (one run; LLM output varies
from run to run):

| Metric | Hand-written tests | + Agent tests |
|---|---:|---:|
| Line coverage | 42.7% | **100%** |
| Mutation score (planted bugs caught) | 8.3% (1/12) | **83.3% (10/12)** |
| Generated tests | — | **57 passing, 0 failing**, 2 marked as possible bugs |
| Planted bug (`bulk_discount_percent(50)` returns 5% instead of 10%) | missed | **found** |
| Cost / time | — | $0 (free tier) · 62k input + 7k output tokens · ~9 min |

What the log shows the agent doing on its own:
- **Fixed 4 of its own failing tests** (in 2 rewrites) after reading pytest's error output.
- **Recovered from 4 malformed tool calls**: the provider rejected broken JSON, the agent
  explained the problem to the model, and the next attempt worked.
- **Flagged the planted bug** with `@pytest.mark.xfail(reason="POSSIBLE BUG: ...")`
  instead of writing a test that matches the wrong behaviour.

**The 2 planted bugs it missed** were both exact-boundary cases: no test used a price of
exactly `0`, and no test removed exactly the quantity in the cart. That's a known weak
spot for AI-written tests, and the reason this project measures mutation score
instead of trusting coverage alone.

Reproduce: `python evals/run_eval.py` (real model) or `python evals/run_eval.py --demo`
(scripted, no API key).

## How it works

```
runner.py (plain Python workflow)
  measure coverage → pick low-coverage files → for each file:
      ┌── agent (LLM decides) ─────────────────────────────────┐
      │ read_file → write_test_file → run_tests → fix → repeat │
      │ → measure_coverage → stop when target reached          │
      └────────────────────────────────────────────────────────┘
      re-run tests; quarantine if still failing
  → final coverage → report.md
```

| Part | File |
|---|---|
| LLM client (any OpenAI-compatible API, retries, cost) | `core/llm.py` |
| Agent loop from scratch (tools, self-correction, step limit, tracing) | `core/agent.py` |
| Safety sandbox (read/write limits, timeouts, secrets stripped) | `testwriter/sandbox.py` |
| Agent tools | `testwriter/tools.py` |
| System prompt | `testwriter/prompts.py` |
| Workflow + report | `testwriter/runner.py` |
| Mutation-testing eval | `evals/` |

**Full step-by-step explanation: [BUILD_GUIDE.md](BUILD_GUIDE.md)**

## Safety

Enforced in code, not just in the prompt:
- Writes **only** `tests/test_gen_*.py`. It never touches your source code or your own tests.
- Reads only inside the project folder.
- Tests run in a subprocess with a timeout, **with API keys and tokens removed** from the environment.
- Test files that still fail are moved to `.testwriter/quarantine/`, so your suite stays green.

Generated tests are still code running on your machine. Use Docker for untrusted repos.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env                       # Windows: copy .env.example .env
                                           # then choose Ollama / Groq / Gemini / OpenAI

python -m testwriter sample_project --baseline-only    # see coverage (no LLM needed)
python -m testwriter sample_project --target 80        # run the agent
cat sample_project/.testwriter/report.md
```

On your own repo:

```bash
python -m testwriter path/to/repo --source mypackage --target 80 --max-files 3
```

To reset the sample project afterwards: `rm sample_project/tests/test_gen_*.py`.

| Option | Meaning |
|---|---|
| `--target 80` | coverage goal per file |
| `--source pkg` | package to measure (auto-detected if there's one) |
| `--max-files N` | only the N least-covered files |
| `--only a.py b.py` | only these files |
| `--max-steps 20` | agent step limit per file |

## Testing and evaluation

```bash
python -m pytest                    # 40 tests for the agent itself, no API key needed
python evals/run_eval.py --demo     # full pipeline with a scripted LLM
python evals/run_eval.py            # full pipeline with your LLM -> scorecard
```

The eval checks **coverage gain**, **test health**, **mutation score** (do the tests
catch planted bugs?), and **bug detection** (does it find the real bug?).

## Troubleshooting

The agent checks the model connection before doing any work and stops with a clear
message if something is wrong.

| Message | Fix |
|---|---|
| `Could not connect to http://localhost:11434` | Ollama isn't running. Start it, or switch `.env` to Groq/Gemini |
| `Model '...' was not found` | Run `python -m core.list_models` and copy a name into `LLM_MODEL` |
| `The API key was rejected` | Check `LLM_API_KEY` in `.env` |
| `(model sent a malformed tool call; asking it to retry)` | Normal. The agent tells the model and it tries again |
| `Missing package(s): pytest` | Activate `.venv`, then `python -m pip install -r requirements.txt` |

## Limitations and next steps

- **Exact boundaries are the weak spot.** Both bugs that survived the real run were
  off-by-one boundary changes. Next step: a prompt rule plus a check that every
  `<`, `<=`, `>`, `>=` in the code has a test at the exact boundary value.
- **Models sometimes send malformed tool calls** when a whole test file goes into one
  JSON argument. The agent recovers, but each retry costs time and tokens.
- Code with network, database or UI dependencies needs mocking. Smaller models struggle with that.
- Generated tests run real code on your machine. Use Docker for untrusted repos.
- Next: GitHub Action that comments the report on pull requests; compare models; Docker sandbox.
