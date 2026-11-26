# Building the Test Writer Agent, step by step

This guide explains how this project is built, in the order you would build it
yourself. Each step says **what** we build, **why** it is built that way, and how to
**try it**. Read it alongside the code; every step points to a file.

---

## Step 0: What we are building (and the one idea that matters most)

The agent takes a Python project, finds files with low test coverage, writes pytest
tests for them, runs the tests, fixes the ones that fail, and reports coverage before
and after. Along the way it also flags code that looks buggy.

The most important design idea is this:

> **Use the LLM only where judgement is needed. Use plain code everywhere else.**

So the project has two layers:

| Layer | Who decides | What it does | File |
|---|---|---|---|
| **Workflow** (outer) | Normal Python | Measure coverage, pick files, check results, write report | `testwriter/runner.py` |
| **Agent** (inner) | The LLM | Read code, write tests, react to failures, decide when done | `core/agent.py` + `testwriter/tools.py` |

Measuring coverage or checking whether tests pass doesn't need intelligence, so code
does it. It is faster, free, and never "hallucinates". Writing tests and deciding
*why* a test failed does need judgement, so the LLM does that.

```
                ┌────────────────── runner.py (workflow) ───────────────────┐
                │ 1. measure baseline coverage                              │
                │ 2. pick files below target (lowest first)                 │
                │ 3. for each file ──► NEW agent ──┐                        │
                │                                  ▼                        │
                │      ┌──────────── agent loop (LLM decides) ─────────┐    │
                │      │ read_file → write_test_file → run_tests ──┐   │    │
                │      │      ▲                                    │   │    │
                │      │      └── fix test / mark POSSIBLE BUG ◄───┘   │    │
                │      │ measure_coverage → enough? → final summary    │    │
                │      └───────────────────────────────────────────────┘    │
                │ 4. re-run that file's tests; quarantine if still red      │
                │ 5. measure final coverage, write report                   │
                └───────────────────────────────────────────────────────────┘
```

---

## Step 1: Set up and choose an LLM

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env
```

**Why one client for every provider:** Ollama, Groq, Gemini and OpenAI all support
the *OpenAI-compatible Chat Completions API*. So we use the `openai` Python package
and only change `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. That means no vendor
lock-in and no code change to switch models.

**Free options:** Ollama (runs locally, totally free), Groq or Gemini free tiers.
Pick a model that supports **tool calling**. Small models (≤7B) work for the sample
project but make more mistakes on real code. A bigger model makes the agent noticeably
better.

---

## Step 2: The LLM client (`core/llm.py`)

**Goal:** one function: *messages + tool list in → text and/or tool calls out.*

How **tool calling** works:
1. We send the conversation **and** a list of tools, each described by a name, a
   description and a JSON Schema of its arguments.
2. The model replies either with normal text (final answer), or with a **tool call**:
   `{"name": "run_tests", "arguments": "{\"filename\": \"test_gen_x.py\"}"}`.
3. **The model never runs anything itself.** Our code runs the tool and sends back
   the result.

What the client handles for you:
- **Only retrying errors that can fix themselves.** Every error is sorted into one of three groups (`classify_error`):

  | Error | What we do | Why |
  |---|---|---|
  | Rate limit (429), server error (5xx), timeout, connection drop | Retry with exponential backoff (1s, 2s, 4s) | Temporary. Waiting usually fixes it |
  | Wrong model name (404), bad key (401) | Stop at once with a clear hint (`LLMSetupError`) | Retrying the same wrong setting can never work |
  | Provider says the tool call's JSON was broken (400) | Hand it to the agent (`ToolCallFormatError`) | Re-sending the same request gives the same broken output. The model has to be told |

- **A pre-flight check** (`ping`). The runner makes one tiny call before starting, so a
  wrong URL, key or model name fails in seconds instead of after minutes of retries.
- **Broken JSON from the model.** Small models sometimes produce invalid arguments.
  Instead of crashing, we pass the broken text on so the agent can tell the model.
- **Token counting and cost.** Every response includes token usage, which we add up for the report.

**Try it:** `tests/test_llm_client.py` starts a fake OpenAI-compatible server on your
machine and checks a full request → tool call → result → answer round trip.

---

## Step 3: The agent loop, from scratch (`core/agent.py`)

This is the heart of every agent, and it's only about 100 lines:

```python
messages = [system_prompt, user_task]
for step in range(max_steps):
    resp = llm.chat(messages, tool_schemas)
    if not resp.tool_calls:          # no tool requested = final answer
        return resp.content
    messages.append(assistant_message_with_tool_calls)
    for call in resp.tool_calls:
        output = run_tool(call)      # our code runs it
        messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
# out of steps -> stop safely
```

The design decisions you should be able to explain in an interview:

| Decision | Why |
|---|---|
| **Tool errors become text, not exceptions** (`_execute`) | The model reads `ERROR: ...` and fixes its own mistake. This is *self-correction*, and it's why agents beat one-shot prompts. |
| **`max_steps`** | Without it, a confused model can loop forever and burn money. |
| **Truncate tool output** (`max_output_chars`) | Pytest output can be huge. Long context costs more and confuses the model. |
| **Unknown tool / bad arguments handled** | Models sometimes invent tools or skip required args. |
| **Malformed tool calls: tell the model, warm up the temperature** | When the provider rejects broken JSON, the loop adds a message explaining the problem and retries at temperature 0.4 (instead of 0) so the next attempt comes out different. After 3 failures it gives up on that file. Found in a real run with `gpt-oss-120b` on Groq. |
| **`requires_approval` flag** | Human-in-the-loop for risky actions (denied by default). Not needed here, but reusable. |
| **Tracing to `.jsonl`** | Every LLM reply and tool call is logged so you can replay and debug a run. |

**Try it:** `tests/test_agent_loop.py` tests each behaviour with a scripted fake LLM.

---

## Step 4: A demo project with a planted bug (`sample_project/`)

A good demo needs a target where you *know* the right answer:

- `shopkit/`: a small e-commerce library (discounts, GST, cart, price parsing).
- Two weak hand-written tests give **42.7% coverage**.
- **One real bug is planted:** `bulk_discount_percent` uses `quantity > 50` but the
  docstring says "50 or more items get 10%". A good test writer should catch it.

```bash
python -m testwriter sample_project --baseline-only
```

---

## Step 5: The sandbox, or safety by code (`testwriter/sandbox.py`)

The agent writes **and runs** code on your machine, so safety rules are enforced in
Python, **not** just asked for in the prompt (a prompt is a request; code is a rule):

1. **Read only inside the project.** `_safe_path` blocks `../../etc/passwd`.
2. **Write only `tests/test_gen_*.py`.** The agent can never edit your source code or
   your hand-written tests.
3. **Syntax check before saving.** `ast.parse` rejects broken files with the line
   number, so the model gets a clear message.
4. **Timeout.** Tests run in a subprocess. `while True: pass` gets killed.
5. **No secrets.** The subprocess gets an environment with every variable containing
   KEY / TOKEN / SECRET / PASSWORD removed, so generated code can't read your API key.

**Read machine output, not human output.** Pass/fail counts come from pytest's
`--junitxml` report, and pytest's exit code decides whether tests passed. An early version
parsed the printed summary line, and it silently reported "0 passed" when a project's
own `pytest.ini` changed the output format. A regression test now guards against it
(`test_counts_survive_the_projects_own_pytest_config`). That's a good story for an interview.

Coverage is measured with `coverage.py` in a temp folder (no clutter in your project).
Files that no test imports are counted as 0%, so they aren't silently ignored.

> Generated tests are still arbitrary code. For untrusted repositories, run the whole
> thing inside a Docker container.

**Try it:** `tests/test_sandbox.py` tries to break every one of these rules.

---

## Step 6: The tools (`testwriter/tools.py`)

Five small tools, each a thin wrapper around the sandbox:

| Tool | Why the agent needs it |
|---|---|
| `read_file(path)` | See the code, **with line numbers**, so it can match "uncovered lines 25-31" |
| `list_test_files()` | Avoid duplicating existing tests |
| `write_test_file(filename, content)` | Save a complete test file |
| `run_tests(filename)` | See pass/fail counts and **only the failure section** of the output |
| `measure_coverage(file)` | Get the percent and uncovered lines like `11-15, 25-31` |

Tool design tips used here:
- **The description is a prompt.** The model chooses tools based on it, so be specific.
- **Return short, structured text.** `compress_lines` turns `[11,12,13,14,15]` into `11-15`.
- **Tell the model what to do next** ("Saved... Now run it with run_tests.").

---

## Step 7: The prompt (`testwriter/prompts.py`)

The system prompt gives the agent a **workflow**, **quality rules** and an
**output format**. The most important rule handles a failing test:

> a. Your test is wrong → fix the test.
> b. The code contradicts its own docstring → **POSSIBLE BUG**. Keep the correct
>    assertion and mark it `@pytest.mark.xfail(reason="POSSIBLE BUG: ...", strict=True)`.
> **Never change an assertion just to match behaviour you believe is wrong.**

Without this rule, an AI test writer just copies whatever the code does into the
asserts. You get 100% coverage, the tests pass, and they protect **bugs**. With the
rule, the agent turns into a bug finder. `strict=True` means that once someone fixes the
bug, the test reports XPASS and fails, reminding them to remove the marker.

Other rules: compute expected values **by hand from the spec** (not by calling the
code), test boundaries (0, 10, 50), use `pytest.raises` and `parametrize`, and keep
tests deterministic.

---

## Step 8: The orchestrator (`testwriter/runner.py`)

1. Measure baseline coverage.
2. Pick files below the target, **lowest coverage first**, skipping empty files.
3. For each file, build a **fresh agent** with a fresh conversation.
   - *Why fresh?* Context stays small (cheaper, faster) and one file's confusion
     doesn't leak into the next.
4. **Guardrail:** re-run that file's tests in code. If they still fail, the file is
   moved to `.testwriter/quarantine/`. **Your test suite is never left red.**
5. Measure final coverage, collect `POSSIBLE BUG` markers by parsing the test files
   with `ast`, add up tokens and cost, and write `.testwriter/report.md` and `report.json`.

---

## Step 9: Testing the agent without paying for an LLM (`core/testing.py`)

`ScriptedLLM` replays a fixed list of responses. With it you can test the loop, the
tools and the whole pipeline **offline, for free, and deterministically**.

`evals/reference_script.py` is a scripted run of what a good agent does on the sample
project, **including a mistake and the fix**:
1. It first writes a test expecting `bulk_discount_percent(50) == 10` with no marker. The test fails.
2. It reads the failure, compares it with the docstring, and rewrites the file with that test marked `POSSIBLE BUG`.

```bash
python -m pytest            # 40 tests for the agent itself
```

---

## Step 10: Evaluation, or proving the tests are useful (`evals/`)

Coverage alone can be gamed: a test with no `assert` still gives 100% coverage.
So we also use **mutation testing** (`evals/mutation.py`):

1. Plant one small bug ("mutant"), e.g. change `>=` to `>` (12 mutants in `evals/mutants.json`).
2. Run the tests. If they fail, the mutant is **killed** (good).
3. **Mutation score** = killed ÷ total.

```bash
python evals/run_eval.py --demo   # scripted run, no API key
python evals/run_eval.py          # your real LLM
```

Scorecard from the scripted demo run:

```
Coverage:        42.7% -> 100.0%   [PASS: target 80%]
Test health:     57 passed, 0 failed, 0 quarantined   [PASS]
Mutation score:  8.3% (human tests) -> 100.0% (with agent tests)   [PASS: goal 80%]
Planted bug:     found   [PASS]
```

> These numbers come from the **scripted** reference run. Your real LLM's numbers
> will differ; run it and put **your** numbers in your README. That's the point.

---

## Step 11: Run it on a real repository (the "30% → 80%" result)

```bash
python -m testwriter path/to/repo --source packagename --target 80 --max-files 3
```

How to pick a good repo:
- **Pure Python, no network or database** (utility libraries, parsers, CLI tools).
- **Small to medium**, with some tests already and coverage around 20–50%.
- Your own old college or side projects are perfect, and you can honestly say "I used it on my own code."

Start with `--max-files 2`, read the generated tests yourself, then scale up.
Check `.testwriter/report.md` and look at `.testwriter/traces/` when something odd happens.

---

## Step 12: Make it portfolio-ready

- [ ] Run on 1–2 real repos and put the **before/after table** in your README
- [ ] Report **mutation score**, not just coverage
- [ ] Show one **real bug it found** (even a small one is a great story)
- [ ] Record a 1-minute terminal demo (asciinema or a screen recording)
- [ ] Note the **cost and time** per file with your chosen model
- [ ] Stretch: a **GitHub Action** that runs it on every pull request and comments the report
- [ ] Stretch: compare two models (e.g. a local 7B vs a large hosted model) in a table

## Interview questions you should be ready for

1. **Why not just ask the LLM to write all the tests in one prompt?**
   It can't see whether they pass or what is uncovered. The loop gives it feedback
   (run → read errors → fix), which is what makes it an agent.
2. **How do you stop it from writing tests that just match buggy behaviour?**
   The prompt rule (expected values from the spec, POSSIBLE BUG markers) plus mutation
   testing to measure whether tests catch bugs.
3. **What if the agent breaks my code?**
   It can't. Writes are restricted in code to `tests/test_gen_*.py`.
4. **What if generated tests are wrong?**
   Every file is re-run by the workflow, and failing files are quarantined.
5. **Why a fresh agent per file?** Smaller context: cheaper, faster, fewer mistakes.
6. **How did you test an agent that uses an LLM?** A scripted fake LLM for logic
   tests, a fake local server for the HTTP client, and an eval suite for quality.
7. **What are the limits?** Generated tests run real code (use Docker for untrusted
   repos), and code with network, database or UI dependencies needs mocks that
   small models struggle with.
