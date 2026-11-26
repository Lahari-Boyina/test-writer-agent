"""
The agent loop, written from scratch (no framework).

    ┌──────────────┐   messages + tool list   ┌─────┐
    │  Agent loop  │ ───────────────────────▶ │ LLM │
    │              │ ◀─────────────────────── │     │
    └──────┬───────┘  text answer OR tool call └─────┘
           │ tool call?
           ▼
    ┌──────────────┐
    │ Run the tool │ ── result (or error text) is appended to messages,
    └──────────────┘    then we loop again.

The loop stops when the LLM replies without a tool call (that's the final
answer) or when we hit max_steps (a safety stop so it can't loop forever).
"""
from __future__ import annotations

import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .llm import LLMSetupError, ToolCallFormatError

MAX_TOOL_OUTPUT_CHARS = 4000  # keep the context window small and cheap
FORMAT_ERROR_NUDGE = (
    "Your previous tool call was rejected because its arguments were not valid JSON. "
    "Call the tool again. Make sure every quote, backslash and newline inside string "
    "values is escaped. If you were sending a long file, make it shorter (use "
    "pytest.mark.parametrize instead of many similar tests).")


@dataclass
class Tool:
    name: str
    description: str           # the LLM reads this to decide when to use the tool
    parameters: dict           # JSON Schema for the arguments
    fn: Callable[..., str]     # the Python function that does the work
    requires_approval: bool = False  # human-in-the-loop for risky actions
    max_output_chars: int = MAX_TOOL_OUTPUT_CHARS

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class Step:
    tool: str
    arguments: dict
    result: str
    seconds: float


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    stopped_reason: str = "answered"  # answered | max_steps | error
    trace_file: str | None = None


class Agent:
    def __init__(self, llm, tools: list[Tool], system_prompt: str, max_steps: int = 10,
                 approve: Callable[[str, dict], bool] | None = None,
                 trace_dir: str | Path | None = "traces", verbose: bool = False):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        # Default: deny anything that needs approval unless a callback is given.
        self.approve = approve or (lambda name, args: False)
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.verbose = verbose
        self.max_format_errors = 3

    # ---------------------------------------------------------------- main loop
    def run(self, user_input: str) -> AgentResult:
        start = time.time()
        result = AgentResult(answer="")
        trace = _Tracer(self.trace_dir)
        trace.log("user", {"input": user_input})

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]
        schemas = [t.schema() for t in self.tools.values()]

        temperature = 0.0
        format_errors = 0
        for step_no in range(1, self.max_steps + 1):
            try:
                resp = self.llm.chat(messages, schemas, temperature=temperature)
            except ToolCallFormatError as e:
                # The model wrote a tool call with broken JSON (common when it puts a
                # whole file in one argument). Sending the SAME request again gives the
                # same broken output, so instead we tell the model what went wrong and
                # raise the temperature a little so the next attempt is different.
                format_errors += 1
                trace.log("tool_format_error", {"step": step_no, "error": str(e)[:500]})
                if self.verbose:
                    print(f"  [{step_no}] (model sent a malformed tool call; asking it to retry)")
                if format_errors > self.max_format_errors:
                    result.answer = "Stopped: the model kept sending malformed tool calls."
                    result.stopped_reason = "error"
                    break
                messages.append({"role": "user", "content": FORMAT_ERROR_NUDGE})
                temperature = 0.4
                continue
            except LLMSetupError:
                raise  # wrong key/model/URL: stop everything, retrying can't help
            except Exception as e:
                result.answer = f"Sorry, the language model could not be reached: {e}"
                result.stopped_reason = "error"
                trace.log("error", {"error": str(e)})
                break

            temperature = 0.0
            result.input_tokens += resp.input_tokens
            result.output_tokens += resp.output_tokens
            trace.log("llm", {"step": step_no, "content": resp.content,
                              "tool_calls": [tc.__dict__ for tc in resp.tool_calls],
                              "input_tokens": resp.input_tokens,
                              "output_tokens": resp.output_tokens})

            # No tool call -> the model is done. That text is the final answer.
            if not resp.tool_calls:
                result.answer = resp.content or ""
                break

            # Record the assistant's tool request in the conversation history.
            messages.append({
                "role": "assistant",
                "content": resp.content,
                "tool_calls": [{
                    "id": tc.id, "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                } for tc in resp.tool_calls],
            })

            # Run each requested tool and feed the result back.
            for tc in resp.tool_calls:
                t0 = time.time()
                output = self._execute(tc.name, tc.arguments)
                secs = time.time() - t0
                result.steps.append(Step(tc.name, tc.arguments, output, secs))
                trace.log("tool", {"name": tc.name, "arguments": tc.arguments,
                                   "result": output, "seconds": round(secs, 3)})
                if self.verbose:
                    print(f"  [{step_no}] {tc.name}({json.dumps(tc.arguments)[:120]})"
                          f" -> {output[:150]!r}")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})
        else:
            result.answer = ("I stopped after reaching the step limit without a final answer. "
                             "Try asking a more specific question.")
            result.stopped_reason = "max_steps"

        result.seconds = time.time() - start
        trace.log("final", {"answer": result.answer, "stopped_reason": result.stopped_reason,
                            "input_tokens": result.input_tokens,
                            "output_tokens": result.output_tokens,
                            "seconds": round(result.seconds, 2)})
        result.trace_file = trace.path
        return result

    # ------------------------------------------------------------- tool runner
    def _execute(self, name: str, args: dict) -> str:
        """Run a tool. NEVER raise: errors go back to the model as text so it
        can read them and fix its own mistake (self-correction)."""
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(self.tools)}"
        if "__invalid_json__" in args:
            return f"ERROR: your arguments were not valid JSON: {args['__invalid_json__']!r}"
        if tool.requires_approval and not self.approve(name, args):
            return "DENIED: the user did not approve this action. Do not retry it; tell the user."
        try:
            out = str(tool.fn(**args))
        except TypeError as e:  # wrong / missing arguments
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}"
        if len(out) > tool.max_output_chars:
            out = out[:tool.max_output_chars] + f"\n...[truncated, {len(out)} chars total]"
        return out


class _Tracer:
    """Writes every event of a run to traces/<id>.jsonl so you can debug later."""

    def __init__(self, trace_dir: Path | None):
        self.path = None
        if trace_dir:
            trace_dir.mkdir(parents=True, exist_ok=True)
            run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            self.path = str(trace_dir / f"{run_id}.jsonl")

    def log(self, kind: str, data: dict):
        if not self.path:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data},
                               default=str) + "\n")
