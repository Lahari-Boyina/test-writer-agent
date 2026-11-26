"""Tests for the from-scratch agent loop in core/agent.py."""
import pytest

from core import Agent, LLMSetupError, Tool, ToolCallFormatError
from core.agent import FORMAT_ERROR_NUDGE
from core.testing import ScriptedLLM, call, say

ECHO = Tool("echo", "echo text", {"type": "object", "properties": {"text": {"type": "string"}}},
            lambda text: f"echo: {text}")


def boom():
    raise RuntimeError("disk on fire")


BOOM = Tool("boom", "always fails", {"type": "object", "properties": {}}, boom)


def make(script, tools=(ECHO,), **kw):
    llm = ScriptedLLM(script)
    return Agent(llm, list(tools), "system", trace_dir=None, **kw), llm


def test_answers_without_tools():
    agent, _ = make([say("hi")])
    r = agent.run("hello")
    assert r.answer == "hi" and r.steps == [] and r.stopped_reason == "answered"


def test_tool_result_is_fed_back_to_the_llm():
    agent, llm = make([call("echo", text="abc"), say("done")])
    r = agent.run("go")
    assert r.answer == "done"
    assert r.steps[0].result == "echo: abc"
    assert llm.calls[1][-1] == {"role": "tool", "tool_call_id": "call_0", "content": "echo: abc"}


def test_tool_errors_become_text_instead_of_crashing():
    agent, _ = make([call("boom"), say("recovered")], tools=(BOOM,))
    r = agent.run("go")
    assert r.steps[0].result.startswith("ERROR: RuntimeError: disk on fire")
    assert r.answer == "recovered"


def test_unknown_tool_and_bad_arguments():
    agent, _ = make([call("nope"), call("echo", wrong=1), say("ok")])
    r = agent.run("go")
    assert "unknown tool" in r.steps[0].result
    assert "bad arguments" in r.steps[1].result


def test_max_steps_stops_infinite_loops():
    agent, _ = make([call("echo", i, text="x") for i in range(10)], max_steps=3)
    r = agent.run("go")
    assert r.stopped_reason == "max_steps" and len(r.steps) == 3


def test_approval_required_tools_are_denied_by_default():
    risky = Tool("risky", "needs approval", {"type": "object", "properties": {}},
                 lambda: "did it", requires_approval=True)
    agent, _ = make([call("risky"), say("ok")], tools=(risky,))
    assert agent.run("go").steps[0].result.startswith("DENIED")

    agent, _ = make([call("risky"), say("ok")], tools=(risky,), approve=lambda n, a: True)
    assert agent.run("go").steps[0].result == "did it"


def test_long_tool_output_is_truncated():
    big = Tool("big", "big output", {"type": "object", "properties": {}}, lambda: "x" * 10_000,
               max_output_chars=100)
    agent, _ = make([call("big"), say("ok")], tools=(big,))
    out = agent.run("go").steps[0].result
    assert len(out) < 200 and "truncated" in out


def test_malformed_tool_call_nudges_model_and_varies_next_try():
    agent, llm = make([ToolCallFormatError("bad json"), call("echo", text="ok"), say("done")])
    r = agent.run("go")
    assert r.answer == "done" and r.steps[0].result == "echo: ok"
    assert llm.calls[1][-1] == {"role": "user", "content": FORMAT_ERROR_NUDGE}
    assert llm.temperatures == [0.0, 0.4, 0.0]  # warmer retry, then back to normal


def test_gives_up_after_repeated_malformed_tool_calls():
    agent, _ = make([ToolCallFormatError("bad")] * 10)
    r = agent.run("go")
    assert r.stopped_reason == "error" and "malformed" in r.answer


def test_setup_errors_stop_everything():
    agent, _ = make([LLMSetupError("wrong model")])
    with pytest.raises(LLMSetupError):
        agent.run("go")
