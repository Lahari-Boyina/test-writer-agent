"""A fake LLM that replays a script. Lets you test the agent loop and tools
offline, for free, and deterministically (no API key needed)."""
from __future__ import annotations

from .llm import LLMResponse, ToolCall


class ScriptedLLM:
    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.calls: list[list[dict]] = []  # messages seen on each call
        self.temperatures: list[float] = []

    def chat(self, messages, tools=None, temperature=0.0) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        self.temperatures.append(temperature)
        if not self.script:
            return LLMResponse(content="(script exhausted)")
        item = self.script.pop(0)
        if isinstance(item, Exception):  # lets tests simulate provider errors
            raise item
        return item

    def ping(self):
        pass

    def cost(self, *_):
        return 0.0


def call(name: str, i: int = 0, **arguments) -> LLMResponse:
    """Shortcut: an LLM response that requests one tool call."""
    return LLMResponse(content=None, tool_calls=[ToolCall(f"call_{i}", name, arguments)],
                       input_tokens=100, output_tokens=20)


def say(text: str) -> LLMResponse:
    return LLMResponse(content=text, input_tokens=100, output_tokens=30)
