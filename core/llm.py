"""
A tiny LLM client.

It talks to any provider with an OpenAI-compatible Chat Completions API, so
the SAME code works with:
  - Ollama (free, runs on your laptop)   LLM_BASE_URL=http://localhost:11434/v1
  - Groq (free tier)                      LLM_BASE_URL=https://api.groq.com/openai/v1
  - Google Gemini (free tier)             LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  - OpenAI                                (leave LLM_BASE_URL empty)

All settings come from environment variables (see .env.example).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLMSetupError(RuntimeError):
    """Configuration problem (wrong key, model name or URL). Retrying won't help."""


class LLMUnavailableError(RuntimeError):
    """Still failing after all retries (network down, provider overloaded)."""


class ToolCallFormatError(RuntimeError):
    """The provider rejected the model's tool call because its JSON was broken.
    The agent handles this by telling the model and letting it try again."""


def classify_error(e: Exception) -> str:
    """'retry' | 'tool_format' | 'fatal'"""
    status = getattr(e, "status_code", None)
    msg = str(e).lower()
    if status is None:  # no HTTP response at all: connection problem or timeout
        return "retry"
    if status == 429 or status >= 500:
        return "retry"
    if status == 400 and ("tool_use_failed" in msg or ("tool call" in msg and "json" in msg)):
        return "tool_format"
    return "fatal"


def setup_hint(e: Exception | None, llm: "LLM") -> str:
    status = getattr(e, "status_code", None)
    base = str(llm.client.base_url)
    if status == 401:
        hint = "The API key was rejected. Check LLM_API_KEY in your .env file."
    elif status == 404:
        hint = (f"Model '{llm.model}' was not found. Check LLM_MODEL in .env. "
                "List the models your key can use with: python -m core.list_models")
    elif status is None:
        hint = (f"Could not connect to {base}. If this is localhost, Ollama is not running; "
                "otherwise check LLM_BASE_URL and your internet connection.")
    else:
        hint = f"The provider returned HTTP {status}."
    return f"{hint}\n  (details: {type(e).__name__}: {e})"


class LLM:
    """Wraps one chat call: messages + tool schemas in, text and/or tool calls out."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, max_retries: int = 3):
        from openai import OpenAI  # imported here so tests can run without a key

        self.model = model or os.getenv("LLM_MODEL")
        if not self.model:
            raise ValueError("Set LLM_MODEL in your .env file (see .env.example).")
        self.client = OpenAI(
            base_url=base_url or os.getenv("LLM_BASE_URL") or None,
            api_key=api_key or os.getenv("LLM_API_KEY") or "not-needed-for-ollama",
            timeout=60,
        )
        self.max_retries = max_retries
        # Prices in USD per 1M tokens, used only for cost estimates. 0 = free/local.
        self.price_in = float(os.getenv("LLM_PRICE_INPUT_PER_M", "0"))
        self.price_out = float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0"))

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0) -> LLMResponse:
        """One LLM call. Only retries errors that can fix themselves (rate limits,
        timeouts, server errors). Retrying a wrong model name or a bad key is pointless,
        so those raise LLMSetupError straight away."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {"model": self.model, "messages": messages, "temperature": temperature}
                if tools:
                    kwargs["tools"] = tools
                resp = self.client.chat.completions.create(**kwargs)
                return self._parse(resp)
            except Exception as e:
                kind = classify_error(e)
                if kind == "tool_format":
                    raise ToolCallFormatError(str(e)) from e
                if kind == "fatal":
                    raise LLMSetupError(setup_hint(e, self)) from e
                last_error = e  # "retry": wait and try again
                wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
                print(f"[llm] call failed ({type(e).__name__}: {e}); retrying in {wait}s")
                time.sleep(wait)
        raise LLMUnavailableError(setup_hint(last_error, self)) from last_error

    def ping(self) -> None:
        """Pre-flight check: one tiny call before doing real work, so a wrong
        URL / key / model name fails in 2 seconds with a clear message."""
        try:
            self.chat([{"role": "user", "content": "Reply with the word OK."}])
        except LLMUnavailableError as e:
            raise LLMSetupError(str(e)) from e
        except ToolCallFormatError:
            pass  # the model is reachable, that's all we're checking

    @staticmethod
    def _parse(resp) -> LLMResponse:
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                # Small models sometimes emit broken JSON. Pass it through so the
                # agent can report the error back and let the model retry.
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=msg.content,
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
