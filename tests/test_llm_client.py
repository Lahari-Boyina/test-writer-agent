"""Checks core/llm.py against a tiny fake OpenAI-compatible server on localhost,
so we know the real HTTP request/response format works without paying for an API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from core import LLM, Agent, LLMSetupError, LLMUnavailableError, Tool, ToolCallFormatError

REQUESTS = []
ERRORS = {  # model name -> (HTTP status, error body) the fake server returns
    "missing-model": (404, {"error": {"message": "The model `missing-model` does not exist",
                                      "type": "invalid_request_error", "code": "model_not_found"}}),
    "bad-key": (401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error"}}),
    "bad-json": (400, {"error": {"message": "Failed to parse tool call arguments as JSON",
                                 "type": "invalid_request_error", "code": "tool_use_failed"}}),
}


def _completion(message, finish="stop"):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        if body["model"] in ERRORS:
            return self._send(*ERRORS[body["model"]])
        if body["model"] == "busy" and len(REQUESTS) == 1:   # rate-limited once
            return self._send(429, {"error": {"message": "rate limit", "type": "rate_limit"}})
        if body["messages"][-1]["role"] == "tool":   # 2nd call: give the final answer
            resp = _completion({"role": "assistant", "content": "The answer is 42."})
        else:                                         # 1st call: ask for a tool
            resp = _completion({"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "add", "arguments": json.dumps({"a": 40, "b": 2})}}]},
                "tool_calls")
        self._send(200, resp)

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    REQUESTS.clear()
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_real_client_full_tool_round_trip(server, monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "1.0")
    llm = LLM(model="fake", base_url=server, api_key="test")
    add = Tool("add", "add numbers", {"type": "object", "properties": {
        "a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
        lambda a, b: str(a + b))
    r = Agent(llm, [add], "You add numbers.", trace_dir=None).run("what is 40+2?")

    assert r.answer == "The answer is 42."
    assert r.steps[0].result == "42"
    assert (r.input_tokens, r.output_tokens) == (100, 20)
    assert llm.cost(r.input_tokens, r.output_tokens) == pytest.approx(0.0001)
    # The 2nd request must carry the assistant tool call and the tool result.
    msgs = REQUESTS[1]["messages"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "add"
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": "42"}
    assert REQUESTS[0]["tools"][0]["function"]["name"] == "add"


def test_missing_model_gives_clear_error(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        LLM()


def test_wrong_model_fails_fast_without_retrying(server):
    llm = LLM(model="missing-model", base_url=server, api_key="x")
    with pytest.raises(LLMSetupError, match="not found"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(REQUESTS) == 1


def test_bad_key_fails_fast(server):
    with pytest.raises(LLMSetupError, match="API key"):
        LLM(model="bad-key", base_url=server, api_key="x").ping()
    assert len(REQUESTS) == 1


def test_malformed_tool_call_is_reported_not_retried(server):
    llm = LLM(model="bad-json", base_url=server, api_key="x")
    with pytest.raises(ToolCallFormatError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(REQUESTS) == 1


def test_rate_limit_is_retried(server, monkeypatch):
    monkeypatch.setattr("core.llm.time.sleep", lambda s: None)
    llm = LLM(model="busy", base_url=server, api_key="x")
    assert llm.chat([{"role": "user", "content": "hi"}]).tool_calls  # 2nd try works
    assert len(REQUESTS) == 2


def test_unreachable_server_gives_clear_setup_error(monkeypatch):
    monkeypatch.setattr("core.llm.time.sleep", lambda s: None)
    llm = LLM(model="m", base_url="http://127.0.0.1:9/v1", api_key="x", max_retries=2)
    with pytest.raises(LLMUnavailableError):
        llm.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMSetupError, match="Could not connect"):
        llm.ping()
