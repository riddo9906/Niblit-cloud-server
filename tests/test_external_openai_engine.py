"""Unit tests for the external OpenAI-compatible engine."""

from __future__ import annotations

import pytest

from app.external_openai_engine import ExternalOpenAIEngine


class _Response:
    def __init__(self, status_code: int, payload: dict, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict:
        return self._payload


class _Client:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.sent: dict | None = None

    def __enter__(self) -> "_Client":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def post(self, path: str, json: dict) -> _Response:
        self.sent = {"path": path, "json": json}
        return self.response


def test_chat_returns_reply_and_sends_openai_shape() -> None:
    client = _Client(_Response(200, {
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }))
    engine = ExternalOpenAIEngine(base_url="http://example.test", model_name="m", client_factory=lambda: client)
    result = engine.chat([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=8)
    assert result.text == "ok"
    assert client.sent["path"] == "/v1/chat/completions"
    assert client.sent["json"]["model"] == "m"
    assert client.sent["json"]["stream"] is False


def test_non_200_is_an_error_not_a_fallback() -> None:
    engine = ExternalOpenAIEngine(
        base_url="http://example.test", model_name="m",
        client_factory=lambda: _Client(_Response(500, {}, text="boom")),
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        engine.chat([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=8)


def test_empty_base_url_is_refused() -> None:
    with pytest.raises(RuntimeError):
        ExternalOpenAIEngine(base_url="  ", model_name="m")
