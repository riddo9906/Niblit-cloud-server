"""Inference against an already-running OpenAI-compatible llama-server.

Cloud normally owns the ``llama-server`` process it starts itself
(:mod:`app.llama_server_engine`). When an operator runs a llama-server outside
Cloud, Cloud can still serve it, but only by talking to it over its documented
OpenAI-compatible surface. This engine does exactly that, and nothing else:

* **No host is written down here.** The base URL arrives from configuration
  (``LLAMA_CPP_SERVER_URL`` → :class:`app.config.Config.llama_cpp_server_url`).
* **No process is started or killed.** Cloud does not own this process, so it
  must not pretend it does.
* **A failure is an error, never a quiet fallback.** A transport failure or a
  non-200 answer raises :class:`RuntimeError`, which the manager turns into a
  structured 503.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

CHAT_PATH = "/v1/chat/completions"


class ExternalOpenAIEngine:
    """Chat engine for an external OpenAI-compatible llama-server."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        request_timeout: float = 120.0,
        client_factory: Any = None,
    ) -> None:
        base = str(base_url or "").strip().rstrip("/")
        if not base:
            raise RuntimeError("external inference base URL is not configured")
        self._base_url = base
        self._model_name = str(model_name or "").strip() or "default"
        self._timeout = float(request_timeout)
        self._client_factory = client_factory or (
            lambda: httpx.Client(base_url=self._base_url, timeout=self._timeout, trust_env=False)
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def validate_prompt(self, messages: list[dict[str, str]], max_tokens: int) -> None:
        if not messages:
            raise ValueError("messages must not be empty")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelEngineResult:
        from app.main import ModelEngineResult  # local import: avoid a cycle

        self.validate_prompt(messages, max_tokens)
        body: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format
        try:
            with self._client_factory() as client:
                response = client.post(CHAT_PATH, json=body)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"external inference request failed: {exc}") from exc
        if response.status_code != 200:
            raise RuntimeError(
                f"external inference returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("external inference returned a non-JSON body") from exc
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError("external inference returned no choices")
        message = (choices[0] or {}).get("message") or {}
        text = message.get("content") or ""
        usage = payload.get("usage") or {}
        return ModelEngineResult(
            text=str(text),
            finish_reason=str((choices[0] or {}).get("finish_reason") or "stop"),
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            } if usage else None,
            tool_calls=message.get("tool_calls"),
        )
