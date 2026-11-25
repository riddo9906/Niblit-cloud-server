"""Dedicated local 14B inference transport: reuses the loaded llama.cpp sidecar.

Only fixed loopback destination, no remote fallback, no duplicate GGUF loading.
The existing 3B model remains the Cloud default.
"""
from __future__ import annotations
import os
from pathlib import Path
from urllib.parse import urlsplit
import httpx
from fastapi import HTTPException

SIDECAR_MODEL = "qwen2.5-coder-14b"
DEFAULT_URL = "http://127.0.0.1:8967"
DEFAULT_KEY_FILE = r"D:\NiblitAIOS\config\trading-software-20261115\inference-key"


def sidecar_base() -> str:
    candidate = os.getenv("NIBLIT_14B_SIDECAR_URL", DEFAULT_URL).rstrip("/")
    url = urlsplit(candidate)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost")
        or url.port != 8967 or url.username or url.password or url.path
        or url.query or url.fragment):
        raise ValueError("14B sidecar must use the configured loopback service on port 8967")
    return candidate


def sidecar_headers() -> dict[str, str]:
    path = Path(os.getenv("NIBLIT_14B_SIDECAR_KEY_FILE", DEFAULT_KEY_FILE))
    key = path.read_text(encoding="utf-8").strip()
    if len(key) < 32:
        raise ValueError("14B local sidecar authentication unavailable")
    return {"Authorization": "Bearer " + key}


def sidecar_ready(timeout: float = 1.0) -> bool:
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            response = client.get(sidecar_base() + "/health")
            response.raise_for_status()
            if response.json().get("status") != "ok":
                return False
            # Health checks liveness; named model identity is checked at generation.
            return True
    except (httpx.HTTPError, OSError, ValueError):
        return False


class Sidecar14BEngine:
    """ModelManager-compatible adapter to the already resident 14B process."""
    def __init__(self, *, model_path: str, **kwargs):
        if not os.path.isfile(model_path):
            raise HTTPException(503, "14B GGUF source file unavailable")
        self.metadata = {"backend": "llama.cpp sidecar", "model": SIDECAR_MODEL, "resident_externally": True}

    def chat(self, messages, temperature, max_tokens, tools=None, tool_choice=None, response_format=None):
        from app.main import ModelEngineResult
        body = {
            "model": SIDECAR_MODEL, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        try:
            with httpx.Client(trust_env=False, timeout=240) as client:
                response = client.post(sidecar_base()+"/v1/chat/completions",
                    headers=sidecar_headers(), json=body)
                response.raise_for_status()
                data=response.json()
        except (httpx.HTTPError, OSError, ValueError) as exc:
            raise HTTPException(503, "Local 14B inference unavailable") from exc
        if data.get("model") != SIDECAR_MODEL:
            raise HTTPException(502, "14B sidecar returned unexpected model identity")
        choices=data.get("choices") or []
        if not choices or not isinstance(choices[0].get("message"),dict):
            raise HTTPException(502, "14B sidecar response missing message")
        choice=choices[0]; message=choice["message"]
        content=message.get("content")
        calls=message.get("tool_calls")
        if not isinstance(content,str) and not calls:
            raise HTTPException(502, "14B sidecar returned invalid text")
        return ModelEngineResult(
            text=content or "", finish_reason=choice.get("finish_reason","stop"),
            usage=data.get("usage"), tool_calls=calls if isinstance(calls,list) else None)
