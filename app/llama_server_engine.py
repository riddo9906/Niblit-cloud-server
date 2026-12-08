"""External Vulkan llama-server.exe engine for niblit-cloud-server."""
from __future__ import annotations

import atexit
import logging
import os
import socket
import subprocess
import threading
import time
from typing import Any

import httpx
from fastapi import HTTPException

logger = logging.getLogger("niblit_cloud_server.llama_server")


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServerEngine:
    """GGUF inference engine backed by external Vulkan llama-server.exe."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_threads: int,
        runtime_options: dict[str, Any] | None = None,
    ):
        self._runtime_options = dict(runtime_options or {})
        configured_threads = int(self._runtime_options.get("n_threads", n_threads))
        self._model_meta: dict[str, Any] = {
            "file": model_path,
            "n_ctx": int(n_ctx),
            "n_threads": configured_threads,
            "runtime_options": dict(self._runtime_options),
            "backend": "llama_server",
        }
        self._lock = threading.Lock()
        self._bin = os.getenv("NIBLIT_LLAMA_SERVER_BIN", "").strip()
        if not self._bin or not os.path.isfile(self._bin):
            raise RuntimeError(f"llama-server binary not found: {self._bin!r}")
        self._port = _free_loopback_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._start_server()
        atexit.register(self.close)

    def _start_server(self) -> None:
        ngl = str(
            self._runtime_options.get(
                "n_gpu_layers",
                os.getenv("NIBLIT_LLAMA_SERVER_NGL", "-1"),
            )
        )
        n_batch = str(self._runtime_options.get("n_batch", 1024))
        n_ubatch = str(self._runtime_options.get("n_ubatch", 512))
        kv_k = str(self._runtime_options.get("kv_cache_k", os.getenv("NIBLIT_LLAMA_CACHE_TYPE_K", "f16")))
        kv_v = str(self._runtime_options.get("kv_cache_v", os.getenv("NIBLIT_LLAMA_CACHE_TYPE_V", "f16")))
        flash_attn = str(self._runtime_options.get("flash_attn", os.getenv("NIBLIT_LLAMA_FLASH_ATTN", "auto")))
        cmd = [
            self._bin,
            "--model", self._model_meta["file"],
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "--ctx-size", str(self._model_meta["n_ctx"]),
            "--n-gpu-layers", ngl,
            "--threads", str(self._model_meta["n_threads"]),
            "--batch-size", n_batch,
            "--ubatch-size", n_ubatch,
            "--cache-type-k", kv_k,
            "--cache-type-v", kv_v,
            "--flash-attn", flash_attn,
            "--metrics",
            "--jinja",
        ]
        mmproj = str(self._runtime_options.get("mmproj_path") or "").strip()
        if mmproj and os.path.isfile(mmproj):
            cmd.extend(["--mmproj", mmproj])

        logger.info("Starting llama-server.exe on %s: %s", self._base_url, " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ready_timeout = float(os.getenv("NIBLIT_LLAMA_SERVER_READY_TIMEOUT", "120"))
        deadline = time.monotonic() + max(5.0, ready_timeout)
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server.exe exited prematurely with code {self._proc.returncode}"
                    )
                try:
                    resp = client.get(f"{self._base_url}/health")
                    if resp.status_code == 200:
                        logger.info("llama-server.exe ready on %s", self._base_url)
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
        self.close()
        raise RuntimeError(f"llama-server.exe did not become ready within {ready_timeout:.0f}s")

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._model_meta)

    def validate_prompt(self, messages: list[dict[str, str]], max_tokens: int) -> None:
        total = sum(len(str(m.get("content") or "")) for m in messages)
        approx_tokens = max(1, total // 4)
        budget = max(256, int(self._model_meta["n_ctx"]) - 256)
        if approx_tokens > budget:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "context_overflow",
                    "message": f"Prompt ~{approx_tokens} tokens exceeds budget of {budget}.",
                    "prompt_tokens": approx_tokens,
                    "max_context": int(self._model_meta["n_ctx"]),
                    "budget": budget,
                },
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> Any:
        from app.main import ModelEngineResult

        self.validate_prompt(messages, max_tokens)
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format

        req_timeout = float(os.getenv("NIBLIT_LLAMA_SERVER_TIMEOUT", "180"))
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_server()
            with httpx.Client(trust_env=False, timeout=req_timeout) as client:
                try:
                    resp = client.post(f"{self._base_url}/v1/chat/completions", json=body)
                except httpx.HTTPError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail={"error": "inference_failed", "message": f"llama-server unreachable: {exc}"},
                    ) from exc

        if resp.status_code >= 400:
            raise HTTPException(
                status_code=resp.status_code if resp.status_code < 500 else 503,
                detail={"error": "inference_failed", "message": resp.text[:400]},
            )
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise HTTPException(status_code=502, detail={"error": "empty_response", "message": "Model returned empty choices."})
        choice = choices[0]
        msg = choice.get("message") or {}
        return ModelEngineResult(
            text=msg.get("content") or "",
            finish_reason=choice.get("finish_reason", "stop"),
            usage=data.get("usage"),
            tool_calls=msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else None,
        )
