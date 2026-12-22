"""Supervised llama.cpp (``llama-server``) inference runtime.

Cloud owns the model lifecycle, so it also owns the process that runs it. This
module starts the official ``llama-server`` binary for exactly one GGUF file,
waits until the model is actually loaded, serves OpenAI-compatible chat
completions over loopback, and terminates the process when the engine is
released.

Design constraints, all deliberate:

* **One process per model file.** ``llama-server`` holds a single model; sharing
  one server between models would mean one model identity per server, not per
  engine. Engine == model == process.
* **Loopback only.** The server binds ``127.0.0.1`` on an ephemeral port; Cloud's
  own API is the only client. Nothing here is reachable off-host.
* **Readiness is proven, not assumed.** ``/health`` reporting ``ok`` is required
  before the first request; a spawn that dies or times out raises
  :class:`InferenceRuntimeError` and leaves no running process behind.
* **The process is not a black box.** The resolved binary, its reported version,
  argv, port, pid and the SHA-256 of the weights are exposed as ``identity()``
  so a reasoning proposal can state which runtime produced it.
* **No silent fallback.** A missing binary or a failed load is an error, never a
  quiet switch to another backend.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from app.inference.model_manifest import (
    ModelManifestError,
    create_model_manifest,
    load_runtime_build_manifest,
)

logger = logging.getLogger(__name__)

BIN_ENV = "NIBLIT_LLAMA_SERVER_BIN"
RUNTIME_DIR_ENV = "NIBLIT_LLAMA_RUNTIME_DIR"
PORT_ENV = "NIBLIT_LLAMA_SERVER_PORT"
READY_TIMEOUT_ENV = "NIBLIT_LLAMA_SERVER_READY_TIMEOUT"
REQUEST_TIMEOUT_ENV = "NIBLIT_LLAMA_SERVER_TIMEOUT"
NGL_ENV = "NIBLIT_LLAMA_SERVER_NGL"
LOG_ENV = "NIBLIT_LLAMA_SERVER_LOG"

DEFAULT_READY_TIMEOUT = 180.0
DEFAULT_REQUEST_TIMEOUT = 180.0

_LIVE: set["LlamaServerRuntime"] = set()
_LIVE_LOCK = threading.Lock()


class InferenceRuntimeError(RuntimeError):
    """The local inference runtime cannot be used."""


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _candidate_binaries() -> list[Path]:
    """Places the runtime may live, in precedence order.

    Only the Cloud package is searched; the file is never guessed from an
    arbitrary directory listing.
    """
    roots: list[Path] = []
    configured_dir = (os.getenv(RUNTIME_DIR_ENV) or "").strip()
    if configured_dir:
        roots.append(Path(configured_dir))
    here = Path(__file__).resolve()
    # repository layout: <repo>/app/inference/llama_server.py
    roots.extend(
        [
            # Existing operator-managed llama.cpp source/build tree on Windows.
            Path(r"D:\NiblitAIOS\toolchains\llama.cpp") / "build" / "bin" / "Release",
            here.parents[2] / "llama-runtime",
            here.parents[1] / "llama-runtime",
            # PyInstaller layout: <bundle>/_internal/llama-runtime
            here.parents[2] / "_internal" / "llama-runtime",
        ]
    )
    names = ("llama-server.exe", "llama-server") if sys.platform == "win32" else ("llama-server",)
    found: list[Path] = []
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.is_file():
                found.append(candidate)
    return found


def resolve_server_binary() -> Path:
    """Return the llama.cpp server binary, or raise with actionable guidance."""
    configured = (os.getenv(BIN_ENV) or "").strip()
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise InferenceRuntimeError(
                f"{BIN_ENV} points at a missing file: {configured}"
            )
        return path
    candidates = _candidate_binaries()
    if candidates:
        return candidates[0]
    raise InferenceRuntimeError(
        "llama.cpp server binary not found. Set "
        f"{BIN_ENV} to llama-server(.exe) or {RUNTIME_DIR_ENV} to the directory "
        "that contains it."
    )


def _sha256_file(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _runtime_version(binary: Path) -> str:
    """Ask the binary for its version. A failure is 'unknown', never invented."""
    try:
        completed = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    # llama.cpp prints the banner on stderr; read both streams rather than
    # guessing which one the build uses.
    for line in ((completed.stdout or "") + "\n" + (completed.stderr or "")).splitlines():
        text = line.strip()
        if text.lower().startswith("version:"):
            return text.split(":", 1)[1].strip()
    return ""


class LlamaServerRuntime:
    """One ``llama-server`` process supervising one GGUF model file."""

    def __init__(
        self,
        model_path: str,
        *,
        n_ctx: int,
        n_threads: int,
        runtime_options: dict[str, Any] | None = None,
    ) -> None:
        if not os.path.isfile(model_path):
            raise InferenceRuntimeError(f"Model file not found: {model_path}")
        options = dict(runtime_options or {})
        self.model_path = model_path
        self.n_ctx = max(256, int(n_ctx))
        self.n_threads = max(1, int(options.get("n_threads", n_threads)))
        gpu_layers = options.get("n_gpu_layers")
        self.n_gpu_layers = int(gpu_layers) if gpu_layers is not None else _env_int(NGL_ENV, 0)
        requested_port = options.get("port")
        self._requested_port = int(requested_port) if requested_port not in (None, "") else 0
        self._deployment_profile = (
            os.getenv("NIBLIT_DEPLOYMENT_PROFILE") or "native-unspecified"
        ).strip().lower()
        if (os.getenv(NGL_ENV) or "").strip():
            self.n_gpu_layers = _env_int(NGL_ENV, self.n_gpu_layers)
        self._binary = resolve_server_binary()
        self._build_manifest = load_runtime_build_manifest()
        if self._deployment_profile == "native-windows-vulkan":
            if sys.platform != "win32":
                raise InferenceRuntimeError("native-windows-vulkan profile requires Windows")
            if self._build_manifest.get("build_backend") != "vulkan":
                raise InferenceRuntimeError("native-windows-vulkan requires a verified Vulkan runtime build")
            if "vulkan" not in self._build_manifest.get("compiled_backends", []):
                raise InferenceRuntimeError("runtime manifest does not declare the Vulkan backend")
            expected_binary = str(self._build_manifest.get("binary_path") or "")
            if not expected_binary or Path(expected_binary).resolve() != self._binary.resolve():
                raise InferenceRuntimeError("runtime binary path does not match the approved build manifest")
            expected_digest = str(self._build_manifest.get("binary_sha256") or "").lower()
            if not expected_digest or _sha256_file(str(self._binary)).lower() != expected_digest:
                raise InferenceRuntimeError("runtime binary digest does not match the approved build manifest")
            dependencies = self._build_manifest.get("runtime_dependencies", [])
            if not isinstance(dependencies, list) or not dependencies:
                raise InferenceRuntimeError("runtime dependency identities are missing from the build manifest")
            for dependency in dependencies:
                if not isinstance(dependency, dict) or not dependency.get("file") or not dependency.get("sha256"):
                    raise InferenceRuntimeError("runtime dependency identity is malformed")
                dependency_path = self._binary.parent / str(dependency["file"])
                if not dependency_path.is_file() or _sha256_file(str(dependency_path)).lower() != str(dependency["sha256"]).lower():
                    raise InferenceRuntimeError("runtime dependency digest mismatch")
            if self._build_manifest.get("runtime_version") != _runtime_version(self._binary):
                raise InferenceRuntimeError("runtime version does not match the approved build manifest")
            try:
                probe = subprocess.run(
                    [str(self._binary), "--list-devices"],
                    capture_output=True, text=True, timeout=20, check=False,
                    cwd=str(self._binary.parent),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise InferenceRuntimeError("Vulkan device enumeration failed") from exc
            device_output = (probe.stdout or "") + "\n" + (probe.stderr or "")
            if probe.returncode != 0 or "Vulkan" not in device_output:
                raise InferenceRuntimeError("No Vulkan device is currently available to the managed runtime")
            self._device_probe = device_output.strip()
        else:
            self._device_probe = ""
        self._version = ""
        self._port = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._log_path = ""
        self._lock = threading.Lock()
        self._weights_sha256 = ""
        self._weights_file_identity: dict[str, int] | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self) -> "LlamaServerRuntime":
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return self
            self._port = self._requested_port or _env_int(PORT_ENV, 0) or _free_port()
            self._version = _runtime_version(self._binary)
            log_path = (os.getenv(LOG_ENV) or "").strip() or os.path.join(
                tempfile.gettempdir(), f"niblit-llama-server-{self._port}.log"
            )
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_path = log_path
            argv = self._command(self._port)
            logger.info("Starting llama.cpp runtime: %s", " ".join(argv[:1] + argv[-6:]))
            log_file = open(log_path, "ab")
            try:
                self._process = subprocess.Popen(
                    argv,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    cwd=str(self._binary.parent),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            finally:
                log_file.close()
            with _LIVE_LOCK:
                _LIVE.add(self)
            try:
                self._wait_ready()
            except Exception:
                self.stop()
                raise
        logger.info(
            "llama.cpp runtime ready: port=%s pid=%s version=%s model=%s",
            self._port,
            self._process.pid if self._process else "?",
            self._version or "unknown",
            Path(self.model_path).name,
        )
        return self

    def _command(self, port: int) -> list[str]:
        argv = [
            str(self._binary),
            "-m",
            self.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.n_ctx),
            "-t",
            str(self.n_threads),
            "-ngl",
            str(self.n_gpu_layers),
            "--no-webui",
            "--jinja",
        ]
        return argv

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + _env_float(READY_TIMEOUT_ENV, DEFAULT_READY_TIMEOUT)
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise InferenceRuntimeError(
                    "llama-server exited during load (code "
                    f"{self._process.returncode}). Log: {self._log_path}"
                )
            try:
                with urllib.request.urlopen(self._url("/health"), timeout=2) as response:
                    body = json.loads(response.read().decode("utf-8") or "{}")
                if str(body.get("status", "")).lower() == "ok":
                    return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        raise InferenceRuntimeError(
            f"llama-server did not become ready within "
            f"{_env_float(READY_TIMEOUT_ENV, DEFAULT_READY_TIMEOUT):.0f}s. "
            f"Log: {self._log_path}"
        )

    def stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
        with _LIVE_LOCK:
            _LIVE.discard(self)
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        logger.info("llama.cpp runtime stopped (pid=%s)", process.pid)

    # ── Requests ─────────────────────────────────────────────────────────────

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._port}{path}"

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            raise InferenceRuntimeError("llama-server is not running")
        request = urllib.request.Request(
            self._url("/v1/chat/completions"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = _env_float(REQUEST_TIMEOUT_ENV, DEFAULT_REQUEST_TIMEOUT)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except OSError:
                detail = ""
            raise InferenceRuntimeError(
                f"llama-server rejected the request (HTTP {exc.code}): {detail}"
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise InferenceRuntimeError(f"llama-server request failed: {exc}") from exc

    # ── Identity ─────────────────────────────────────────────────────────────

    def weights_sha256(self) -> str:
        if not self._weights_sha256:
            try:
                before = Path(self.model_path).stat()
                digest = _sha256_file(self.model_path)
                after = Path(self.model_path).stat()
                before_identity = {
                    "file_size_bytes": int(before.st_size),
                    "file_mtime_ns": int(before.st_mtime_ns),
                    "file_index": int(getattr(before, "st_ino", 0)),
                }
                after_identity = {
                    "file_size_bytes": int(after.st_size),
                    "file_mtime_ns": int(after.st_mtime_ns),
                    "file_index": int(getattr(after, "st_ino", 0)),
                }
                if before_identity != after_identity:
                    logger.warning("Weights changed while hashing: %s", self.model_path)
                    return ""
                self._weights_sha256 = digest
                self._weights_file_identity = after_identity
            except OSError as exc:
                logger.warning("Cannot digest weights %s: %s", self.model_path, exc)
                return ""
        return self._weights_sha256



    def runtime_descriptor(self) -> dict[str, Any]:
        """Return bounded runtime facts without computing a model digest."""
        process = self._process
        return {
            "backend": "llama.cpp/llama-server",
            "runtime_version": self._version or "unknown",
            "running": bool(process is not None and process.poll() is None),
            "model_file": Path(self.model_path).name,
            "context_size": self.n_ctx,
            "threads": self.n_threads,
            "requested_gpu_layers": self.n_gpu_layers,
            "deployment_profile": self._deployment_profile,
            "build_backend": self._build_manifest.get("build_backend", "unknown"),
            "compiled_backends": list(self._build_manifest.get("compiled_backends", [])),
            "compute_backend": self._build_manifest.get("build_backend", "unknown"),
            "runtime_image_digest": self._build_manifest.get("platform_manifest_digest"),
            "runtime_source_revision": self._build_manifest.get("source_revision"),
            "device_probe": self._device_probe,
            "binary_file": self._binary.name,
        }

    def identity(self) -> dict[str, Any]:
        process = self._process
        weights_sha256 = self.weights_sha256()
        file_unchanged = False
        if self._weights_file_identity is not None:
            try:
                current = Path(self.model_path).stat()
                current_identity = {
                    "file_size_bytes": int(current.st_size),
                    "file_mtime_ns": int(current.st_mtime_ns),
                    "file_index": int(getattr(current, "st_ino", 0)),
                }
                file_unchanged = current_identity == self._weights_file_identity
            except OSError:
                file_unchanged = False
        return {
            "backend": "llama.cpp/llama-server",
            "binary": str(self._binary),
            "runtime_version": self._version or "unknown",
            "endpoint": self._url("") if self._port else "",
            "pid": process.pid if process is not None else None,
            "running": bool(process is not None and process.poll() is None),
            "model_path": self.model_path,
            "model_file": Path(self.model_path).name,
            "weights_sha256": weights_sha256,
            "weights_file_identity": dict(self._weights_file_identity or {}),
            "weights_file_unchanged_since_digest": file_unchanged,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_gpu_layers": self.n_gpu_layers,
            "deployment_profile": self._deployment_profile,
            "runtime_build": dict(self._build_manifest),
            "device_probe": self._device_probe,
            "log_path": self._log_path,
        }


@atexit.register
def _stop_live_runtimes() -> None:
    with _LIVE_LOCK:
        runtimes = list(_LIVE)
    for runtime in runtimes:
        try:
            runtime.stop()
        except Exception:  # pragma: no cover - shutdown must not raise
            pass


class LlamaServerEngine:
    """Model engine adapter backed by a supervised ``llama-server`` process.

    The public surface matches ``app.main.GGUFEngine`` closely enough for
    ``ModelManager`` to treat either as a model: construct with a model path,
    then ``chat(...)`` returning ``ModelEngineResult``. ``model_path`` is exposed
    because ``weights_sha256`` provenance reads it from the engine.
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_threads: int,
        runtime_options: dict[str, Any] | None = None,
        model_id: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.model_id = model_id or Path(model_path).stem
        self._lock = threading.Lock()
        self._runtime = LlamaServerRuntime(
            model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            runtime_options=runtime_options,
        ).start()
        self._model_manifest: dict[str, Any] | None = None
        self._manifest_issue = ""
        try:
            runtime_identity = self._runtime.identity()
            self._model_manifest = create_model_manifest(
                model_id=self.model_id,
                model_path=self.model_path,
                runtime_identity=runtime_identity,
                runtime_options=runtime_options,
                runtime_build=self._runtime._build_manifest,
                deployment_profile=self._runtime._deployment_profile,
            )
        except (ModelManifestError, OSError, ValueError) as exc:
            self._manifest_issue = type(exc).__name__
            if (os.getenv("NIBLIT_MODEL_MANIFEST_REQUIRED") or "0").strip() == "1":
                self._runtime.stop()
                raise InferenceRuntimeError(
                    "Required immutable model manifest could not be created"
                ) from exc
            logger.warning("Model manifest unavailable for %s: %s", self.model_id, self._manifest_issue)

    def _manifest_descriptor(self) -> dict[str, Any]:
        if self._model_manifest is None:
            return {"status": "unavailable", "issue": self._manifest_issue or "not_created"}
        return {
            "schema": self._model_manifest["schema"],
            "manifest_id": self._model_manifest["manifest_id"],
            "integrity_status": self._model_manifest["integrity_status"],
            "trust_status": self._model_manifest["trust_status"],
        }

    def runtime_descriptor(self) -> dict[str, Any]:
        descriptor = self._runtime.runtime_descriptor()
        descriptor["model_manifest"] = self._manifest_descriptor()
        return descriptor

    def identity(self) -> dict[str, Any]:
        identity = self._runtime.identity()
        identity["model_manifest"] = self._manifest_descriptor()
        return identity

    def health(self) -> dict[str, Any]:
        identity = self._runtime.identity()
        return {
            "status": "ok" if identity.get("running") else "stopped",
            "backend": identity["backend"],
            "model_file": identity["model_file"],
            "runtime_version": identity["runtime_version"],
            "endpoint": identity["endpoint"],
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ):
        from app.main import ModelEngineResult

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            # Reasoning models otherwise spend the token budget on a hidden
            # chain of thought; an advisory JSON answer needs the budget.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        with self._lock:
            body = self._runtime.chat_completion(payload)
        choices = body.get("choices") or [{}]
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = choice.get("message") or {}
        usage = body.get("usage")
        return ModelEngineResult(
            text=str(message.get("content") or ""),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=usage if isinstance(usage, dict) else None,
            tool_calls=message.get("tool_calls"),
        )

    def close(self) -> None:
        self._runtime.stop()
