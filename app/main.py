import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.cursor_gateway import _detail_to_message, get_cursor_gateway, openai_error_body
from app import local_models
from app.local_models import is_known_alias
from app.memory_proposals import MemoryProposal  # noqa: F401  (prep interface)
from app.agent_team import route_task, check_delegation_allowed  # noqa: F401

logger = logging.getLogger(__name__)


def _bind_service_token_file() -> None:
    """One source for the service token: the file, or nothing at all.

    When ``NIBLIT_SERVICE_TOKEN_FILE`` is set, the file is authoritative. A
    token typed into the environment that disagrees with it is a configuration
    error, so the process refuses to start instead of failing at dispatch time.
    """
    path = (os.getenv("NIBLIT_SERVICE_TOKEN_FILE") or "").strip()
    if not path:
        return
    try:
        expected = open(path, "r", encoding="utf-8").read().strip()
    except OSError as exc:
        raise RuntimeError(f"NIBLIT_SERVICE_TOKEN_FILE cannot be read: {exc}") from exc
    if len(expected) < 32:
        raise RuntimeError("NIBLIT_SERVICE_TOKEN_FILE holds no usable service token")
    supplied = (os.getenv("NIBLIT_TRADING_SERVICE_TOKEN") or "").strip()
    if supplied and supplied != expected:
        raise RuntimeError(
            "NIBLIT_TRADING_SERVICE_TOKEN disagrees with NIBLIT_SERVICE_TOKEN_FILE; "
            "refusing to start with two different service identities"
        )
    os.environ["NIBLIT_TRADING_SERVICE_TOKEN"] = expected


_bind_service_token_file()

def _try_import(module_path: str) -> Any:
    try:
        import importlib
        return importlib.import_module(module_path)
    except Exception:
        return None

_LOCAL_MODEL_ALIASES: frozenset[str] = frozenset({"local", "llama", "default", "primary"})
_DEFAULT_TEMPERATURE: float = 0.2
_DEFAULT_MAX_TOKENS: int = 256
_CANONICAL_MODES: tuple[str, ...] = ("normal", "cautious", "survival", "lockdown")
_MESSAGE_OVERHEAD_CHARS: int = 8


def _get_config() -> Any:
    from app.config import get_config
    return get_config()


def _normalize_runtime_mode(mode: object, default: str = "normal") -> str:
    candidate = str(mode or default).strip().lower()
    if candidate in ("minimal", "constrained"):
        candidate = "cautious"
    if candidate not in _CANONICAL_MODES:
        return default
    return candidate


@dataclass
class ModelEngineResult:
    text: str
    finish_reason: str = "stop"
    usage: dict[str, int] | None = None
    # Structured OpenAI-style tool_calls emitted by the model, if any.
    tool_calls: list[dict[str, Any]] | None = None


class GGUFEngine:
    """GGUF inference engine using explicit llama-cpp-python runtime contracts.

    Runtime parameters are supplied by the versioned per-model profile. GPU
    offload requests fail closed when the installed backend lacks the required
    Vulkan capability; no silent CPU fallback is permitted.
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_threads: int,
        runtime_options: dict[str, Any] | None = None,
    ):
        logger.info(
            "Loading model from %s (n_ctx=%d, n_threads=%d)",
            model_path, n_ctx, n_threads,
        )
        self._runtime_options = dict(runtime_options or {})
        configured_threads = self._runtime_options.get("n_threads", n_threads)
        self._model_meta: dict[str, Any] = {
            "file": model_path,
            "n_ctx": n_ctx,
            "n_threads": int(configured_threads),
            "runtime_options": dict(self._runtime_options),
        }
        self._lock = threading.Lock()
        try:
            self._llm = self._create_llama()
        except Exception as exc:
            logger.error("Llama init failed: %s", exc)
            raise RuntimeError(f"Model initialization failed: {exc}") from exc
        logger.info(
            "Model loaded successfully from %s (runtime_options=%s)",
            model_path, self._runtime_options,
        )

    def _create_llama(self):
        """Create a model using only supported, explicitly configured parameters."""
        try:
            import llama_cpp
            from llama_cpp import Llama, llama_cpp as native
        except ImportError as exc:
            raise RuntimeError("llama-cpp-python is required to run GGUF inference.") from exc

        options = dict(self._runtime_options)
        allowed = {
            "n_gpu_layers", "n_threads", "n_batch", "n_ubatch",
            "rope_freq_base", "rope_freq_scale", "use_mmap",
            "use_mlock", "seed", "verbose", "gpu_backend",
        }
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unsupported GGUF runtime options: {sorted(unknown)}")

        n_threads = int(options.get("n_threads", self._model_meta["n_threads"]))
        gpu_layers = options.get("n_gpu_layers")
        if gpu_layers is None:
            raw_gpu_layers = os.getenv("NIBLIT_N_GPU_LAYERS", "").strip()
            if raw_gpu_layers:
                try:
                    gpu_layers = int(raw_gpu_layers)
                except ValueError as exc:
                    raise ValueError("NIBLIT_N_GPU_LAYERS must be an integer") from exc

        gpu_backend = options.get("gpu_backend")
        if gpu_backend not in (None, "auto", "vulkan", "cuda"):
            raise ValueError(f"Unsupported GGUF GPU backend: {gpu_backend!r}")
        if gpu_layers not in (None, 0):
            if not native.llama_supports_gpu_offload():
                raise RuntimeError(
                    "GPU layers were requested, but this llama-cpp-python build "
                    "does not expose a GPU offload backend."
                )
        if gpu_backend == "vulkan":
            if gpu_layers in (None, 0):
                raise ValueError("A Vulkan profile requires a nonzero n_gpu_layers value")
            vulkan_dll = os.path.join(
                os.path.dirname(llama_cpp.__file__), "lib", "ggml-vulkan.dll",
            )
            if not os.path.isfile(vulkan_dll):
                raise RuntimeError(
                    "The selected GGUF profile requires Vulkan, but ggml-vulkan.dll "
                    "is absent from the installed llama-cpp-python package."
                )

        kwargs: dict[str, Any] = {
            "model_path": self._model_meta["file"],
            "n_ctx": self._model_meta["n_ctx"],
            "n_threads": n_threads,
            "use_mmap": bool(options.get("use_mmap", True)),
            "use_mlock": bool(options.get("use_mlock", False)),
            "seed": int(options.get("seed", 42)),
            "verbose": bool(options.get("verbose", False)),
        }
        for key in ("n_gpu_layers", "n_batch", "n_ubatch", "rope_freq_base", "rope_freq_scale"):
            if key in options and options[key] is not None:
                kwargs[key] = options[key]
        if gpu_layers is not None:
            kwargs["n_gpu_layers"] = int(gpu_layers)

        logger.info(
            "Llama runtime contract: backend=%s options=%s",
            gpu_backend or ("gpu-auto" if gpu_layers not in (None, 0) else "cpu"),
            {key: value for key, value in kwargs.items() if key != "model_path"},
        )
        return Llama(**kwargs)

    def _reload_model(self) -> None:
        """Reload the GGUF model to recover from native state corruption.

        Called when llama_decode returns -1 (GGML_ASSERT failure), which
        indicates the native llama.cpp context has been corrupted by a
        previous large generation. Reloading creates a fresh context.
        """
        model_path = self._model_meta["file"]
        logger.info("Reloading model with the same versioned runtime contract: %s", model_path)
        with self._lock:
            self._llm = self._create_llama()
        logger.info("Model reloaded successfully: %s", model_path)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._model_meta)

    def _estimate_tokens_rough(self, messages: list[dict[str, Any]]) -> int:
        # Include OpenAI tool-call metadata and tool observations in the
        # context estimate; content-only accounting underestimates agent turns.
        total = sum(
            len(json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=str))
            for message in messages
        )
        return max(1, total // 4)

    def validate_prompt(self, messages: list[dict[str, str]], max_tokens: int) -> None:
        prompt_tokens = self._estimate_tokens_rough(messages)
        available = self._model_meta.get("n_ctx", 16384)
        reserve = 256
        budget = available - reserve
        if prompt_tokens > budget:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "context_overflow",
                    "message": (
                        f"Prompt ~{prompt_tokens} tokens exceeds "
                        f"budget of {budget} (context={available}, reserve={reserve})."
                    ),
                    "prompt_tokens": prompt_tokens,
                    "max_context": available,
                    "budget": budget,
                },
            )

    def chat(
        self, messages: list[dict[str, str]], temperature: float, max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelEngineResult:
        self.validate_prompt(messages, max_tokens)

        safe_messages: list[dict[str, Any]] = []
        for msg in messages:
            normalized = {
                "role": str(msg.get("role", "user")).strip(),
                "content": msg.get("content") if msg.get("content") is not None else " ",
            }
            # Preserve the OpenAI chat protocol fields required for a valid
            # assistant-tool-call -> tool-observation exchange.
            for field in ("name", "tool_call_id", "tool_calls", "function_call"):
                if field in msg:
                    normalized[field] = msg[field]
            safe_messages.append(normalized)

        logger.info(
            "Inference: messages=%d prompt~%d max_tokens=%d temp=%.2f",
            len(safe_messages), self._estimate_tokens_rough(safe_messages),
            max_tokens, temperature,
        )

        # llama-cpp-python 0.3.16 Llama object is NOT thread-safe.
        # Serialize all create_chat_completion() calls to prevent
        # concurrent native access that causes llama_decode returned -1
        # and GGML_ASSERT failures.
        with self._lock:
            # OpenAI tool-calling passthrough: forward schemas to llama.cpp
            # (supported by qwen/llama chat templates). Only include when the
            # caller supplied them so normal chat payloads are untouched.
            completion_kwargs: dict[str, Any] = {
                "messages": safe_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if tools:
                completion_kwargs["tools"] = tools
            if tool_choice is not None:
                completion_kwargs["tool_choice"] = tool_choice
            if response_format is not None:
                response_type = response_format.get("type") if isinstance(response_format, dict) else None
                if response_type == "json_schema":
                    schema = (response_format.get("json_schema") or {}).get("schema")
                    if not isinstance(schema, dict):
                        raise ValueError("json_schema response_format requires a JSON Schema object")
                    try:
                        from llama_cpp import LlamaGrammar
                    except ImportError as exc:
                        # Fail closed: an unavailable grammar backend must not
                        # silently drop the caller's structured-output
                        # constraint and return unconstrained text.
                        raise RuntimeError(
                            "json_schema response_format requires llama_cpp's "
                            "LlamaGrammar, which is not available in this "
                            "interpreter (provider is not in-process llama_cpp)"
                        ) from exc
                    completion_kwargs["grammar"] = LlamaGrammar.from_json_schema(
                        json.dumps(schema), verbose=False,
                    )
                elif response_type == "json_object":
                    completion_kwargs["response_format"] = response_format
                else:
                    raise ValueError(f"Unsupported GGUF response_format type: {response_type!r}")
            try:
                response = self._llm.create_chat_completion(
                **completion_kwargs,
            )
            except RuntimeError as exc:
                exc_str = str(exc)
                logger.error("llama.cpp error: %s", exc_str)
                if "llama_decode returned" in exc_str or "GGML_ASSERT" in exc_str:
                    logger.info("Attempting model reload after decode error...")
                    try:
                        self._reload_model()
                        # Retry the identical request contract after a fresh
                        # native context. Never silently drop tool schemas,
                        # function selection or structured-output constraints.
                        response = self._llm.create_chat_completion(
                            **completion_kwargs,
                        )
                    except Exception as retry_exc:
                        logger.error("Retry after reload failed: %s", retry_exc)
                        raise HTTPException(
                            status_code=503,
                            detail={"error": "inference_failed", "message": str(retry_exc)},
                        ) from retry_exc
                else:
                    raise HTTPException(
                        status_code=503,
                        detail={"error": "inference_failed", "message": exc_str},
                    ) from exc
            except ValueError as exc:
                logger.error("llama.cpp value error: %s", exc)
                raise HTTPException(status_code=503, detail={"error": "inference_failed", "message": str(exc)}) from exc
            except MemoryError as exc:
                logger.error("llama.cpp OOM: %s", exc)
                raise HTTPException(status_code=503, detail={"error": "out_of_memory", "message": str(exc)}) from exc

            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise HTTPException(status_code=502, detail={"error": "empty_response", "message": "Model returned empty choices."})
            choice = choices[0]
            message = choice.get("message") if isinstance(choice, dict) else None
            text = message.get("content") if isinstance(message, dict) else None
            # Only native structured tool_calls are executable. Text that
            # resembles JSON is ordinary model content, never promoted to a
            # capability invocation by a regex compatibility layer.
            engine_tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
            if not isinstance(text, str) and not engine_tool_calls:
                raise HTTPException(status_code=502, detail={"error": "invalid_response", "message": "message.content must be a string."})
            usage = response.get("usage")
            logger.info(
                "Inference OK: finish=%s tokens=%s tool_calls=%d",
                choice.get("finish_reason"), usage.get("total_tokens") if usage else "?",
                len(engine_tool_calls) if isinstance(engine_tool_calls, list) else 0,
            )
            return ModelEngineResult(
                text=text or "",
                finish_reason=choice.get("finish_reason", "stop"),
                usage=usage,
                tool_calls=engine_tool_calls if isinstance(engine_tool_calls, list) else None,
            )


class ModelManager:
    def __init__(self, model_map: dict[str, str], default_model: str | None, *, config: Any | None = None):
        self._model_map = model_map
        self._default_model = default_model or (next(iter(model_map), None))
        self._config = config
        self._engines: dict[str, GGUFEngine] = {}
        # Per-model RUNTIME context limits (tokens). Defaults to the global
        # n_ctx; overridden per model by the local GGUF registry so every model
        # gets its own realistic budget instead of a blanket 16384.
        self._model_context_limits: dict[str, int] = {}
        # Explicit per-model backend/batch/thread profiles from LocalModelSpec.
        self._model_runtime_options: dict[str, dict[str, Any]] = {}
        # Eager resident model ids kept loaded (primary) to avoid reload hot path.
        self._resident_models: set[str] = set()
        # last_used (loading-epoch seconds) per model for truthful residency reporting.
        self._model_last_used: dict[str, float] = {}
        if config is not None:
            self._n_ctx = config.n_ctx
            self._n_threads = config.n_threads
            self._n_batch = config.n_batch
            self._n_ubatch = config.n_ubatch
            self._context_reserve_tokens = config.context_reserve_tokens
            self._min_generation_tokens = config.min_generation_tokens
            self._char_to_token_ratio = config.char_per_token
            self._memory_guard_ratio = config.memory_guard_ratio
            self._runtime_options = {
                "n_batch": config.n_batch,
                "n_ubatch": config.n_ubatch,
                "rope_freq_base": config.rope_freq_base,
                "rope_freq_scale": config.rope_freq_scale,
            }
        else:
            def _env_int(name: str, default: int) -> int:
                raw = os.getenv(name)
                if raw is None:
                    return default
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    return default
            def _env_float(name: str, default: float | None = None) -> float | None:
                raw = os.getenv(name)
                if raw is None:
                    return default
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    return default
            self._n_ctx = _env_int("N_CTX", _env_int("NIBLIT_CONTEXT_WINDOW", 16384))
            self._n_threads = _env_int("N_THREADS", 4)
            self._n_batch = _env_int("NIBLIT_N_BATCH", _env_int("N_BATCH", 1024))
            self._n_ubatch = _env_int("NIBLIT_N_UBATCH", _env_int("N_UBATCH", 512))
            self._context_reserve_tokens = _env_int("NIBLIT_CONTEXT_RESERVE_TOKENS", 512)
            self._min_generation_tokens = _env_int("NIBLIT_MIN_GENERATION_TOKENS", 64)
            self._char_to_token_ratio = max(1, _env_int("NIBLIT_CHAR_PER_TOKEN", 4))
            self._memory_guard_ratio = max(
                0.5, min(0.98, _env_float("NIBLIT_MEMORY_GUARD_RATIO", 0.92) or 0.92),
            )
            self._runtime_options = {
                "n_batch": self._n_batch,
                "n_ubatch": self._n_ubatch,
                "rope_freq_base": _env_float("NIBLIT_ROPE_FREQ_BASE", None),
                "rope_freq_scale": _env_float("NIBLIT_ROPE_FREQ_SCALE", None),
            }
        self._stats: dict[str, Any] = {
            "requests_total": 0,
            "context_trim_events": 0,
            "max_token_clamp_events": 0,
            "last_prompt_tokens_estimate": 0,
            "last_effective_max_tokens": 0,
            "last_context_usage_ratio": 0.0,
        }
        self._lock = threading.Lock()
        # One load lock per model so concurrent cold requests for the same
        # model start a single engine process.
        self._model_load_locks: dict[str, threading.Lock] = {}
        # Models served by an already-running OpenAI-compatible llama-server.
        # Cloud does not own that process, so it is tracked separately from the
        # in-process GGUF engines.
        self._external_models: dict[str, dict[str, Any]] = {}
        self._external_engines: dict[str, Any] = {}
        logger.info(
            "ModelManager initialized: models=%s default=%s n_ctx=%d n_threads=%d",
            list(model_map.keys()),
            self._default_model,
            self._n_ctx,
            self._n_threads,
        )

    def register_external_model(
        self, model_id: str, base_url: str, *, server_model_name: str = "",
        make_default: bool = True,
    ) -> None:
        """Register a model served by an external OpenAI-compatible server.

        The base URL is the provider contract: it is never written into this
        module, and no process is started here.
        """
        model_id = str(model_id or "").strip()
        base_url = str(base_url or "").strip().rstrip("/")
        if not model_id or not base_url:
            raise ValueError("model_id and base_url are required")
        with self._lock:
            self._model_map[model_id] = ""
            self._external_models[model_id] = {
                "base_url": base_url,
                "server_model_name": str(server_model_name or "").strip() or model_id,
            }
            if make_default and not self._default_model:
                self._default_model = model_id
        logger.info("Registered external inference model %s at %s", model_id, base_url)

    def is_external_model(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._external_models

    def _external_engine(self, model_id: str) -> Any:
        from app.external_openai_engine import ExternalOpenAIEngine

        with self._lock:
            engine = self._external_engines.get(model_id)
            if engine is not None:
                return engine
            spec = self._external_models[model_id]
            engine = ExternalOpenAIEngine(
                base_url=spec["base_url"],
                model_name=spec["server_model_name"],
                request_timeout=float(os.getenv("NIBLIT_LLAMA_SERVER_TIMEOUT", "120")),
            )
            self._external_engines[model_id] = engine
            return engine

    def get_default_model_info(self) -> dict[str, str]:
        with self._lock:
            model_id = self._default_model or ""
            model_path = self._model_map.get(model_id, "") if model_id else ""
        return {"model_id": model_id, "model_path": model_path}

    def configure_local_specs(self, specs: dict[str, object]) -> None:
        """Adopt per-model runtime contexts + residency from the local registry.

        ``specs`` is the LocalModelSpec dict (id -> spec) from
        ``app.local_models.discover_local_models()``.
        """
        with self._lock:
            for mid, spec in specs.items():
                ctx = getattr(spec, "runtime_context_limit", 0) or self._n_ctx
                self._model_context_limits[mid] = max(256, int(ctx))
                runtime_options = getattr(spec, "runtime_options", {}) or {}
                self._model_runtime_options[mid] = dict(runtime_options)
                if getattr(spec, "recommended_role", "") == "primary":
                    self._resident_models.add(mid)
                self._model_map.setdefault(mid, getattr(spec, "path", ""))
            if self._default_model not in self._model_map and self._model_map:
                self._default_model = next(iter(self._model_map), None)
            logger.info(
                "Local specs: contexts=%s resident=%s",
                {k: v for k, v in self._model_context_limits.items()},
                sorted(self._resident_models),
            )

    def runtime_options_for_model(self, model_id: str) -> dict[str, Any]:
        """Return global defaults merged with the model's explicit profile."""
        with self._lock:
            options = dict(self._runtime_options)
            options.update(self._model_runtime_options.get(model_id, {}))
            return options

    def model_context_limit(self, model_id: str) -> int:
        with self._lock:
            return max(256, int(self._model_context_limits.get(model_id, self._n_ctx)))

    def model_residency_info(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            return {
                "available": model_id in self._model_map,
                "loaded": model_id in self._engines or model_id in self._external_models,
                "resident": model_id in self._resident_models,
                "last_used": self._model_last_used.get(model_id),
            }

    def _available_model_ids(self) -> list[str]:
        return sorted(
            str(entry.get("id"))
            for entry in self.list_models()
            if isinstance(entry, dict) and entry.get("id")
        )

    def _unknown_model_detail(self, model_id: str) -> str:
        available = ", ".join(self._available_model_ids()) or "(none)"
        return f"Unknown model: {model_id}. Available models: {available}"

    def resolve_model_id(self, request_model: str | None, path_model: str | None) -> str:
        with self._lock:
            default = self._default_model
            model_keys = set(self._model_map.keys())
        model_id = request_model or path_model or default
        if not model_id:
            raise HTTPException(status_code=400, detail="No model provided.")
        # Known canonical model -> exact.
        if model_id in model_keys:
            if model_id == 'qwen2.5-coder-14b':
                from app.sidecar_gguf import sidecar_ready
                if not sidecar_ready():
                    raise HTTPException(status_code=503, detail='Selected 14B model service is offline')
            return model_id
        # Truthful alias resolution (llama3 -> llama3.2-1b, never Qwen).
        alias_target = (
            local_models.resolve_alias(model_id)
            if model_id not in model_keys
            else model_id
        )
        if alias_target in model_keys:
            if alias_target == 'qwen2.5-coder-14b':
                from app.sidecar_gguf import sidecar_ready
                if not sidecar_ready():
                    raise HTTPException(status_code=503, detail='Selected 14B model service is offline')
            return alias_target
        if is_known_alias(model_id):
            # Alias known but its target model file is missing.
            available = ", ".join(self._available_model_ids()) or "(none)"
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Alias '{model_id}' resolved to unavailable model "
                    f"'{alias_target}'. Available models: {available}"
                ),
            )
        # Explicit unknown model -> clean model_not_found naming the real ids.
        raise HTTPException(status_code=404, detail=self._unknown_model_detail(model_id))

    def get_active_model_id(self) -> str | None:
        with self._lock:
            return self._default_model

    def set_active_model(self, model_id: str) -> str:
        with self._lock:
            if model_id not in self._model_map:
                raise HTTPException(status_code=404, detail=self._unknown_model_detail(model_id))
            previous = self._default_model
            self._default_model = model_id
        logger.info("Active model switched: %s -> %s", previous, model_id)
        return previous or ""

    def _engine_type(self, model_id):
        if model_id == 'qwen2.5-coder-14b':
            from app.sidecar_gguf import Sidecar14BEngine
            return Sidecar14BEngine
        if os.getenv('NIBLIT_CLOUD_SHARED_GGUF','0')=='1' and model_id=='qwen2.5-coder-3b':
            from app.shared_gguf import SharedGGUFEngine
            return SharedGGUFEngine
        backend = os.getenv('NIBLIT_CLOUD_INFERENCE_BACKEND', '').strip().lower()
        server_bin = os.getenv('NIBLIT_LLAMA_SERVER_BIN', '').strip()
        if backend == 'llama_server' and server_bin and os.path.isfile(server_bin):
            from app.inference.llama_server import LlamaServerEngine
            return LlamaServerEngine
        return GGUFEngine

    def reload_model(self, model_id: str) -> bool:
        with self._lock:
            if model_id not in self._model_map:
                raise HTTPException(status_code=404, detail=self._unknown_model_detail(model_id))
            model_path = self._model_map[model_id]
        runtime_options = self.runtime_options_for_model(model_id)
        if not os.path.isfile(model_path):
            raise HTTPException(status_code=404, detail=f"Model file not found: {model_path}")
        with self._lock:
            previous_engine = self._engines.pop(model_id, None)
        if previous_engine is not None:
            close = getattr(previous_engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    logger.warning("Failed to stop previous engine for %s: %s", model_id, exc)
        self._stop_other_local_engines(model_id)
        try:
            engine_cls = self._engine_type(model_id)
            import inspect as _inspect
            engine_kwargs = ({"model_id": model_id}
                             if "model_id" in _inspect.signature(engine_cls).parameters else {})
            engine = engine_cls(
                model_path=model_path,
                n_ctx=self._n_ctx,
                n_threads=self._n_threads,
                runtime_options=runtime_options,
                **engine_kwargs,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        with self._lock:
            self._engines[model_id] = engine
        logger.info("Model reloaded successfully: %s", model_id)
        return True

    def list_models(self) -> list[dict[str, str]]:
        from app.sidecar_gguf import SIDECAR_MODEL, sidecar_ready
        return [{"id": model_id, "object": "model"} for model_id in self._model_map
                if model_id != SIDECAR_MODEL or sidecar_ready()]

    def get_model(self, model_id: str) -> dict[str, str]:
        if model_id not in self._model_map:
            raise HTTPException(status_code=404, detail=self._unknown_model_detail(model_id))
        return {"id": model_id, "object": "model"}

    def list_models_detailed(self) -> list[dict[str, Any]]:
        result = []
        for mid, path in self._model_map.items():
            result.append({
                "id": mid,
                "object": "model",
                "path": path,
                "loaded": mid in self._engines or mid in self._external_models,
            })
        return result

    def _model_load_lock(self, model_id: str) -> threading.Lock:
        with self._lock:
            lock = self._model_load_locks.get(model_id)
            if lock is None:
                lock = threading.Lock()
                self._model_load_locks[model_id] = lock
            return lock

    def _stop_other_local_engines(self, keep_model_id: str) -> None:
        """Release other supervised llama-server models before a new load.

        A second llama-server cannot fit next to the resident one on the local
        8 GB card; it stalls in Vulkan warmup and never reports ready. Stop
        the previous engine first so its GPU memory is free for the new model.
        """
        try:
            from app.inference.llama_server import LlamaServerEngine
        except Exception:
            return
        victims: list[tuple[str, Any]] = []
        with self._lock:
            for mid in list(self._engines):
                if mid != keep_model_id and isinstance(self._engines[mid], LlamaServerEngine):
                    victims.append((mid, self._engines.pop(mid)))
        for mid, eng in victims:
            try:
                eng.close()
                logger.info("Stopped resident model %s before loading %s", mid, keep_model_id)
            except Exception as exc:
                logger.warning("Failed to stop model %s before loading %s: %s", mid, keep_model_id, exc)

    def _get_or_load_engine(self, model_id: str, ctx_limit: int, runtime_options: dict[str, Any]) -> Any:
        """Return the engine for model_id, starting it on first use.

        Engine construction runs outside the manager lock. Starting a
        llama-server blocks until the model is loaded, and holding the lock
        there froze /health and every model lookup for the whole load.
        """
        with self._lock:
            engine = self._engines.get(model_id)
            if engine is not None:
                self._model_last_used[model_id] = time.time()
                return engine
        with self._model_load_lock(model_id):
            with self._lock:
                engine = self._engines.get(model_id)
                if engine is not None:
                    self._model_last_used[model_id] = time.time()
                    return engine
                model_path = self._model_map[model_id]
                n_threads = self._n_threads
            self._stop_other_local_engines(model_id)
            engine_cls = self._engine_type(model_id)
            import inspect as _inspect
            engine_kwargs = ({"model_id": model_id}
                             if "model_id" in _inspect.signature(engine_cls).parameters else {})
            try:
                engine = engine_cls(
                    model_path=model_path,
                    n_ctx=ctx_limit,
                    n_threads=n_threads,
                    runtime_options=runtime_options,
                    **engine_kwargs,
                )
            except RuntimeError as exc:
                logger.error("Model load failed for %s: %s", model_id, exc)
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            with self._lock:
                self._engines[model_id] = engine
                self._model_last_used[model_id] = time.time()
            return engine

    def chat(
        self, model_id: str, messages: list[dict[str, str]], temperature: float, max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelEngineResult:
        # Resolve the per-model context limit BEFORE taking the manager lock.
        # model_context_limit() acquires the same non-reentrant threading.Lock,
        # so calling it inside the critical section below self-deadlocked
        # every cold-engine request (the "inference hang").
        ctx_limit = self.model_context_limit(model_id)
        runtime_options = self.runtime_options_for_model(model_id)
        if self.is_external_model(model_id):
            engine = self._external_engine(model_id)
            plan = self._prepare_inference(
                messages=messages, max_tokens=max_tokens, model_id=model_id, tools=tools,
            )
            try:
                result = engine.chat(
                    messages=plan["messages"], temperature=temperature,
                    max_tokens=plan["effective_max_tokens"], tools=tools,
                    tool_choice=tool_choice, response_format=response_format,
                )
            except (RuntimeError, ValueError, MemoryError) as exc:
                logger.error("External inference error for model %s: %s", model_id, exc)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            with self._lock:
                self._stats["requests_total"] += 1
            return result
        engine = self._get_or_load_engine(model_id, ctx_limit, runtime_options)
        plan = self._prepare_inference(messages=messages, max_tokens=max_tokens, model_id=model_id, tools=tools)
        logger.debug(
            "chat request: model=%s messages=%d temperature=%s max_tokens=%d effective_max_tokens=%d",
            model_id, len(messages), temperature, max_tokens, plan["effective_max_tokens"],
        )
        try:
            result = engine.chat(
                messages=plan["messages"], temperature=temperature,
                max_tokens=plan["effective_max_tokens"], tools=tools,
                tool_choice=tool_choice, response_format=response_format,
            )
        except (RuntimeError, ValueError, MemoryError) as exc:
            logger.error("Inference error for model %s: %s", model_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        with self._lock:
            self._stats["requests_total"] += 1
            if plan["messages_truncated"]:
                self._stats["context_trim_events"] += 1
            if plan["effective_max_tokens"] < max_tokens:
                self._stats["max_token_clamp_events"] += 1
            self._stats["last_prompt_tokens_estimate"] = plan["prompt_tokens_estimate"]
            self._stats["last_effective_max_tokens"] = plan["effective_max_tokens"]
            self._stats["last_context_usage_ratio"] = round(plan["context_usage_ratio"], 4)
        return result

    def estimate_inference(self, messages: list[dict[str, str]], max_tokens: int, model_id: str | None = None, tools=None) -> dict[str, Any]:
        return self._prepare_inference(messages=messages, max_tokens=max_tokens, model_id=model_id, tools=tools)

    def runtime_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._stats,
                "context_window": self._n_ctx,
                "n_batch": self._n_batch,
                "n_ubatch": self._n_ubatch,
                "context_reserve_tokens": self._context_reserve_tokens,
                "memory_guard_ratio": self._memory_guard_ratio,
            }

    def _estimate_tokens(self, messages: list[dict[str, str]]) -> int:
        total_chars = 0
        for msg in messages:
            # Serialize the complete message contract so tool_calls,
            # tool_call_id, function arguments and names consume context budget.
            total_chars += len(json.dumps(
                msg, ensure_ascii=False, separators=(",", ":"), default=str,
            )) + _MESSAGE_OVERHEAD_CHARS
        return max(1, total_chars // self._char_to_token_ratio)

    def _prepare_inference(self, messages: list[dict[str, str]], max_tokens: int, model_id: str | None = None, tools=None) -> dict[str, Any]:
        source_messages = [dict(m) for m in messages]
        safe_messages = [dict(m) for m in messages]
        requested_max_tokens = max(1, int(max_tokens))
        # Model-specific context: use the selected model's runtime context, not
        # a blanket global. This is the ONLY place context limits are derived.
        ctx_limit = self.model_context_limit(model_id) if model_id else self._n_ctx
        target_ctx_budget = max(256, int(ctx_limit * self._memory_guard_ratio))
        tool_tokens=self._estimate_tokens([{'role':'system','content':json.dumps(tools,ensure_ascii=False)}])+256 if tools else 0
        prompt_tokens = self._estimate_tokens(safe_messages)+tool_tokens
        min_generation = max(16, min(self._min_generation_tokens, requested_max_tokens))
        max_prompt_budget = max(64, target_ctx_budget - max(self._context_reserve_tokens, min_generation))
        if tool_tokens+64>max_prompt_budget:raise HTTPException(413,'Tool schemas exceed the selected model context; choose a narrower registered tool set or larger context')
        messages_truncated = False
        if prompt_tokens > max_prompt_budget and safe_messages:
            kept: list[dict[str, str]] = []
            running_tokens = tool_tokens
            for msg in reversed(safe_messages):
                msg_tokens = self._estimate_tokens([msg])
                if kept and (running_tokens + msg_tokens) > max_prompt_budget:
                    messages_truncated = True
                    continue
                kept.append(msg)
                running_tokens += msg_tokens
                if running_tokens >= max_prompt_budget:
                    break
            safe_messages = list(reversed(kept)) or [source_messages[-1]]
            if safe_messages:
                prompt_tokens = self._estimate_tokens(safe_messages)+tool_tokens
            if prompt_tokens > max_prompt_budget and safe_messages:
                last = dict(safe_messages[-1])
                max_chars = max(64, (max_prompt_budget-tool_tokens) * self._char_to_token_ratio)
                if len(last.get("content", "")) > max_chars:
                    last["content"] = last["content"][-max_chars:]
                    safe_messages[-1] = last
                    messages_truncated = True
                prompt_tokens = self._estimate_tokens(safe_messages)+tool_tokens
        available_for_generation = max(1, target_ctx_budget - prompt_tokens - self._context_reserve_tokens)
        effective_max_tokens = max(1, min(requested_max_tokens, available_for_generation))
        context_usage_ratio = (prompt_tokens + effective_max_tokens) / max(1, ctx_limit)
        memory_pressure = min(1.0, (prompt_tokens + requested_max_tokens) / max(1, target_ctx_budget))
        return {
            "messages": safe_messages,
            "messages_truncated": messages_truncated,
            "prompt_tokens_estimate": prompt_tokens,
            "requested_max_tokens": requested_max_tokens,
            "effective_max_tokens": effective_max_tokens,
            "context_usage_ratio": context_usage_ratio,
            "memory_pressure": memory_pressure,
            "target_ctx_budget": target_ctx_budget,
            "model_id": model_id or self._default_model,
            "model_context_limit": ctx_limit,
            "available_completion_tokens": available_for_generation,
        }


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    temperature: float = _DEFAULT_TEMPERATURE
    max_tokens: int = _DEFAULT_MAX_TOKENS
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    intent: str | None = None
    execution_mode: str | None = None
    coherence_score: float | None = None
    constitutional_priority: str | None = None
    attention_budget: float | None = None
    resource_mode: str | None = None
    epoch_tag: str | None = None
    forecast_context: dict[str, Any] | None = None
    governance_context: dict[str, Any] | None = None
    tool_context: dict[str, Any] | None = None
    reflection_context: dict[str, Any] | None = None
    identity_context: dict[str, Any] | None = None
    governance: dict[str, Any] | None = None
    temporal: dict[str, Any] | None = None
    runtime: dict[str, Any] | None = None


class CompletionRequest(BaseModel):
    prompt: str
    n_predict: int = _DEFAULT_MAX_TOKENS
    temperature: float = _DEFAULT_TEMPERATURE
    stop: list[str] | None = None
    model: str | None = None
    # OpenAI-compatible aliases (VS Code / coding agents send these)
    max_tokens: int | None = None
    stream: bool = False


class InferenceRequest(BaseModel):
    inputs: str | None = None
    messages: list[dict[str, Any]] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    normalized: list[dict[str, str]] = []
    for item in messages:
        role = str(item.get("role", "user"))
        content = item.get("content")
        if not isinstance(content, str):
            raise HTTPException(status_code=400, detail="message content must be a string")
        normalized.append({"role": role, "content": content})
    return normalized


def _build_chat_response(model_id: str, result: ModelEngineResult) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": result.text}
    if result.tool_calls:
        message["tool_calls"] = result.tool_calls
    payload: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if result.tool_calls else result.finish_reason,
            }
        ],
    }
    if result.usage:
        payload["usage"] = result.usage
    return payload


def _register_configured_external_model(manager: Any, config: Any) -> None:
    """Register the configured external llama-server, if one is configured.

    ``LLAMA_CPP_SERVER_URL`` is the provider contract: Cloud does not start the
    process and does not know its host from code. It asks that server which
    model id it serves, so the registered model matches the real runtime. A
    server that cannot be read is an error, never a silent empty registry.
    """
    base_url = str(getattr(config, "llama_cpp_server_url", "") or "").strip()
    if not base_url:
        return
    model_id = str(getattr(config, "default_model_id", "") or "").strip() or "llama.cpp/default"
    server_model = ""
    try:
        import httpx

        with httpx.Client(timeout=3.0, trust_env=False) as client:
            listing = client.get(base_url.rstrip("/") + "/v1/models")
        if listing.status_code == 200:
            entries = (listing.json() or {}).get("data") or []
            if entries:
                server_model = str(entries[0].get("id") or "")
    except Exception as exc:
        raise RuntimeError(
            f"LLAMA_CPP_SERVER_URL {base_url!r} did not answer /v1/models: {exc}"
        ) from exc
    if not server_model:
        raise RuntimeError(
            f"LLAMA_CPP_SERVER_URL {base_url!r} listed no model; refusing to register an empty provider"
        )
    manager.register_external_model(model_id, base_url, server_model_name=server_model)
    logger.info(
        "External inference registered: model=%s server_model=%s base_url=%s",
        model_id, server_model, base_url,
    )


def create_app(model_manager: Any | None = None, config: Any | None = None) -> FastAPI:
    if config is None:
        config = _get_config()
    if model_manager is not None:
        _manager = model_manager
    else:
        models = config.model_map
        default_model = config.default_model
        _manager = ModelManager(models, default_model, config=config)
    _register_configured_external_model(_manager, config)
    if model_manager is None:
        # uvicorn imports this module instead of running the CLI block, so the
        # local GGUF specs must be adopted here too: per-model contexts, runtime
        # options and declared ports, for the models the operator configured.
        try:
            from app.local_models import discover_local_models
            configured_ids = set(config.model_map)
            local_specs = {
                mid: spec for mid, spec in discover_local_models().items()
                if mid in configured_ids
            }
            if local_specs and hasattr(_manager, "configure_local_specs"):
                _manager.configure_local_specs(local_specs)
        except Exception as exc:
            logger.warning("Local GGUF spec adoption failed: %s", exc)
    models = {entry["id"]: "" for entry in _manager.list_models()}
    _model_registry = _try_import_model_registry()

    _event_bus_mod   = _try_import("app.event_bus")
    _envelope_mod    = _try_import("app.cognitive_envelope")
    _governance_mod  = _try_import("app.cloud_governance")
    _temporal_mod    = _try_import("app.temporal_sync")
    _reflection_mod  = _try_import("app.reflection_engine")
    _orchestrator_mod = _try_import("app.model_orchestrator")
    _attention_mod   = _try_import("app.attention_allocator")
    _trading_mod     = _try_import("app.trading_runtime_bridge")
    _identity_mod    = _try_import("app.node_identity")
    _federation_mod  = _try_import("app.federation")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        import asyncio

        memory_runtime = None
        tracing_started = False
        application.state.memory_runtime = None
        application.state.vector_store = None
        try:
            try:
                from app.observability.tracing import init_tracing

                init_tracing(service_name="niblit-cloud-server")
                tracing_started = True
            except Exception as exc:
                logger.debug("Optional tracing init skipped: %s", exc)

            info = _manager.get_default_model_info()
            logger.info(
                "Niblit Cognitive Cloud Runtime: models=%s default=%s",
                list(models.keys()), info["model_id"] or "(none)",
            )
            if _orchestrator_mod:
                _orchestrator_mod.get_model_orchestrator(model_ids=list(models.keys()))
            if _identity_mod:
                _identity_mod.get_node_identity()
            if _federation_mod:
                _federation_mod.get_federation_manager()

            if (os.getenv("NIBLIT_EMBEDDINGS_DISABLED", "") or "").strip().lower() in {
                "1", "true", "yes", "on"
            }:
                application.state.memory_runtime_status = "disabled"
                application.state.memory_runtime_health = {
                    "status": "disabled",
                    "reason": "embeddings_disabled_by_configuration",
                }
                application.state.memory_runtime_initialized_at_utc = None
                application.state.memory_runtime_observability = {
                    "status": "disabled",
                    "startup_mode": "supervised_lifespan",
                    "initialized": False,
                    "initialized_at_utc": None,
                    "backend_selected": "disabled",
                    "pgvector_configured": False,
                    "pgvector_reachable": False,
                    "fallback_reason": "embeddings_disabled_by_configuration",
                }
            else:
                # This is the same process singleton used by derivative-memory
                # routes. CloudRuntime's CLI boot path also obtains this owner.
                from app.cognitive_gateway.memory_runtime import get_memory_runtime

                memory_runtime = await asyncio.to_thread(get_memory_runtime, config=config)
                health = await asyncio.to_thread(memory_runtime.initialize)
                backend = health.get("backend", "unknown")
                backend_health = health.get("backend_health") or {}
                embeddings_health = health.get("embeddings") or {}
                ready = (
                    backend == "pgvector"
                    and backend_health.get("status") == "healthy"
                    and embeddings_health.get("available") is True
                )
                application.state.memory_runtime = memory_runtime
                # Compatibility alias only: this is the exact store instance
                # owned by MemoryRuntime, never a second pool or DSN path.
                application.state.vector_store = getattr(memory_runtime, "_postgres", None)
                application.state.memory_runtime_health = health
                application.state.memory_runtime_status = "ready" if ready else "degraded"
                from datetime import datetime, timezone

                initialized_at = datetime.now(timezone.utc).isoformat()
                pgvector_configured = (
                    backend == "pgvector"
                    or getattr(memory_runtime, "_postgres", None) is not None
                )
                pgvector_reachable = (
                    backend == "pgvector"
                    and backend_health.get("status") == "healthy"
                )
                application.state.memory_runtime_initialized_at_utc = initialized_at
                application.state.memory_runtime_observability = {
                    "status": application.state.memory_runtime_status,
                    "startup_mode": "supervised_lifespan",
                    "initialized": True,
                    "initialized_at_utc": initialized_at,
                    "backend_selected": backend,
                    "pgvector_configured": bool(pgvector_configured),
                    "pgvector_reachable": bool(pgvector_reachable),
                    "fallback_reason": (
                        None if ready else
                        "pgvector_unavailable_or_embeddings_unavailable"
                    ),
                }
                logger.info(
                    "[MemoryRuntime] supervised startup status=%s backend=%s pgvector_configured=%s pgvector_reachable=%s",
                    application.state.memory_runtime_status,
                    backend,
                    bool(pgvector_configured),
                    bool(pgvector_reachable),
                )

            try:
                from app.trading.session_3h_adaptive_controller import (
                    auto_reconcile_on_boot_if_present,
                )

                application.state.trading_session_reconcile = await asyncio.to_thread(
                    auto_reconcile_on_boot_if_present
                )
            except Exception as exc:
                logger.debug("Optional trading session boot reconcile skipped: %s", exc)

            yield
        finally:
            if tracing_started:
                try:
                    from app.observability.tracing import shutdown_tracing

                    shutdown_tracing()
                except Exception as exc:
                    logger.debug("Optional tracing shutdown warning: %s", exc)
            if memory_runtime is not None:
                # reset_memory_runtime closes the shared pool and clears the
                # singleton so a subsequent lifespan can initialize afresh.
                from app.cognitive_gateway.memory_runtime import reset_memory_runtime

                await asyncio.to_thread(reset_memory_runtime)
            logger.info("Niblit Cognitive Cloud Runtime shutdown.")

    app = FastAPI(
        title="Niblit Cognitive Cloud Runtime",
        version="0.9.0",
        description="Niblit Cloud Server — inference layer. Backward compatible with OpenAI, HF, llama.cpp.",
        lifespan=lifespan,
    )
    try:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "tauri://localhost",
                "http://tauri.localhost",
                "https://niblit.local",
            ],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    except Exception:
        pass
    from app.shared_gguf import delegated_token
    @app.middleware('http')
    async def task_delegation_context(request, call_next):
        marker=delegated_token.set(request.headers.get('x-niblit-task-token'))
        try:return await call_next(request)
        finally:delegated_token.reset(marker)

    # RFC 9457 problem documents for the control-plane routers. Registered
    # before any router mounts so every ``Problem`` raised by a dependency is
    # answered with ``application/problem+json`` instead of a generic body.
    from app.problem_details import register_problem_handlers
    register_problem_handlers(app)

    app.state.model_manager = _manager
    app.state.cloud_config = config
    _cursor_gateway = get_cursor_gateway()
    cloud_ui_dir = Path(__file__).parent / "static" / "cloud_ui"
    app.mount("/ui", StaticFiles(directory=cloud_ui_dir), name="cloud-ui")

    @app.get("/", include_in_schema=False)
    def cloud_ui() -> FileResponse:
        return FileResponse(cloud_ui_dir / "index.html")

    @app.exception_handler(HTTPException)
    async def openai_http_exception_handler(request: Request, exc: HTTPException):
        # Preserve headers the raiser set (e.g. WWW-Authenticate on 401).
        if not _cursor_gateway.enabled:
            return JSONResponse(
                status_code=exc.status_code, content={"detail": exc.detail},
                headers=getattr(exc, "headers", None),
            )
        if not request.url.path.startswith("/v1/"):
            return JSONResponse(
                status_code=exc.status_code, content={"detail": exc.detail},
                headers=getattr(exc, "headers", None),
            )
        detail = exc.detail
        if isinstance(detail, dict) and "message" in detail:
            message = str(detail["message"])
        elif isinstance(detail, str):
            message = detail
        else:
            message = json.dumps(detail)
        _cursor_gateway.log_upstream_error(status_code=exc.status_code, detail=message)
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(message, status_code=exc.status_code),
        )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, duration_ms)
        if _identity_mod:
            try:
                _identity_mod.get_node_identity().increment_request()
            except Exception:
                pass
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness — process is up. Never reports inference state."""
        return {"status": "ok"}

    @app.get("/health")
    def health() -> JSONResponse:
        """Readiness — truthfully reflects inference availability.

        200 when at least one usable model/provider exists and the default
        model resolves; 503 ``degraded`` with ``default_model_unavailable``
        when boot succeeded but no usable inference path exists.
        """
        manager: ModelManager = app.state.model_manager
        models = manager.list_models()
        default_info = manager.get_default_model_info()
        default_id = default_info.get("model_id") or None
        usable_ids = {str(m.get("id")) for m in models if isinstance(m, dict) and m.get("id")}
        # Readiness means the *configured default* resolves to a registered
        # model. Any-model fallback would report ready while every request for
        # the default fails.
        inference_ready = bool(models) and bool(default_id) and default_id in usable_ids
        memory_observability = getattr(
            app.state,
            "memory_runtime_observability",
            {
                "status": "unknown",
                "startup_mode": "unknown",
                "initialized": False,
                "initialized_at_utc": None,
                "backend_selected": "unknown",
                "pgvector_configured": False,
                "pgvector_reachable": False,
                "fallback_reason": "memory_runtime_health_unavailable",
            },
        )
        # Read health from the exact store owned by MemoryRuntime. The
        # legacy app.state.vector_store name is only an identity alias.
        memory_runtime = getattr(app.state, "memory_runtime", None)
        pg_store = getattr(memory_runtime, "_postgres", None)
        pool = getattr(pg_store, "_pool", None) if pg_store is not None else None
        pgbouncer_pool_open = bool(pool is not None and not getattr(pool, "closed", True))
        if memory_runtime is not None:
            try:
                runtime_health = memory_runtime.health()
                runtime_backend = runtime_health.get("backend", "unknown")
                runtime_backend_health = runtime_health.get("backend_health") or {}
                runtime_embeddings = runtime_health.get("embeddings") or {}
                runtime_ready = (
                    runtime_backend == "pgvector"
                    and runtime_backend_health.get("status") == "healthy"
                    and runtime_embeddings.get("available") is True
                )
                memory_observability = dict(memory_observability)
                memory_observability.update({
                    "status": "ready" if runtime_ready else "degraded",
                    "initialized": True,
                    "backend_selected": runtime_backend,
                    "pgvector_configured": pg_store is not None,
                    "pgvector_reachable": (
                        runtime_backend == "pgvector"
                        and runtime_backend_health.get("status") == "healthy"
                    ),
                    "pool_open": pgbouncer_pool_open,
                    "backend_error_code": (
                        runtime_health.get("backend_error")
                        or runtime_backend_health.get("reason")
                    ),
                    "fallback_reason": (
                        None if runtime_ready else
                        str(
                            runtime_health.get("backend_error")
                            or runtime_backend_health.get("reason")
                            or ("embeddings_unavailable" if runtime_embeddings.get("available") is not True
                                else "pgvector_not_ready")
                        )[:100]
                    ),
                })
            except Exception:
                # Health must remain available even if an optional memory
                # probe fails; never claim the pool is reachable on exception.
                memory_observability = dict(memory_observability)
                memory_observability.update({
                    "status": "degraded",
                    "pgvector_reachable": False,
                    "pool_open": pgbouncer_pool_open,
                    "fallback_reason": "memory_runtime_health_probe_failed",
                })
        else:
            memory_observability = dict(memory_observability)
            memory_observability["pool_open"] = False
        cfg_obj = getattr(app.state, "cloud_config", None)
        temporal_target = getattr(cfg_obj, "temporal_target", "127.0.0.1:7233")
        embedding_backend = getattr(cfg_obj, "embedding_backend", "onnx")
        payload: dict[str, Any] = {
            "status": "ready" if inference_ready else "degraded",
            "api_ready": True,
            "inference_ready": inference_ready,
            "default_model": default_id,
            "models": sorted(usable_ids),
            "pgbouncer_pool_open": pgbouncer_pool_open,
            "temporal_target": temporal_target,
            "embedding_backend": embedding_backend,
            "memory_runtime": dict(memory_observability),
        }
        if not inference_ready:
            payload["reason"] = "default_model_unavailable"
            return JSONResponse(status_code=503, content=payload)
        return JSONResponse(content=payload)

    @app.get("/props")
    def props() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        info = manager.get_default_model_info()
        return {"model_path": info["model_path"], "total_slots": 1}

    @app.get("/v1/models")
    @app.get("/models")
    def list_models(request: Request) -> dict[str, Any]:
        start = _cursor_gateway.log_incoming(request, path="/v1/models", model=None)
        manager: ModelManager = app.state.model_manager
        payload = {"object": "list", "data": manager.list_models()}
        adapted = _cursor_gateway.adapt_models_response(payload)
        _cursor_gateway.log_complete(start, status_code=200)
        return adapted

    @app.get("/v1/models/detail")
    def list_models_detailed() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        config: Any = getattr(app.state, "cloud_config", None)
        aliases = {alias: (config.default_model_id or "") for alias in sorted(_LOCAL_MODEL_ALIASES)}
        return {
            "default": config.default_model_id or "",
            "aliases": {k: v for k, v in aliases.items() if v},
            "providers": {
                "qwen_server": bool(config.qwen_model_path and config.qwen_backend_bin),
                "ollama": bool(config.ollama_base_url),
                "openai": bool(config.openai_api_base or config.openai_api_key),
                "anthropic": bool(config.anthropic_api_key),
                "huggingface": bool(config.hf_api_key),
                "llama_cpp": bool(config.llama_cpp_server_url),
                "vllm": bool(config.vllm_api_base),
                "remote": bool(config.remote_api_base_url),
            },
            "models": manager.list_models_detailed(),
        }

    @app.get("/v1/config")
    def get_config_endpoint() -> dict[str, Any]:
        config: Any = getattr(app.state, "cloud_config", None)
        if config is None:
            return {"error": "config_not_loaded"}
        return config.summary()

    @app.get("/v1/models/{model_id}")
    @app.get("/models/{model_id}/info")
    def get_model(model_id: str) -> dict[str, str]:
        manager: ModelManager = app.state.model_manager
        return manager.get_model(model_id)

    def _extract_envelope(payload: ChatCompletionRequest) -> dict[str, Any]:
        if _envelope_mod is None:
            return {}
        raw: dict[str, Any] = {}
        if payload.intent is not None:
            raw["intent"] = payload.intent
        if payload.execution_mode is not None:
            raw["execution_mode"] = payload.execution_mode
        if payload.coherence_score is not None:
            raw["coherence_score"] = payload.coherence_score
        if payload.constitutional_priority is not None:
            raw["constitutional_priority"] = payload.constitutional_priority
        if payload.attention_budget is not None:
            raw["attention_budget"] = payload.attention_budget
        if payload.resource_mode is not None:
            raw["resource_mode"] = payload.resource_mode
        if payload.epoch_tag is not None:
            raw["epoch_tag"] = payload.epoch_tag
        if payload.forecast_context is not None:
            raw["forecast_context"] = payload.forecast_context
        if payload.governance_context is not None:
            raw["governance_context"] = payload.governance_context
        if payload.governance is not None:
            raw["governance"] = payload.governance
        if payload.temporal is not None:
            raw["temporal"] = payload.temporal
        if payload.runtime is not None:
            raw["runtime"] = payload.runtime
        if payload.tool_context is not None:
            raw["tool_context"] = payload.tool_context
        if payload.reflection_context is not None:
            raw["reflection_context"] = payload.reflection_context
        if payload.identity_context is not None:
            raw["identity_context"] = payload.identity_context
        return _envelope_mod.normalize_envelope(raw)

    @app.get("/v1/runtime")
    def runtime_detail() -> dict[str, Any]:
        """Health diagnostic endpoint for inference runtime."""
        manager: ModelManager = app.state.model_manager
        engine_info = {}
        for mid in manager._model_map:
            engine = manager._engines.get(mid)
            if engine:
                engine_info[mid] = {
                    "loaded": True,
                    "model_path": manager._model_map[mid],
                    "n_ctx": manager.model_context_limit(mid),
                    "n_threads": manager._n_threads,
                    "metadata": getattr(engine, "metadata", {}),
                }
            else:
                engine_info[mid] = {
                    "loaded": False,
                    "model_path": manager._model_map[mid],
                }
        return {
            "runtime": "niblit_cognitive_cloud_runtime",
            "models": manager.list_models(),
            "default_model": manager.get_default_model_info(),
            "engines": engine_info,
            "context_runtime": manager.runtime_stats(),
            "model_residency": {
                mid: manager.model_residency_info(mid) for mid in manager._model_map
            },
        }

    def _preflight_chat(
        payload: ChatCompletionRequest, path_model: str | None = None
    ) -> dict[str, Any]:
        """Deterministic preflight — MUST run before any StreamingResponse.

        Performs context estimation, attention allocation, governance validation
        and model resolution. Any rejection raises a normal HTTPException so the
        client receives a structured JSON error instead of a mid-stream failure.
        """
        request_id = uuid.uuid4().hex
        manager: ModelManager = app.state.model_manager
        logger.debug("preflight[%s] start", request_id)
        messages = _normalize_messages(payload.messages)
        # Resolve the requested model FIRST (truthful aliases; explicit unknown
        # -> clean model_not_found) so governance/budget use the right context.
        resolver = getattr(manager, "resolve_model_id", None)
        # An explicitly requested model (body or path) must not be silently
        # overridden by orchestrator latency-based rerouting later in
        # preflight: the caller asked for a specific model.
        explicit_selection = bool(payload.model or path_model)
        if resolver is None:
            from app.main import ModelManager as _MM
            resolved_model = payload.model or path_model or manager.get_default_model_info().get("model_id")
        else:
            resolved_model = resolver(payload.model or path_model, path_model)
        logger.debug("preflight[%s] resolved model=%s", request_id, resolved_model)
        inference_plan = manager.estimate_inference(
            messages=messages, max_tokens=payload.max_tokens, model_id=resolved_model, **({"tools":payload.tools} if payload.tools else {})
        )
        logger.debug("preflight[%s] estimated prompt=%s", request_id, inference_plan["prompt_tokens_estimate"])
        envelope = _extract_envelope(payload)
        if inference_plan["memory_pressure"] >= 0.85:
            envelope["resource_mode"] = "conservative"
            runtime_ctx = dict(envelope.get("runtime") or {})
            runtime_ctx["mode"] = "cautious"
            runtime_ctx["attention_pressure"] = min(1.0, inference_plan["memory_pressure"])
            envelope["runtime"] = runtime_ctx
        allocation = None
        if _attention_mod:
            logger.debug("preflight[%s] attention start", request_id)
            try:
                allocation = _attention_mod.get_attention_allocator().score_request(
                    request_id, envelope=envelope
                )
                if not allocation.granted:
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "error": "attention_overload",
                            "message": "Runtime is overloaded. Request denied by attention allocator.",
                            "rationale": allocation.to_dict(),
                        },
                    )
            except HTTPException:
                raise
            except Exception:
                pass
            logger.debug("preflight[%s] attention done", request_id)
        governance_vetoed = False
        if _governance_mod:
            logger.debug("preflight[%s] governance start", request_id)
            try:
                verdict = _governance_mod.get_cloud_governance().validate(
                    action="chat_inference",
                    context={
                        "prompt_tokens_estimate": inference_plan["prompt_tokens_estimate"],
                        # Pass the RAW requested max_tokens so governance can see
                        # the true request size (for clamp/rejection logging) while
                        # the effective clamped value is used for actual inference.
                        "requested_max_tokens": int(payload.max_tokens),
                        "effective_max_tokens": inference_plan["effective_max_tokens"],
                        "estimated_total_tokens": int(payload.max_tokens) + inference_plan["prompt_tokens_estimate"],
                        "context_window": inference_plan["model_context_limit"],
                    },
                    envelope=envelope,
                    messages=messages,
                    max_tokens=int(payload.max_tokens),
                )
                if not verdict.allowed:
                    governance_vetoed = True
                    raise HTTPException(
                        status_code=403,
                        detail={
                            "error": "governance_violation",
                            "message": verdict.reason,
                            "violated": verdict.violated,
                            "rationale": verdict.rationale,
                        },
                    )
            except HTTPException:
                raise
            except Exception:
                pass
            logger.debug("preflight[%s] governance done", request_id)
        if _temporal_mod:
            try:
                _temporal_mod.get_temporal_sync().record_request(
                    coherence=float(envelope.get("coherence_score", 1.0)),
                    epoch_tag=str(envelope.get("epoch_tag", "")),
                )
            except Exception:
                pass
        available_models = list(manager._model_map.keys())
        request_model_id = resolved_model
        if _orchestrator_mod and len(available_models) > 1 and not explicit_selection:
            try:
                decision = _orchestrator_mod.get_model_orchestrator().route(
                    available_models=available_models,
                    default_model=request_model_id,
                    envelope=envelope,
                )
                if decision.model_id in available_models:
                    request_model_id = decision.model_id
            except Exception:
                pass
        return {
            "request_id": request_id,
            "manager": manager,
            "messages": messages,
            "inference_plan": inference_plan,
            "envelope": envelope,
            "allocation": allocation,
            "governance_vetoed": governance_vetoed,
            "model_id": request_model_id,
            # resolved model before any orchestrator rerouting
            "resolved_model": resolved_model,
            # Governance clamp: ceiling on completion tokens for this request.
            "effective_max_tokens": min(
                int(payload.max_tokens),
                int(getattr(_governance_mod.get_cloud_governance(), "status", lambda: {})().get(
                    "max_tokens_limit", 8192
                ) if _governance_mod else 8192),
            ),
        }

    def handle_chat(
        payload: ChatCompletionRequest,
        path_model: str | None = None,
        preflight: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        start_ms = time.perf_counter() * 1000
        pre = preflight if preflight is not None else _preflight_chat(payload, path_model)
        request_id = pre["request_id"]
        manager: ModelManager = pre["manager"]
        messages = pre["messages"]
        inference_plan = pre["inference_plan"]
        envelope = pre["envelope"]
        allocation = pre["allocation"]
        governance_vetoed = pre["governance_vetoed"]
        request_model_id = pre["model_id"]
        result = manager.chat(
            model_id=request_model_id,
            messages=messages,
            temperature=payload.temperature,
            max_tokens=pre.get("effective_max_tokens", payload.max_tokens),
            tools=payload.tools,
            tool_choice=payload.tool_choice,
            response_format=payload.response_format,
        )
        end_ms = time.perf_counter() * 1000
        latency_ms = end_ms - start_ms
        token_count = (result.usage or {}).get("completion_tokens", 0)
        if _orchestrator_mod:
            try:
                _orchestrator_mod.get_model_orchestrator().record_outcome(
                    request_model_id, success=True, latency_ms=latency_ms, quality=0.8
                )
            except Exception:
                pass
        if _reflection_mod:
            try:
                quality = min(1.0, max(0.0, 1.0 - latency_ms / 10_000))
                _reflection_mod.get_reflection_engine().record_turn(
                    quality=quality,
                    latency_ms=latency_ms,
                    coherence=float(envelope.get("coherence_score", 1.0)),
                    model_id=request_model_id,
                    intent=str(envelope.get("intent", "conversational")),
                    governance_vetoed=governance_vetoed,
                    token_count=token_count,
                )
            except Exception:
                pass
        if _attention_mod and allocation:
            try:
                _attention_mod.get_attention_allocator().release(request_id)
            except Exception:
                pass
        response = _build_chat_response(request_model_id, result)
        # Model-identity provenance: requested vs resolved vs executed.
        # The executed model is authoritative (it is what ModelManager ran);
        # fallback is only true when resolution changed the caller's request.
        requested_raw = payload.model or path_model
        response["niblit_model"] = {
            "request_id": request_id,
            "requested_model": requested_raw,
            "resolved_model": pre.get("resolved_model") if requested_raw else None,
            "executed_model": request_model_id,
            "fallback": bool(requested_raw) and request_model_id != requested_raw,
        }
        if envelope.get("intent"):
            response["cognitive"] = {
                "request_id": request_id,
                "intent": envelope.get("intent"),
                "governance_mode": (envelope.get("governance") or {}).get("governance_mode", "normal"),
                "latency_ms": round(latency_ms, 1),
                "context": {
                    "window": manager.runtime_stats().get("context_window"),
                    "prompt_tokens_estimate": inference_plan["prompt_tokens_estimate"],
                    "effective_max_tokens": manager.runtime_stats().get("last_effective_max_tokens"),
                    "messages_truncated": bool(inference_plan["messages_truncated"]),
                    "memory_pressure": round(inference_plan["memory_pressure"], 4),
                },
            }
        return response

    def stream_chat_completion(
        payload: ChatCompletionRequest,
        path_model: str | None = None,
        preflight: dict[str, Any] | None = None,
    ) -> Generator[str, None, None]:
        # ``preflight`` MUST have been evaluated eagerly by the route handler
        # before StreamingResponse was constructed, so governance/context
        # rejections surface as normal JSON errors — never mid-stream.
        response = handle_chat(payload, path_model, preflight=preflight)
        model_id = str(response.get("model", payload.model or ""))
        choice = ((response.get("choices") or [{}])[0]) if isinstance(response, dict) else {}
        message = choice.get("message") if isinstance(choice, dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created_ts = int(time.time())
        first = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
        }
        final = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(first)}\n\n"
        yield f"data: {json.dumps(final)}\n\n"
        # Non-OpenAI extension frame carrying authoritative execution metadata
        # so streaming clients can surface Selected vs Executed truthfully.
        if isinstance(response, dict) and response.get("niblit_model"):
            yield f"data: {json.dumps({'niblit_model': response['niblit_model']})}\n\n"
        yield "data: [DONE]\n\n"

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    @app.post("/v1/models/{path_model}/chat/completions")
    def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        path_model: str | None = None,
    ) -> Any:
        manager: ModelManager = app.state.model_manager
        available_models = [entry["id"] for entry in manager.list_models()]
        default_model = manager.get_active_model_id()
        adapted, gw_ctx = _cursor_gateway.prepare_chat(
            payload, path_model=path_model,
            available_models=available_models, default_model=default_model,
        )
        model = _cursor_gateway.resolve_request_model(adapted, path_model)
        start = _cursor_gateway.log_incoming(request, path="/v1/chat/completions", model=model)
        try:
            if adapted.stream:
                # Eager deterministic preflight BEFORE constructing the
                # StreamingResponse: governance/context/attention rejections
                # must surface as structured JSON errors, never as mid-stream
                # "response already started" failures.
                stream_preflight = _preflight_chat(adapted, path_model)
                return StreamingResponse(
                    _cursor_gateway.wrap_stream(
                        stream_chat_completion(adapted, path_model, preflight=stream_preflight),
                        start=start, model=model, ctx=gw_ctx,
                    ),
                    media_type="text/event-stream",
                    headers=_cursor_gateway.stream_headers,
                )
            response = _cursor_gateway.adapt_chat_response(handle_chat(adapted, path_model))
            _cursor_gateway.finalize_chat(gw_ctx, response=response, status_code=200)
            _cursor_gateway.log_complete(start, status_code=200, model=model)
            return response
        except HTTPException as exc:
            _cursor_gateway.finalize_chat(gw_ctx, status_code=exc.status_code, error=_detail_to_message(exc.detail))
            raise

    @app.post("/completion")
    def legacy_completion(payload: CompletionRequest) -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        model_id = manager.resolve_model_id(payload.model, None)
        messages: list[dict[str, str]] = [{"role": "user", "content": payload.prompt}]
        result = manager.chat(
            model_id=model_id, messages=messages,
            temperature=payload.temperature, max_tokens=payload.n_predict,
        )
        return {"content": result.text}

    @app.post("/v1/completions")
    @app.post("/completions")
    def openai_completions(payload: CompletionRequest, request: Request) -> Any:
        """OpenAI-compatible legacy completions endpoint.

        Routed through the SAME authoritative preflight + ModelManager path as
        ``/v1/chat/completions`` — no second inference engine. Supports
        ``model``/``max_tokens``/``temperature``/``stream``.
        """
        max_tokens = payload.max_tokens if payload.max_tokens is not None else payload.n_predict
        chat_payload = ChatCompletionRequest(
            model=payload.model,
            messages=[{"role": "user", "content": payload.prompt}],
            temperature=payload.temperature,
            max_tokens=max_tokens,
            stream=payload.stream,
        )
        model = _cursor_gateway.resolve_request_model(chat_payload, None)
        start = _cursor_gateway.log_incoming(request, path="/v1/completions", model=model)
        try:
            if payload.stream:
                # Eager preflight before StreamingResponse (same contract as
                # chat streaming): governed rejections stay clean JSON errors.
                stream_preflight = _preflight_chat(chat_payload, None)

                def _completion_stream() -> Generator[str, None, None]:
                    response = handle_chat(chat_payload, None, preflight=stream_preflight)
                    choice = ((response.get("choices") or [{}])[0]) if isinstance(response, dict) else {}
                    message = choice.get("message") if isinstance(choice, dict) else {}
                    text = message.get("content", "") if isinstance(message, dict) else ""
                    completion_id = f"cmpl-{uuid.uuid4().hex}"
                    created_ts = int(time.time())
                    first = {
                        "id": completion_id,
                        "object": "text_completion.chunk",
                        "created": created_ts,
                        "model": response.get("model", model or ""),
                        "choices": [{"text": text, "index": 0, "finish_reason": None}],
                    }
                    final = {
                        "id": completion_id,
                        "object": "text_completion.chunk",
                        "created": created_ts,
                        "model": response.get("model", model or ""),
                        "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(first)}\n\n"
                    yield f"data: {json.dumps(final)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    _cursor_gateway.wrap_stream(
                        _completion_stream(), start=start, model=model, ctx=None
                    ),
                    media_type="text/event-stream",
                    headers=_cursor_gateway.stream_headers,
                )

            preflight = _preflight_chat(chat_payload, None)
            response = handle_chat(chat_payload, None, preflight=preflight)
            choice = ((response.get("choices") or [{}])[0]) if isinstance(response, dict) else {}
            message = choice.get("message") if isinstance(choice, dict) else {}
            text = message.get("content", "") if isinstance(message, dict) else ""
            return {
                "id": f"cmpl-{uuid.uuid4().hex}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": response.get("model", model or ""),
                "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
                # Real usage from the engine — never fabricated.
                "usage": response.get("usage") or {},
            }
        except HTTPException:
            raise

    @app.post("/models/{path_model}")
    def inference_api(path_model: str, payload: InferenceRequest) -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        model_id = manager.resolve_model_id(payload.model, path_model)
        if payload.messages:
            messages = _normalize_messages(payload.messages)
        elif payload.inputs:
            messages = [{"role": "user", "content": payload.inputs}]
        else:
            raise HTTPException(status_code=400, detail="Provide either inputs or messages")
        temperature = float(payload.parameters.get("temperature", _DEFAULT_TEMPERATURE))
        max_tokens = int(payload.parameters.get("max_new_tokens", _DEFAULT_MAX_TOKENS))
        result = manager.chat(
            model_id=model_id, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
        return {"generated_text": result.text, "model": model_id}

    @app.post("/v1/cognitive/chat")
    def cognitive_chat(payload: ChatCompletionRequest) -> dict[str, Any]:
        return handle_chat(payload)

    # ── Runtime status endpoints ───────────────────────────────────────────

    @app.get("/v1/runtime/status")
    def runtime_status() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        status: dict[str, Any] = {
            "runtime": "niblit_cognitive_cloud_runtime",
            "version": "0.9.0",
            "phase": "omega.9",
            "models": manager.list_models(),
            "default_model": manager.get_default_model_info(),
            "context_runtime": manager.runtime_stats(),
        }
        if _identity_mod:
            try:
                status["node"] = _identity_mod.get_node_identity().snapshot().to_dict()
            except Exception:
                pass
        if _temporal_mod:
            try:
                status["temporal"] = _temporal_mod.get_temporal_sync().status()
            except Exception:
                pass
        if _attention_mod:
            try:
                status["attention"] = _attention_mod.get_attention_allocator().status()
            except Exception:
                pass
        return status

    @app.get("/v1/runtime/coherence")
    def runtime_coherence() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _temporal_mod:
            try:
                result = _temporal_mod.get_temporal_sync().status()
            except Exception:
                result = {"error": "temporal_sync_unavailable"}
        return result

    @app.get("/v1/runtime/governance")
    def runtime_governance() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _governance_mod:
            try:
                result = _governance_mod.get_cloud_governance().status()
            except Exception:
                result = {"error": "governance_unavailable"}
        return result

    @app.get("/v1/runtime/attention")
    def runtime_attention() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _attention_mod:
            try:
                result = _attention_mod.get_attention_allocator().status()
            except Exception:
                result = {"error": "attention_allocator_unavailable"}
        return result

    @app.get("/v1/runtime/models")
    def runtime_models() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        result: dict[str, Any] = {"registered_models": manager.list_models()}
        if _orchestrator_mod:
            try:
                result["orchestrator"] = _orchestrator_mod.get_model_orchestrator().status()
            except Exception:
                result["orchestrator_error"] = "unavailable"
        return result

    class ModelSwitchRequest(BaseModel):
        model_id: str

    @app.get("/v1/runtime/model/active")
    def get_active_model() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        active = manager.get_active_model_id()
        return {"active_model": active or "", "available_models": [m["id"] for m in manager.list_models()]}

    @app.post("/v1/runtime/model/switch")
    def switch_model(payload: ModelSwitchRequest) -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        reloaded = manager.reload_model(payload.model_id)
        previous = manager.set_active_model(payload.model_id)
        if _orchestrator_mod:
            try:
                _orchestrator_mod.get_model_orchestrator().register_model(payload.model_id)
            except Exception as exc:
                logger.warning("switch_model: orchestrator registration failed: %s", exc)
        logger.info("Model switch requested: %s -> %s", previous, payload.model_id)
        return {"status": "switched", "active_model": payload.model_id, "previous_model": previous, "reloaded": reloaded}

    class EmbeddingsRequest(BaseModel):
        input: str | list[str]
        model: str = "e5-small-onnx-384"
        input_type: str = "text"  # query | passage | text

    @app.post("/v1/embeddings")
    def create_embeddings(payload: EmbeddingsRequest) -> dict[str, Any]:
        from app.inference.onnx_embedder import OnnxEmbedder
        texts = [payload.input] if isinstance(payload.input, str) else list(payload.input)
        if not texts or len(texts) > 64:
            raise HTTPException(status_code=400, detail="input must contain 1..64 strings")
        kind = (payload.input_type or "text").strip().lower()
        prefix = "query: " if kind == "query" else ("passage: " if kind == "passage" else "")
        prefixed = [f"{prefix}{t}" for t in texts]
        embedder = getattr(app.state, "_onnx_embedder", None)
        if embedder is None:
            from app.config import default_onnx_model_dir
            model_dir = default_onnx_model_dir()
            embedder = OnnxEmbedder(model_dir=model_dir)
            app.state._onnx_embedder = embedder
        vecs = embedder.embed_texts(prefixed)
        dims = int(vecs.shape[1]) if len(vecs.shape) == 2 else 384
        return {
            "object": "list",
            "model": payload.model,
            "dimensions": dims,
            "preprocessing": f"e5.{kind}",
            "data": [
                {"object": "embedding", "index": idx, "embedding": vec.tolist()}
                for idx, vec in enumerate(vecs)
            ],
        }

    class RerankRequest(BaseModel):
        query: str
        documents: list[str]
        top_n: int | None = None
        model: str = "e5-small-onnx-384"

    @app.post("/v1/rerank")
    def rerank_documents(payload: RerankRequest) -> dict[str, Any]:
        import numpy as np
        from app.inference.onnx_embedder import OnnxEmbedder
        if not payload.documents:
            return {"model": payload.model, "results": []}
        embedder = getattr(app.state, "_onnx_embedder", None)
        if embedder is None:
            from app.config import default_onnx_model_dir
            model_dir = default_onnx_model_dir()
            embedder = OnnxEmbedder(model_dir=model_dir)
            app.state._onnx_embedder = embedder
        q_vec = embedder.embed_texts([f"query: {payload.query}"])[0]
        d_vecs = embedder.embed_texts([f"passage: {doc}" for doc in payload.documents])
        scores = np.dot(d_vecs, q_vec).tolist()
        ranked = sorted(
            [{"index": i, "relevance_score": float(s), "document": payload.documents[i]} for i, s in enumerate(scores)],
            key=lambda item: item["relevance_score"],
            reverse=True,
        )
        if payload.top_n is not None and payload.top_n > 0:
            ranked = ranked[: int(payload.top_n)]
        return {"model": payload.model, "results": ranked}

    @app.get("/v1/runtime/resources")
    def runtime_resources() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        return {
            "active_model": manager.get_active_model_id() or "",
            "loaded_models": [m["id"] for m in manager.list_models() if m.get("loaded")],
            "backend": os.getenv("NIBLIT_CLOUD_INFERENCE_BACKEND", "llama_cpp"),
        }

    @app.get("/v1/runtime/reflection")
    def runtime_reflection() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _reflection_mod:
            try:
                re = _reflection_mod.get_reflection_engine()
                status = re.status()
                snap = re.last_snapshot()
                result = {**status, "last_snapshot": snap.to_dict() if snap else None}
            except Exception:
                result = {"error": "reflection_unavailable"}
        return result

    @app.get("/v1/runtime/trading")
    def runtime_trading() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _trading_mod:
            try:
                bridge = _trading_mod.get_trading_bridge()
                bridge.refresh()
                result = bridge.status()
            except Exception:
                result = {"error": "trading_bridge_unavailable"}
        return result

    @app.get("/v1/runtime/epoch")
    def runtime_epoch() -> dict[str, Any]:
        if _temporal_mod:
            try:
                ts = _temporal_mod.get_temporal_sync()
                return {"epoch_id": ts.current_epoch(), "coherence": round(ts.coherence(), 4), "status": ts.status()}
            except Exception:
                pass
        return {"epoch_id": int(time.time()), "coherence": 1.0}

    @app.get("/v1/runtime/mode")
    def runtime_mode() -> dict[str, Any]:
        mode = _normalize_runtime_mode(os.getenv("NIBLIT_RUNTIME_MODE", "normal"))
        strict = None
        reasons: list[str] = []
        if _governance_mod:
            try:
                g = _governance_mod.get_cloud_governance().status()
                strict = g.get("strict_mode")
                if g.get("block_rate", 0.0) > 0.2:
                    mode = "cautious"
                    reasons.append("governance_block_rate")
            except Exception:
                pass
        if _attention_mod:
            try:
                if _attention_mod.get_attention_allocator().status().get("overload"):
                    mode = "survival"
                    reasons.append("attention_overload")
            except Exception:
                pass
        if _federation_mod:
            try:
                fed = _federation_mod.get_federation_manager().status()
                connectivity = ((fed.get("topology") or {}).get("connectivity") or "").lower()
                if connectivity in {"offline", "disconnected"}:
                    mode = "lockdown"
                    reasons.append("federation_disconnected")
            except Exception:
                pass
        mode = _normalize_runtime_mode(mode)
        return {
            "mode": mode,
            "governance_mode": mode,
            "strict_governance": strict,
            "phase": "omega.9",
            "resource_adaptation": "attention_economy",
            "reasons": reasons,
        }

    @app.get("/v1/runtime/node")
    def runtime_node() -> dict[str, Any]:
        node: dict[str, Any] = {}
        if _identity_mod:
            try:
                node = _identity_mod.get_node_identity().snapshot().to_dict()
            except Exception:
                node = {}
        if _federation_mod:
            try:
                node["federation"] = _federation_mod.get_federation_manager().status()
            except Exception:
                pass
        return node

    @app.get("/v1/runtime/topology")
    def runtime_topology() -> dict[str, Any]:
        profile = os.getenv("NIBLIT_PROFILE", "cloud-server")
        mode = runtime_mode().get("mode", "normal")
        topology: dict[str, Any] = {
            "profile": profile,
            "runtime_mode": _normalize_runtime_mode(mode),
            "governance_mode": _normalize_runtime_mode(mode),
            "compatibility": {
                "schema_version": "2.x",
                "event_contract_version": "omega-7",
                "governance_contract_version": "1.x",
                "advisor_protocol_version": "2.x",
                "runtime_mode_contract": "2026.05",
            },
        }
        if _identity_mod:
            try:
                snap = _identity_mod.get_node_identity().snapshot()
                topology["node"] = snap.to_dict()
            except Exception:
                pass
        if _federation_mod:
            try:
                fed = _federation_mod.get_federation_manager().status()
                topology["federation"] = fed
                topology["connectivity"] = ((fed.get("topology") or {}).get("connectivity") or "standalone")
            except Exception:
                topology["connectivity"] = "unknown"
        else:
            topology["connectivity"] = "unknown"
        return topology

    def _build_runtime_envelope_snapshot() -> dict[str, Any]:
        ts = int(time.time())
        mode_info = runtime_mode()
        mode = str(mode_info.get("mode", "normal"))
        base: dict[str, Any] = {}
        if _envelope_mod is not None:
            try:
                base = _envelope_mod.normalize_envelope({})
            except Exception:
                base = {}
        envelope: dict[str, Any] = {
            "schema_version": "2.x",
            "timestamp": ts,
            "runtime": dict(base.get("runtime") or {}),
            "governance": dict(base.get("governance") or {}),
            "temporal": dict(base.get("temporal") or {}),
            "resources": dict(base.get("resources") or {}),
            "reflection": dict(base.get("reflection") or {}),
            "risk": dict(base.get("risk") or {}),
        }
        envelope["runtime"]["mode"] = mode
        envelope["runtime"]["runtime_health"] = 0.95
        envelope["runtime"]["attention_pressure"] = 0.15
        envelope["runtime"]["runtime_pressure"] = 0.15
        envelope["governance"]["governance_mode"] = mode
        envelope["governance"]["survival_mode"] = mode in {"survival", "lockdown"}
        envelope["governance"]["constitution_passed"] = mode != "lockdown"
        envelope["temporal"]["epoch_id"] = ts
        envelope["temporal"]["coherence_score"] = 0.85
        envelope["temporal"]["coherence_drift"] = 0.0
        envelope["resources"]["cognitive_budget"] = 1.0
        envelope["resources"]["attention_available"] = 1.0
        if _temporal_mod:
            try:
                temporal_status = _temporal_mod.get_temporal_sync().status()
                if isinstance(temporal_status, dict):
                    envelope["temporal"].update(temporal_status)
                    envelope["temporal"]["coherence_score"] = float(
                        temporal_status.get("coherence", envelope["temporal"]["coherence_score"])
                    )
            except Exception:
                pass
        if _governance_mod:
            try:
                gov_status = _governance_mod.get_cloud_governance().status()
                if isinstance(gov_status, dict):
                    envelope["governance"].update(gov_status)
            except Exception:
                pass
        if _attention_mod:
            try:
                att = _attention_mod.get_attention_allocator().status()
                if isinstance(att, dict):
                    overload = bool(att.get("overload"))
                    envelope["resources"]["attention_available"] = 0.25 if overload else 1.0
                    envelope["runtime"]["attention_pressure"] = 0.85 if overload else 0.15
            except Exception:
                pass
        return envelope

    @app.get("/niblit/runtime")
    @app.get("/v1/runtime/envelope")
    def runtime_envelope_snapshot() -> dict[str, Any]:
        return _build_runtime_envelope_snapshot()

    @app.get("/v1/runtime/diagnostics")
    def runtime_diagnostics() -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        diagnostics: dict[str, Any] = {
            "runtime_health": 1.0,
            "inference_pressure": {},
            "attention_pressure": {},
            "context_runtime": {},
            "model_latency_ema": {},
            "governance_violations": {},
            "thermal_resource_state": {
                "cpu_load": None, "memory_pressure": None,
                "resource_mode": "balanced",
                "note": "Host thermal metrics are not available in-process.",
            },
            "reflection_statistics": {},
            "coherence_drift": {},
            "federation": {"status": "standalone"},
            "topology": {},
        }
        try:
            # ``health`` returns a JSONResponse, not a dictionary. Use its
            # HTTP status so diagnostics does not call ``.get`` on the
            # response object (and so readiness remains truthful).
            diagnostics["runtime_health"] = 1.0 if health().status_code == 200 else 0.0
        except Exception:
            diagnostics["runtime_health"] = 0.0
        if _attention_mod:
            try:
                a = _attention_mod.get_attention_allocator().status()
                diagnostics["attention_pressure"] = a
                diagnostics["inference_pressure"] = {
                    "active_requests": a.get("active_requests", 0),
                    "max_queue": a.get("max_queue", 0),
                    "pressure_ema": a.get("attention_pressure", 0.0),
                    "overload": a.get("overload", False),
                }
                if a.get("overload"):
                    diagnostics["thermal_resource_state"]["resource_mode"] = "minimal"
            except Exception:
                pass
        try:
            diagnostics["context_runtime"] = manager.runtime_stats()
            if diagnostics["context_runtime"].get("last_context_usage_ratio", 0.0) >= 0.9:
                diagnostics["thermal_resource_state"]["resource_mode"] = "conservative"
        except Exception:
            pass
        if _orchestrator_mod:
            try:
                ms = _orchestrator_mod.get_model_orchestrator().status()
                diagnostics["model_latency_ema"] = {
                    mid: h.get("latency_ema_ms") for mid, h in (ms.get("model_health") or {}).items()
                }
            except Exception:
                pass
        if _governance_mod:
            try:
                gs = _governance_mod.get_cloud_governance().status()
                diagnostics["governance_violations"] = gs.get("violation_counts", {})
                diagnostics["governance"] = {
                    "strict_mode": gs.get("strict_mode"),
                    "validation_count": gs.get("validation_count"),
                    "block_count": gs.get("block_count"),
                    "block_rate": gs.get("block_rate"),
                }
            except Exception:
                pass
        if _reflection_mod:
            try:
                rs = _reflection_mod.get_reflection_engine().status()
                diagnostics["reflection_statistics"] = {
                    "turn_count": rs.get("turn_count"),
                    "reflect_count": rs.get("reflect_count"),
                    "quality_ema": rs.get("quality_ema"),
                    "latency_ema_ms": rs.get("latency_ema_ms"),
                    "veto_rate": rs.get("veto_rate"),
                }
            except Exception:
                pass
        if _temporal_mod:
            try:
                ts = _temporal_mod.get_temporal_sync().status()
                diagnostics["coherence_drift"] = {
                    "coherence_ema": ts.get("coherence_ema"),
                    "coherence_lag": ts.get("coherence_lag"),
                    "sync_status": ts.get("sync_status"),
                    "epoch_id": ts.get("epoch_id"),
                }
            except Exception:
                pass
        if _federation_mod:
            try:
                diagnostics["federation"] = _federation_mod.get_federation_manager().status()
            except Exception:
                pass
        try:
            diagnostics["topology"] = runtime_topology()
        except Exception:
            pass
        return diagnostics

    @app.post("/v1/bridge/inference")
    async def bridge_inference(request: Request) -> dict[str, Any]:
        manager: ModelManager = app.state.model_manager
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        message_type = str(payload.get("message_type", "")).strip()
        source = str(payload.get("source", "unknown")).strip()
        target = str(payload.get("target", "unknown")).strip()
        schema_version = str(payload.get("schema_version", "1.0")).strip() or "1.0"
        correlation_id = payload.get("correlation_id")
        message_payload = payload.get("payload", {})
        if not isinstance(message_payload, dict):
            raise HTTPException(status_code=400, detail="payload must be an object")
        prompt = str(message_payload.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="payload.prompt is required")
        model_id = str(message_payload.get("model_id") or manager.get_active_model_id() or "").strip()
        resolved_model = model_id
        response_text = f"Bridge response: {prompt}"
        finish_reason = "fallback"
        usage: dict[str, int] | None = None
        if model_id:
            try:
                resolved_model = manager.resolve_model_id(request_model=model_id, path_model=None)
                result = manager.chat(
                    model_id=resolved_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=_DEFAULT_TEMPERATURE,
                    max_tokens=_DEFAULT_MAX_TOKENS,
                )
                response_text = f"Bridge response: {result.text}"
                finish_reason = result.finish_reason
                usage = result.usage
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
                response_text = f"Bridge response: {prompt}"
                finish_reason = "fallback"
                usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": 0, "total_tokens": len(prompt.split())}
        else:
            response_text = f"Bridge response: {prompt}"
            usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": 0, "total_tokens": len(prompt.split())}
        return {
            "message_type": "ai.inference.completed",
            "source": "niblit-cloud-server",
            "target": target or source or "niblit",
            "schema_version": schema_version,
            "correlation_id": correlation_id,
            "payload": {
                "model_id": resolved_model or model_id,
                "response_text": response_text,
                "finish_reason": finish_reason,
                "usage": usage,
                "request_source": source,
                "request_message_type": message_type,
            },
        }

    @app.get("/metrics/cognitive")
    def metrics_cognitive() -> dict[str, Any]:
        result: dict[str, Any] = {}
        if _reflection_mod:
            try:
                result = _reflection_mod.get_reflection_engine().status()
            except Exception:
                pass
        return result

    @app.get("/metrics/coherence")
    def metrics_coherence() -> dict[str, Any]:
        if _temporal_mod:
            try:
                return _temporal_mod.get_temporal_sync().status()
            except Exception:
                pass
        return {}

    @app.get("/metrics/governance")
    def metrics_governance() -> dict[str, Any]:
        if _governance_mod:
            try:
                return _governance_mod.get_cloud_governance().status()
            except Exception:
                pass
        return {}

    @app.get("/metrics/models")
    def metrics_models() -> dict[str, Any]:
        if _orchestrator_mod:
            try:
                return _orchestrator_mod.get_model_orchestrator().status()
            except Exception:
                pass
        return {}

    @app.get("/cluster/status")
    def cluster_status() -> dict[str, Any]:
        fed_status: dict[str, Any] = {}
        if _federation_mod:
            try:
                fed_status = _federation_mod.get_federation_manager().status()
            except Exception:
                fed_status = {}
        if _identity_mod:
            try:
                result = _identity_mod.get_node_identity().cluster_status()
                if fed_status:
                    result["federation"] = fed_status
                return result
            except Exception:
                pass
        return {"status": "single_node", "federation_ready": False, "federation": fed_status}

    @app.get("/cluster/identity")
    def cluster_identity() -> dict[str, Any]:
        if _identity_mod:
            try:
                return _identity_mod.get_node_identity().snapshot().to_dict()
            except Exception:
                pass
        return {}

    @app.get("/cluster/capabilities")
    def cluster_capabilities() -> dict[str, Any]:
        if _identity_mod:
            try:
                return _identity_mod.get_node_identity().snapshot().capabilities.to_dict()
            except Exception:
                pass
        return {}

    @app.get("/federation/status")
    def federation_status() -> dict[str, Any]:
        if _federation_mod:
            try:
                return _federation_mod.get_federation_manager().status()
            except Exception:
                pass
        return {"enabled": False, "status": "standalone"}

    @app.get("/federation/peers")
    def federation_peers() -> dict[str, Any]:
        if _federation_mod:
            try:
                fm = _federation_mod.get_federation_manager()
                return {"peers": fm.list_peers(), "status": fm.status()}
            except Exception:
                pass
        return {"peers": []}

    @app.post("/federation/register")
    def federation_register(payload: dict[str, Any]) -> dict[str, Any]:
        if _federation_mod:
            try:
                reg = _federation_mod.NodeRegistration(
                    node_id=str(payload.get("node_id", "unknown")),
                    region=str(payload.get("region", "unknown")),
                    role=str(payload.get("role", "inference")),
                    base_url=str(payload.get("base_url", "")),
                    capabilities=dict(payload.get("capabilities") or {}),
                    epoch_id=int(payload.get("epoch_id", 0)),
                    coherence=float(payload.get("coherence", 1.0)),
                )
                return _federation_mod.get_federation_manager().register_peer(reg)
            except Exception:
                logger.exception("federation_register failed")
                return {"accepted": False, "error": "federation_register_failed"}
        return {"accepted": False, "note": "federation module unavailable"}

    @app.post("/federation/discover")
    def federation_discover() -> dict[str, Any]:
        if _federation_mod:
            try:
                return _federation_mod.get_federation_manager().discover_peers()
            except Exception:
                logger.exception("federation_discover failed")
                return {"discovered": 0, "error": "federation_discover_failed"}
        return {"discovered": 0}

    @app.post("/federation/heartbeat")
    def federation_heartbeat() -> dict[str, Any]:
        if _federation_mod:
            try:
                return _federation_mod.get_federation_manager().emit_heartbeat()
            except Exception:
                logger.exception("federation_heartbeat failed")
                return {"emitted_to": 0, "error": "federation_heartbeat_failed"}
        return {"emitted_to": 0}

    @app.post("/federation/governance/sync")
    def federation_governance_sync(payload: dict[str, Any]) -> dict[str, Any]:
        if _federation_mod:
            try:
                return _federation_mod.get_federation_manager().sync_governance(payload)
            except Exception:
                logger.exception("federation_governance_sync failed")
                return {"synced_to": 0, "error": "federation_governance_sync_failed"}
        return {"synced_to": 0}

    @app.post("/federation/epoch/sync")
    def federation_epoch_sync(payload: dict[str, Any]) -> dict[str, Any]:
        if _federation_mod:
            try:
                return _federation_mod.get_federation_manager().sync_epoch(
                    int(payload.get("epoch_id", int(time.time())))
                )
            except Exception:
                logger.exception("federation_epoch_sync failed")
                return {"synced_to": 0, "error": "federation_epoch_sync_failed"}
        return {"synced_to": 0}

    # ── Trading API router ──────────────────────────────────────────────────────
    try:
        from app.trading.router import router as trading_router
        app.include_router(trading_router)
        logger.info("Trading API router registered")
    except Exception:
        # Still bootable without trading, but the failure must be diagnosable:
        # a bare warning here once hid a whole missing API surface.
        logger.exception("Trading API router not available")

    try:
        from app.trading.sim_api import router as simulation_router
        app.include_router(simulation_router)
        logger.info("Local execution simulation router registered")
    except Exception:
        logger.exception("Local execution simulation router not available")

    # Model artifact identity, model manifests and the embeddings surface.
    try:
        from app.inference.router import router as inference_router
        app.include_router(inference_router)
        logger.info("Inference identity/embeddings router registered")
    except Exception:
        logger.exception("Inference identity/embeddings router not available")

    compat_prefixes = [
        p.strip(" /")
        for p in os.getenv("COMPAT_PREFIXES", "hf,local,kimi,claude").split(",")
        if p.strip()
    ]
    for prefix in compat_prefixes:
        app.add_api_route(f"/{prefix}/v1/chat/completions", chat_completions, methods=["POST"])
        app.add_api_route(f"/{prefix}/chat/completions", chat_completions, methods=["POST"])
        app.add_api_route(f"/{prefix}/completion", legacy_completion, methods=["POST"])
        app.add_api_route(f"/{prefix}/models/{{path_model}}", inference_api, methods=["POST"])
        app.add_api_route(f"/{prefix}/v1/models", list_models, methods=["GET"])
        app.add_api_route(f"/{prefix}/health", health, methods=["GET"])

    return app


def _try_import_model_registry() -> Any:
    try:
        import importlib
        return importlib.import_module("app.model_registry")
    except Exception:
        return None


app = create_app()


def _print_diagnostics(config: Any, manager: Any, registry_count: int, provider_count: int) -> None:
    print("\nConfiguration Verification", flush=True)
    print("-------------------------", flush=True)
    print(f"  CloudConfig:", flush=True)
    print(f"    models = {len(config.model_map)}", flush=True)
    print(f"    default = {config.default_model}", flush=True)
    print(f"  ModelManager:", flush=True)
    print(f"    models = {len(manager.list_models())}", flush=True)
    print(f"    default = {manager.get_active_model_id()}", flush=True)
    print(f"  ModelRegistry:", flush=True)
    print(f"    models = {registry_count}", flush=True)
    print(f"  ProviderRegistry:", flush=True)
    print(f"    providers = {provider_count}", flush=True)
    models = config.model_map
    if models and config.default_model:
        for alias in sorted(_LOCAL_MODEL_ALIASES):
            print(f"  Alias: {alias} -> {config.default_model}", flush=True)
    else:
        print("  Aliases: (no default model configured)", flush=True)
    print(f"  API: {config.client_base_url_resolved}  (OpenAI base: {config.openai_base_url})", flush=True)
    print(f"  Bind: {config.host}:{config.port}", flush=True)
    print(flush=True)


def _run_cli() -> None:
    import uvicorn
    from app.runtime import CloudRuntime
    from app.config import get_config

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    cfg = get_config()
    app.state.cloud_config = cfg

    runtime = CloudRuntime(config=cfg)
    ready = runtime.run()
    api_status = "API READY" if ready else "API DEGRADED"
    print(f"\nCloud {api_status}\n", flush=True)
    for stage in runtime.stages:
        print(
            f"  [{stage.stage.value}] {stage.status} ({stage.duration_ms:.1f} ms): {stage.message}",
            flush=True,
        )

    app.state.cloud_runtime = runtime
    manager = runtime.get_service("model_manager")
    if manager is not None:
        app.state.model_manager = manager
    else:
        from app.main import ModelManager as _MM
        manager = _MM(cfg.model_map, cfg.default_model, config=cfg)
        app.state.model_manager = manager

    # Adopt the authoritative local GGUF registry: per-model contexts,
    # residency, truthful roles. Fallback to the configured model_map when no
    # local specs are discovered (e.g. a pre-wired remote-only config).
    try:
        from app.local_models import discover_local_models
        local_specs = discover_local_models()
        if local_specs and hasattr(manager, "configure_local_specs"):
            manager.configure_local_specs(local_specs)
    except Exception as exc:
        logger.warning("Local GGUF spec adoption failed: %s", exc)

    # Truthful inference readiness — never imply a usable model exists when
    # only the HTTP layer booted.
    try:
        _models = manager.list_models()
        _default_id = (manager.get_default_model_info() or {}).get("model_id")
        if _models and _default_id:
            print(f"Inference READY — default model: {_default_id}\n", flush=True)
        else:
            print("Inference DEGRADED — default model unavailable\n", flush=True)
    except Exception:
        pass

    registry = runtime.get_service("model_registry")
    if registry is not None:
        app.state.model_registry = registry

    p_reg = runtime.get_service("provider_registry")
    if p_reg is not None:
        app.state.provider_registry = p_reg

    print("\nObject Identity", flush=True)
    print("---------------", flush=True)
    print(f"  CloudConfig ......... {id(cfg)}", flush=True)
    print(f"  CloudRuntime ........ {id(runtime)}", flush=True)
    print(f"  ModelManager ........ {id(manager)}", flush=True)
    if registry:
        print(f"  ModelRegistry ....... {id(registry)}", flush=True)
    if p_reg:
        print(f"  ProviderRegistry .... {id(p_reg)}", flush=True)

    cfg_models = cfg.model_map
    mm_models = manager.list_models() if manager else []
    errs = []

    # CloudConfig describes configured models. ModelManager is the
    # executable runtime inventory and may contain additional models.
    cfg_model_ids = set(cfg_models.keys())
    mm_model_ids = {
        str(model.get("id"))
        for model in mm_models
        if isinstance(model, dict) and model.get("id")
    }

    missing_configured_models = sorted(
        cfg_model_ids - mm_model_ids
    )

    if missing_configured_models:
        errs.append(
            "ModelManager is missing configured model(s): "
            + ", ".join(missing_configured_models)
        )

    active_model_id = manager.get_active_model_id()
    # Local discovery can select a default when no model was configured.
    # Only enforce equality when the config actually specifies a default.
    if cfg.default_model is not None and active_model_id != cfg.default_model:
        errs.append(
            f"ModelManager default '{active_model_id}' "
            f"!= CloudConfig default '{cfg.default_model}'"
        )

    if errs:
        raise RuntimeError(
            "Configuration mismatch: " + "; ".join(errs)
        )

    registry_models = runtime.get_service("registered_models") or []
    provider_count = len(p_reg.list_providers()) if p_reg else 0
    _print_diagnostics(cfg, manager, len(registry_models), provider_count)

    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def extended_lifespan(application):
        async with original_lifespan(application):
            yield
        runtime.shutdown()

    app.router.lifespan_context = extended_lifespan

    host = cfg.host
    port = cfg.port
    logger.info("Launching uvicorn on %s:%d", host, port)
    owned_server=uvicorn.Server(uvicorn.Config(app,host=host,port=port,log_config=None))
    if os.environ.get('NIBLIT_SERVICE_CONTROL_KEY_FILE'):
        @app.post('/internal/desktop/shutdown')
        async def desktop_owned_shutdown(request: Request):
            import secrets
            from pathlib import Path
            key=Path(os.environ['NIBLIT_SERVICE_CONTROL_KEY_FILE']).read_text().strip()
            if (request.client is None or request.client.host!='127.0.0.1' or len(key)<32
                    or not secrets.compare_digest(request.headers.get('x-niblit-service-key',''),key)):
                raise HTTPException(status_code=403,detail='Owned desktop lifecycle credential required')
            owned_server.should_exit=True
            return {'shutdown_requested':True,'owner_pid':os.getpid()}
    owned_server.run()


def main() -> None:
    if sys.gettrace() is not None:
        return
    _run_cli()


if __name__ == "__main__":
    main()
