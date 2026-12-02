"""Cloud embedding capability (R21).

The pillar contract is deliberate: Cloud owns model lifecycle and inference, Core
owns orchestration, and a vector is only usable if the caller can prove *which
weights* produced it. This module therefore reports a full identity alongside
every vector:

* model id and the resolved Hub revision (a moving tag is not an identity),
* a SHA-256 over the transformer's parameter tensors in sorted key order,
* embedding dimensions read from the loaded model, not hard-coded,
* normalisation, dtype, distance metric and tokenisation identity,
* the input preprocessing version (E5 needs `query:`/`passage:` prefixes; a
  vector produced without them is not comparable with one produced with them).

The embedder is the real local transformer `intfloat/multilingual-e5-small`
(384 dimensions, 512 tokens) loaded with `local_files_only=True`; no network
access is attempted and no Python binding replaces a managed llama.cpp process
for chat, which remains Cloud's existing responsibility.

Nothing here writes authoritative state. Cloud proposes vectors and text;
Core decides what is admitted.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

CONTRACT = "niblit.embedding/1"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
PREPROCESSING_VERSION = "niblit.e5-prefix/1"
INPUT_KINDS = ("query", "passage", "text")
MAX_INPUTS = 64
MAX_INPUT_CHARS = 8_000

_PREFIX = {"query": "query: ", "passage": "passage: ", "text": ""}


class EmbeddingUnavailable(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass
class EmbeddingRuntime:
    model_id: str
    model_version: str = ""
    weights_sha256: str = ""
    dimensions: int = 0
    max_input_tokens: int = 0
    tokenizer: str = ""
    runtime: str = ""
    loaded: bool = False
    load_error: str = ""
    limitations: list[str] = field(default_factory=list)
    loaded_at: float = 0.0


class EmbeddingService:
    """Lazily loads one embedding model and holds it resident."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = (model_id or os.getenv("NIBLIT_EMBEDDING_MODEL") or DEFAULT_MODEL).strip()
        self._model: Any | None = None
        self._runtime = EmbeddingRuntime(model_id=self.model_id)
        self._lock = threading.Lock()
        self._stats: dict[str, Any] = {"requests": 0, "vectors": 0, "failures": 0,
                                       "last_latency_ms": 0.0}

    # ── lifecycle ────────────────────────────────────────────────────────
    def ensure_loaded(self) -> EmbeddingRuntime:
        if self._runtime.loaded:
            return self._runtime
        with self._lock:
            if self._runtime.loaded:
                return self._runtime
            try:
                from sentence_transformers import SentenceTransformer

                started = time.time()
                model = SentenceTransformer(self.model_id, local_files_only=True, device="cpu")
                dimensions = int(model.get_sentence_embedding_dimension() or 0)
                if dimensions <= 0:
                    raise RuntimeError("model reports no embedding dimension")
                import torch

                self._runtime = EmbeddingRuntime(
                    model_id=self.model_id,
                    model_version=_revision(self.model_id),
                    weights_sha256=_weights_digest(model),
                    dimensions=dimensions,
                    max_input_tokens=int(getattr(model, "max_seq_length", 0) or 0),
                    tokenizer=type(model.tokenizer).__name__,
                    runtime=f"sentence-transformers/{_version('sentence_transformers')} "
                            f"torch/{torch.__version__} cpu",
                    loaded=True,
                    limitations=[
                        "vectors are comparable only with vectors from this exact model identity",
                        "inputs are truncated at the model's maximum sequence length",
                    ],
                    loaded_at=started,
                )
                self._model = model
            except Exception as exc:  # missing weights, broken runtime, OOM
                self._runtime = EmbeddingRuntime(
                    model_id=self.model_id, loaded=False,
                    load_error=f"{type(exc).__name__}: {exc}"[:400])
        return self._runtime

    def identity(self) -> dict[str, Any]:
        runtime = self.ensure_loaded()
        return {
            "contract": CONTRACT,
            "model_id": runtime.model_id,
            "model_version": runtime.model_version,
            "weights_sha256": runtime.weights_sha256,
            "dimensions": runtime.dimensions,
            "normalized": True,
            "dtype": "float32",
            "max_input_tokens": runtime.max_input_tokens,
            "max_input_chars": MAX_INPUT_CHARS,
            "preprocessing_version": PREPROCESSING_VERSION,
            "tokenizer": runtime.tokenizer,
            "distance_metric": "cosine",
            "runtime": runtime.runtime,
            "algorithm": "transformer-sentence-embedding",
            "ready": runtime.loaded,
            "state": "loaded" if runtime.loaded else "unavailable",
            "error": runtime.load_error or None,
            "limitations": runtime.limitations,
            "stats": dict(self._stats),
        }

    # ── inference ────────────────────────────────────────────────────────
    def embed(self, inputs: Sequence[str], *, kind: str = "passage") -> dict[str, Any]:
        if kind not in INPUT_KINDS:
            raise ValueError(f"input_kind must be one of {INPUT_KINDS}")
        if not inputs:
            raise ValueError("input must contain at least one string")
        if len(inputs) > MAX_INPUTS:
            raise ValueError(f"at most {MAX_INPUTS} inputs per request")
        for text in inputs:
            if not isinstance(text, str):
                raise ValueError("every input must be a string")
            if len(text) > MAX_INPUT_CHARS:
                raise ValueError(f"input exceeds {MAX_INPUT_CHARS} characters")
        runtime = self.ensure_loaded()
        if not runtime.loaded or self._model is None:
            self._stats["failures"] += 1
            raise EmbeddingUnavailable("embedding_model_unavailable", runtime.load_error or "not loaded")
        prepared = [_PREFIX[kind] + text.replace("\x00", " ") for text in inputs]
        started = time.time()
        try:
            vectors = self._model.encode(prepared, normalize_embeddings=True,
                                         convert_to_numpy=True, batch_size=16,
                                         show_progress_bar=False)
        except Exception as exc:
            self._stats["failures"] += 1
            raise EmbeddingUnavailable("embedding_inference_failed",
                                       f"{type(exc).__name__}: {exc}"[:300]) from exc
        latency = round((time.time() - started) * 1000, 1)
        self._stats["requests"] += 1
        self._stats["vectors"] += len(vectors)
        self._stats["last_latency_ms"] = latency
        data = [{"object": "embedding", "index": index,
                 "embedding": [float(value) for value in vector]}
                for index, vector in enumerate(vectors)]
        return {
            "contract": CONTRACT,
            "model_id": runtime.model_id,
            "model_version": runtime.model_version,
            "weights_sha256": runtime.weights_sha256,
            "dimensions": runtime.dimensions,
            "normalized": True,
            "dtype": "float32",
            "preprocessing_version": PREPROCESSING_VERSION,
            "distance_metric": "cosine",
            "input_kind": kind,
            "data": data,
            "usage": {"inputs": len(inputs), "vectors": len(data),
                      "dimensions": runtime.dimensions},
            "latency_ms": latency,
        }


def _version(module: str) -> str:
    try:
        import importlib.metadata

        return importlib.metadata.version(module)
    except Exception:
        return "unknown"


def _revision(model_id: str) -> str:
    """Resolved Hub revision for the cached model, or `local` when unknown."""
    try:
        from huggingface_hub import constants

        cache = os.path.join(constants.HF_HUB_CACHE, "models--" + model_id.replace("/", "--"))
        ref = os.path.join(cache, "refs", "main")
        if os.path.isfile(ref):
            with open(ref, encoding="utf-8") as handle:
                return handle.read().strip()
    except Exception:
        pass
    return "local"


def _weights_digest(model: Any) -> str:
    """SHA-256 over every parameter tensor in sorted name order."""
    import torch

    transformer = model[0].auto_model
    digest = hashlib.sha256()
    with torch.no_grad():
        state = transformer.state_dict()
        for key in sorted(state):
            tensor = state[key].detach().to("cpu").contiguous()
            if tensor.dtype not in (torch.float32, torch.float64, torch.int64, torch.int32,
                                    torch.uint8, torch.int8, torch.bool):
                tensor = tensor.to(torch.float32)
            digest.update(key.encode("utf-8"))
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        _service = EmbeddingService()
    return _service


__all__ = ["CONTRACT", "EmbeddingService", "EmbeddingUnavailable", "get_embedding_service"]
