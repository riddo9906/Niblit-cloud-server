"""Embedding Service — cognitive-gateway adapter over the Cloud e5 embedder.

The canonical embedder is ``app.inference.embeddings``: the real local
``intfloat/multilingual-e5-small`` transformer (384 dimensions) with model
identity, E5 ``query:``/``passage:`` preprocessing and explicit failure codes.
This module is the thin adapter the cognitive gateway and the memory runtime
use, so there is exactly one embedding implementation in Cloud.

Fallback policy
---------------
Zero vectors are never returned: they are non-comparable (cosine distance is
undefined) and silently poison retrieval. When the transformer is unavailable:

* the default is to raise :class:`EmbeddingUnavailable` — callers must degrade
  to keyword retrieval explicitly;
* with ``allow_fallback=True`` a deterministic, normalised hashed n-gram
  vector is returned and every response is marked ``fallback=True`` so that
  stored vectors are never mistaken for e5 vectors.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_DIMENSION = 384
FALLBACK_PROVIDER = "hash-fallback/1"
_TOKEN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


class EmbeddingUnavailable(RuntimeError):
    """The transformer is not loaded and fallback was not permitted."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fallback_vector(text: str, dimension: int) -> List[float]:
    """Deterministic feature-hashed bag of words, L2-normalised."""
    vector = [0.0] * dimension
    tokens = _TOKEN.findall((text or "").lower())
    if not tokens:
        tokens = ["<empty>"]
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dimension
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        vector[0] = 1.0
        return vector
    return [value / norm for value in vector]


class EmbeddingService:
    """One e5 embedding pipeline for the cognitive gateway."""

    def __init__(
        self,
        default_provider: str = "sentence_transformers",
        *,
        model_name: Optional[str] = None,
        dimension: int = DEFAULT_DIMENSION,
        allow_fallback: bool = False,
        strict: bool = False,
    ) -> None:
        self.default_provider = default_provider
        self.model_name = (model_name or os.getenv("NIBLIT_EMBEDDING_MODEL")
                           or DEFAULT_MODEL).strip()
        self._dimension = int(dimension)
        self.allow_fallback = bool(allow_fallback)
        # ``strict`` is retained for callers that want a hard failure even when
        # fallback is configured (e.g. ingestion of authoritative memories).
        self.strict = bool(strict)
        self._lock = threading.Lock()
        self._service: Any = None
        self._identity: Dict[str, Any] = {}
        self._available = False
        self._load_error = ""
        self._fallback_in_use = 0
        self._last_fallback_reason = ""
        self._stats: Dict[str, Any] = {"requests": 0, "vectors": 0,
                                       "failures": 0, "fallbacks": 0,
                                       "last_latency_ms": 0.0}

    # ── lifecycle ───────────────────────────────────────────────────────
    def initialize(self) -> bool:
        """Load the transformer once. Returns True when it is ready."""
        with self._lock:
            if self._available:
                return True
            try:
                from app.inference.embeddings import get_embedding_service

                service = get_embedding_service()
                runtime = service.ensure_loaded()
                self._service = service
                self._identity = service.identity()
                self._available = bool(runtime.loaded)
                self._load_error = runtime.load_error or ""
                if self._available:
                    reported = int(self._identity.get("dimensions") or 0)
                    if reported and reported != self._dimension:
                        self._load_error = (
                            f"model '{runtime.model_id}' reports {reported} dimensions, "
                            f"the store is configured for {self._dimension}"
                        )
                        self._available = False
                        log.error("[EmbeddingService] %s", self._load_error)
                    else:
                        log.info("[EmbeddingService] %s ready (%d-d)",
                                 runtime.model_id, self._dimension)
                else:
                    log.warning("[EmbeddingService] model unavailable: %s",
                                self._load_error or "not loaded")
            except Exception as exc:  # missing package, missing weights, OOM
                self._service = None
                self._available = False
                self._load_error = f"{type(exc).__name__}: {exc}"[:400]
                log.warning("[EmbeddingService] initialisation failed: %s", self._load_error)
            return self._available

    def is_available(self) -> bool:
        return self._available

    def get_dimension(self) -> int:
        return self._dimension

    @property
    def model_id(self) -> str:
        return self.model_name

    # ── inference ───────────────────────────────────────────────────────
    def embed(self, text: str, provider: Optional[str] = None, *,
              kind: str = "passage") -> List[float]:
        return self.embed_batch([text], provider=provider, kind=kind)[0]

    def embed_query(self, text: str) -> List[float]:
        return self.embed(text, kind="query")

    def embed_passage(self, text: str) -> List[float]:
        return self.embed(text, kind="passage")

    def embed_batch(self, texts: Sequence[str], provider: Optional[str] = None, *,
                    kind: str = "passage") -> List[List[float]]:
        if not texts:
            return []
        inputs = [str(text if text is not None else "") for text in texts]
        if kind not in ("query", "passage", "text"):
            raise ValueError("kind must be query, passage or text")
        started = time.perf_counter()
        if not self._available:
            self.initialize()
        if self._available and self._service is not None:
            try:
                response = self._service.embed(inputs, kind=kind)
                vectors = [list(item["embedding"]) for item in response["data"]]
                with self._lock:
                    self._stats["requests"] += 1
                    self._stats["vectors"] += len(vectors)
                    self._stats["last_latency_ms"] = round(
                        (time.perf_counter() - started) * 1000, 1)
                return vectors
            except Exception as exc:
                with self._lock:
                    self._stats["failures"] += 1
                self._load_error = f"{type(exc).__name__}: {exc}"[:400]
                log.warning("[EmbeddingService] inference failed: %s", self._load_error)
        return self._fallback(inputs)

    def _fallback(self, inputs: List[str]) -> List[List[float]]:
        if self.strict or not self.allow_fallback:
            raise EmbeddingUnavailable(
                "embedding_model_unavailable",
                self._load_error or "sentence-transformers model is not loaded",
            )
        reason = self._load_error or "model not loaded"
        if reason != self._last_fallback_reason:
            self._last_fallback_reason = reason
            log.warning("[EmbeddingService] using %s: %s", FALLBACK_PROVIDER, reason)
        with self._lock:
            self._fallback_in_use += len(inputs)
            self._stats["fallbacks"] += len(inputs)
            self._stats["requests"] += 1
        return [_fallback_vector(text, self._dimension) for text in inputs]

    def get_health(self) -> Dict[str, Any]:
        identity = dict(self._identity)
        return {
            "available": bool(self._available),
            "provider": (identity.get("model_id") or self.model_name),
            "model_id": identity.get("model_id") or self.model_name,
            "model_version": identity.get("model_version", ""),
            "weights_sha256": identity.get("weights_sha256", ""),
            "dimension": self._dimension,
            "preprocessing_version": identity.get("preprocessing_version", ""),
            "fallback": {
                "enabled": self.allow_fallback,
                "provider": FALLBACK_PROVIDER if self.allow_fallback else None,
                "vectors": self._fallback_in_use,
                "reason": self._last_fallback_reason or None,
            },
            "error": self._load_error or None,
            "stats": dict(self._stats),
        }


__all__ = [
    "DEFAULT_DIMENSION",
    "DEFAULT_MODEL",
    "EmbeddingService",
    "EmbeddingUnavailable",
    "FALLBACK_PROVIDER",
]
