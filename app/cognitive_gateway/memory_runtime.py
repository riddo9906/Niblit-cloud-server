"""Unified Cloud memory runtime: one retrieval contract over pgvector or memory.

Core owns authoritative memory (including the desktop ``niblit_memory.json``
snapshot). Cloud never becomes a second memory authority: vectors stored here
are a *derivative index* whose metadata records which Core memory produced
them, a content checksum and the embedding identity that must match to compare
them.

Selection policy
----------------
1. PostgreSQL/pgvector when a DSN is configured **and** ``initialize()`` plus a
   health probe succeed;
2. otherwise the existing in-process :class:`VectorStore`, so chat and the
   decision orchestrator keep working while embeddings are available;
3. if the embedder itself is unavailable, ``remember`` is refused with
   ``embedding_unavailable`` rather than writing zero vectors, and ``recall``
   returns an explicit empty result with the same reason.

The runtime is a lifecycle citizen: ``CloudRuntime`` calls ``close()`` on
shutdown, which closes the PostgreSQL pool.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

from app.inference.native_memory_bridge import (
    ACTION_DUPLICATE_CONTENT_CONFLICT,
    ACTION_SUPERSEDE,
    CONTRACT as BRIDGE_CONTRACT,
    DERIVATIVE_KEY_CONTRACT,
    BridgeRefusal,
    classify_derivative_key,
    validate_proposal,
)

from .embeddings import EmbeddingService, EmbeddingUnavailable
from .pgvector_store import PGVectorStore, PGVectorUnavailable
from .vector_store import VectorStore

log = logging.getLogger(__name__)

CONTRACT = "niblit.cloud-memory/1"
MAX_TEXT_CHARS = 8_000
MAX_BATCH = 64
# Bounded in-process knowledge of which Core document each derivative came from.
# Eviction only forgets the dedupe verdict; it never changes what is stored.
MAX_DERIVATIVE_KEYS = 4_096
REASON_DERIVATIVE_KEY_CONFLICT = "derivative_key_conflict"


def _bool_env(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


class MemoryRuntime:
    """One retrieval facade used by chat, decisions and market cognition."""

    def __init__(
        self,
        embeddings: Optional[EmbeddingService] = None,
        *,
        postgres: Optional[PGVectorStore] = None,
        in_memory: Optional[VectorStore] = None,
        dimension: int = 384,
    ) -> None:
        self.embeddings = embeddings or EmbeddingService(allow_fallback=False)
        self._postgres = postgres
        self._memory = in_memory or VectorStore(dimension=dimension, max_entries=50_000)
        self.dimension = int(dimension)
        self._lock = threading.Lock()
        self._derivative_lock = threading.Lock()
        self._derivative_sources: Dict[str, tuple[str, str]] = {}
        self._backend = "uninitialised"
        self._backend_error = ""
        self._initialized = False
        self._stats: Dict[str, Any] = {"written": 0, "derivatives": 0, "recalled": 0,
                                       "misses": 0, "fallback_embeddings": 0,
                                       "superseded": 0, "conflicts": 0}

    # ── construction ────────────────────────────────────────────────────
    @classmethod
    def from_environment(
        cls,
        embeddings: Optional[EmbeddingService] = None,
        *,
        config: Any = None,
    ) -> "MemoryRuntime":
        """Build from the approved CloudConfig DSN or environment configuration."""
        dimension = int(os.getenv("NIBLIT_EMBEDDING_DIM", "384") or 384)
        embedder = embeddings or EmbeddingService(
            dimension=dimension,
            allow_fallback=_bool_env("NIBLIT_EMBEDDING_FALLBACK", False),
        )
        postgres = None
        dsn = (
            getattr(config, "pg_dsn", None)
            or os.getenv("NIBLIT_PGVECTOR_DSN")
            or os.getenv("DATABASE_URL")
            or ""
        ).strip()
        if dsn and not _bool_env("NIBLIT_VECTOR_STORE_DISABLED", False):
            postgres = PGVectorStore(
                dimension=dimension,
                dsn=dsn,
                table_name=(os.getenv("NIBLIT_PGVECTOR_TABLE") or "niblit_vectors").strip(),
                pool_min=int(os.getenv("NIBLIT_PGVECTOR_POOL_MIN", "1") or 1),
                pool_max=int(os.getenv("NIBLIT_PGVECTOR_POOL_MAX", "8") or 8),
                connect_timeout=float(os.getenv("NIBLIT_PGVECTOR_CONNECT_TIMEOUT", "10") or 10),
                statement_timeout_ms=int(os.getenv("NIBLIT_PGVECTOR_STATEMENT_TIMEOUT_MS",
                                                   "15000") or 15000),
                index_kind=(os.getenv("NIBLIT_PGVECTOR_INDEX") or "hnsw").strip(),
            )
        return cls(embedder, postgres=postgres, dimension=dimension)

    # ── lifecycle ───────────────────────────────────────────────────────
    def initialize(self) -> Dict[str, Any]:
        if self._initialized:
            return self.health()
        with self._lock:
            if self._initialized:
                return self.health()
            embedding_ready = self.embeddings.initialize()
            if self._postgres is not None:
                try:
                    self._postgres.initialize()
                    health = self._postgres.get_health(use_cache=False)
                    if health.get("status") == "healthy":
                        self._backend = "pgvector"
                        self._backend_error = ""
                    else:
                        self._backend = "in_memory"
                        self._backend_error = str(health.get("error") or "pgvector_unhealthy")[:300]
                except Exception as exc:
                    self._backend = "in_memory"
                    self._backend_error = str(getattr(exc, "code", "") or "pgvector_initialization_failed")[:100]
                    log.warning("[MemoryRuntime] pgvector unavailable; safe fallback active (%s)",
                                self._backend_error)
            else:
                self._backend = "in_memory"
                self._backend_error = (
                    "embedding_unavailable" if not embedding_ready
                    else "pgvector_not_configured"
                )
            self._initialized = True
            log.info("[MemoryRuntime] backend=%s embeddings=%s fallback=%s",
                     self._backend, embedding_ready, self.embeddings.allow_fallback)
        return self.health()

    def close(self) -> None:
        if self._postgres is not None:
            self._postgres.close()
        with self._lock:
            self._initialized = False

    # ── writes ──────────────────────────────────────────────────────────
    def remember(self, text: str, metadata: Optional[Mapping[str, Any]] = None, *,
                 memory_id: Optional[str] = None, kind: str = "passage") -> Dict[str, Any]:
        """Index one Core-owned memory. Returns a receipt, never a silent success."""
        content = str(text or "")
        if not content.strip():
            return {"stored": False, "reason": "empty_text", "backend": self._backend}
        if len(content) > MAX_TEXT_CHARS:
            content = content[:MAX_TEXT_CHARS]
        self.initialize()
        doc_id = str(memory_id or "").strip()
        if not doc_id:
            doc_id = "mem-" + _checksum(content)[:24]
        record = dict(metadata or {})
        record.update({
            "memory_id": doc_id,
            "authority": "niblit-core",
            "derived": True,
            "text_sha256": _checksum(content),
            "text": content[:2_000],
            "kind": kind,
            "indexed_at": time.time(),
        })
        fallbacks_before = int(self.embeddings.get_health()["stats"].get("fallbacks", 0))
        try:
            vector = self.embeddings.embed(content, kind=kind)
        except EmbeddingUnavailable as exc:
            return {"stored": False, "reason": exc.code, "detail": exc.detail,
                    "backend": self._backend}
        embedding_health = self.embeddings.get_health()
        # True only when *this* embedding used the deterministic fallback; an
        # earlier fallback must not taint later e5 vectors.
        fallback = (int(embedding_health["stats"].get("fallbacks", 0))
                    > fallbacks_before)
        record["embedding_provider"] = embedding_health["provider"]
        record["embedding_fallback"] = fallback
        if fallback:
            with self._lock:
                self._stats["fallback_embeddings"] += 1
        if self._backend == "pgvector" and self._postgres is not None:
            try:
                row_id = self._postgres.upsert(vector, record, doc_id=doc_id)
                if row_id is None:
                    return {"stored": False, "reason": "vector_rejected",
                            "backend": self._backend}
                with self._lock:
                    self._stats["written"] += 1
                return {"stored": True, "backend": "pgvector", "memory_id": doc_id,
                        "row_id": row_id, "fallback_embedding": fallback}
            except PGVectorUnavailable as exc:
                reason = str(getattr(exc, "code", "") or "pgvector_write_failed")[:100]
                log.warning("[MemoryRuntime] pgvector write failed; safe fallback active (%s)",
                            reason)
                with self._lock:
                    self._backend = "in_memory"
                    self._backend_error = reason
        self._memory.upsert(vector, record)
        with self._lock:
            self._stats["written"] += 1
        return {"stored": True, "backend": "in_memory", "memory_id": doc_id,
                "fallback_embedding": fallback,
                "fallback_reason": self._backend_error or "pgvector_not_configured"}

    def remember_many(self, entries: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
        accepted, rejected = [], []
        for index, entry in enumerate(entries):
            if index >= MAX_BATCH:
                rejected.append({"index": index, "reason": "batch_limit"})
                continue
            receipt = self.remember(
                str(entry.get("text") or ""),
                entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {},
                memory_id=entry.get("memory_id"),
                kind=str(entry.get("kind") or "passage"),
            )
            (accepted if receipt.get("stored") else rejected).append(
                {"index": index, **receipt})
        return {"accepted": accepted, "rejected": rejected,
                "backend": self._backend}

    def remember_derivative(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Index a Core-authored derivative vector without re-embedding it.

        Core supplies the 384-d e5 vector and the provenance of the document it
        came from, so Cloud must not re-derive either. ``validate_proposal``
        checks that provenance *before* any backend work: a refused proposal
        never reaches a store and never consumes an embedding call. An accepted
        row is routed to pgvector when healthy and to the in-process store
        otherwise, exactly like :meth:`remember`.

        Key policy (``niblit.derivative-key/1``) keeps one derivative row per
        Core ``source_doc_id``:

        * ``insert`` — first derivative for that Core document;
        * ``upsert_same_doc`` — the same ``doc_id`` again (a retry); the store
          replaces the row in place, so replaying a batch is idempotent;
        * ``derivative_key_conflict`` — a *different* ``doc_id`` claiming the same
          ``text_sha256``. Core ids are content addressed, so two ids for one
          content is an upstream identity violation; it is refused instead of
          duplicating the vector invisibly;
        * ``supersede`` — new content under a new ``doc_id`` replaces the earlier
          row, which the receipt names and which is dropped best-effort so recall
          never returns two rows for one Core memory.

        Neither a refusal nor a supersede re-embeds anything: the vector always
        arrives from Core.
        """
        try:
            row = validate_proposal(payload)
        except BridgeRefusal as exc:
            return {"stored": False, "reason": exc.code, "detail": exc.detail,
                    "backend": self._backend, "contract": BRIDGE_CONTRACT}
        # The backend is resolved first so classification can consult the
        # durable key when this worker has not seen the source yet.
        self.initialize()
        check = self._classify_derivative(row)
        if check.action == ACTION_DUPLICATE_CONTENT_CONFLICT:
            with self._lock:
                self._stats["conflicts"] += 1
            return {"stored": False, "reason": REASON_DERIVATIVE_KEY_CONFLICT,
                    "detail": f"{check.existing_doc_id} already holds text_sha256 "
                              f"{check.text_sha256[:12]} for {check.source_doc_id}",
                    "doc_id": row.doc_id, "existing_doc_id": check.existing_doc_id,
                    "source_doc_id": check.source_doc_id, "action": check.action,
                    "backend": self._backend, "contract": BRIDGE_CONTRACT}
        record = dict(row.metadata)
        record.update({"memory_id": row.doc_id, "kind": "derivative",
                       "indexed_at": time.time()})
        stored_backend = "in_memory"
        row_id: Optional[int] = None
        action: str = check.action
        superseded_doc_id: Optional[str] = check.supersedes
        superseded_deleted: Optional[bool] = None
        durable = False
        write_derivative = getattr(self._postgres, "write_derivative", None)
        if (self._backend == "pgvector" and self._postgres is not None
                and callable(write_derivative)):
            try:
                outcome = write_derivative(list(row.vector), record, doc_id=row.doc_id)
            except PGVectorUnavailable as exc:
                reason = str(getattr(exc, "code", "") or "pgvector_derivative_write_failed")[:100]
                log.warning("[MemoryRuntime] pgvector derivative write failed; safe fallback active (%s)",
                            reason)
                with self._lock:
                    self._backend = "in_memory"
                    self._backend_error = reason
            else:
                if not outcome.get("written"):
                    reason = str(outcome.get("reason") or "vector_rejected")
                    if reason == "duplicate_content_conflict":
                        with self._lock:
                            self._stats["conflicts"] += 1
                        existing = outcome.get("existing_doc_id")
                        return {
                            "stored": False,
                            "reason": REASON_DERIVATIVE_KEY_CONFLICT,
                            "detail": f"{existing} already holds text_sha256 "
                                      f"{row.metadata['text_sha256'][:12]} for "
                                      f"{row.metadata['source_doc_id']}",
                            "doc_id": row.doc_id, "existing_doc_id": existing,
                            "source_doc_id": row.metadata["source_doc_id"],
                            "action": ACTION_DUPLICATE_CONTENT_CONFLICT,
                            "backend": self._backend, "contract": BRIDGE_CONTRACT}
                    return {"stored": False, "reason": reason,
                            "backend": self._backend, "contract": BRIDGE_CONTRACT,
                            "action": outcome.get("action")}
                durable = True
                row_id = outcome.get("row_id")
                stored_backend = "pgvector"
                action = str(outcome.get("action") or check.action)
                superseded_doc_id = outcome.get("superseded_doc_id", check.supersedes)
                superseded_deleted = outcome.get("superseded_deleted")
        elif self._backend == "pgvector" and self._postgres is not None:
            try:
                row_id = self._postgres.upsert(list(row.vector), record, doc_id=row.doc_id)
                if row_id is None:
                    return {"stored": False, "reason": "vector_rejected",
                            "backend": self._backend, "contract": BRIDGE_CONTRACT,
                            "action": check.action}
                stored_backend = "pgvector"
            except PGVectorUnavailable as exc:
                reason = str(getattr(exc, "code", "") or "pgvector_derivative_write_failed")[:100]
                log.warning("[MemoryRuntime] pgvector derivative write failed; safe fallback active (%s)",
                            reason)
                with self._lock:
                    self._backend = "in_memory"
                    self._backend_error = reason
        if stored_backend == "in_memory":
            self._memory.upsert(list(row.vector), record)
        if action == ACTION_SUPERSEDE:
            with self._lock:
                self._stats["superseded"] += 1
            # The durable path already dropped the row inside its transaction.
            if not durable and superseded_doc_id:
                superseded_deleted = self._drop_derivative(superseded_doc_id)
        self._remember_derivative_key(row)
        with self._lock:
            self._stats["derivatives"] += 1
        return {"stored": True, "backend": stored_backend, "memory_id": row.doc_id,
                "row_id": row_id, "source_doc_id": row.metadata["source_doc_id"],
                "dimension": row.dimension, "fallback": row.metadata["fallback"],
                "fallback_reason": (
                    (self._backend_error or "pgvector_not_configured")
                    if stored_backend == "in_memory" else None
                ),
                "contract": BRIDGE_CONTRACT, "action": action,
                "existing_doc_id": check.existing_doc_id,
                "superseded_doc_id": superseded_doc_id,
                "superseded_deleted": superseded_deleted}

    # ── derivative key bookkeeping ──────────────────────────────────────
    def _classify_derivative(self, row: Any) -> Any:
        """Classify *row* against remembered source keys, then the store.

        The in-process map is fast and bounded, but it is per worker. When this
        worker has not seen the source yet, the store is asked which row it
        holds, so a restarted or second worker still refuses a duplicate and
        still supersedes instead of blindly inserting a second row.
        """
        source = row.metadata["source_doc_id"]
        with self._derivative_lock:
            previous = self._derivative_sources.get(source)
        if previous is None:
            previous = self._durable_source_key(source)
        return classify_derivative_key(
            doc_id=row.doc_id,
            source_doc_id=source,
            text_sha256=row.metadata["text_sha256"],
            seen_by_source={} if previous is None else {source: previous},
        )

    def _durable_source_key(self, source_doc_id: str) -> Optional[tuple[str, str]]:
        """Ask the store which row it holds for a Core source (cross-worker)."""
        lookup = getattr(self._postgres, "source_key", None)
        if self._postgres is None or self._backend != "pgvector" or not callable(lookup):
            return None
        try:
            found = lookup(source_doc_id)
        except Exception as exc:  # a lookup miss must not block the write
            log.warning("[MemoryRuntime] durable derivative key lookup failed: %s",
                        type(exc).__name__)
            return None
        if not isinstance(found, Mapping) or not found.get("doc_id"):
            return None
        return str(found["doc_id"]), str(found.get("text_sha256") or "")

    def _remember_derivative_key(self, row: Any) -> None:
        """Record the stored row for its source, keeping the map bounded."""
        with self._derivative_lock:
            self._derivative_sources[row.metadata["source_doc_id"]] = (
                row.doc_id,
                row.metadata["text_sha256"],
            )
            while len(self._derivative_sources) > MAX_DERIVATIVE_KEYS:
                self._derivative_sources.pop(next(iter(self._derivative_sources)))

    def _drop_derivative(self, doc_id: str) -> bool:
        """Best-effort removal of a superseded row. Never raises.

        A failed cleanup must not turn a successful write into an error, so the
        failure is logged and reported as ``False`` in the receipt; the new row is
        still stored and recall still resolves the source to the newest document.
        """
        try:
            if self._backend == "pgvector" and self._postgres is not None:
                return bool(self._postgres.delete(doc_id=doc_id))
            return bool(self._memory.delete(memory_id=doc_id))
        except Exception as exc:  # bounded cleanup; never mask the stored row
            log.warning("[MemoryRuntime] could not drop superseded derivative %s: %s",
                        doc_id, type(exc).__name__)
            return False

    def forget(self, memory_id: str) -> Dict[str, Any]:
        doc_id = str(memory_id or "").strip()
        if not doc_id:
            return {"deleted": False, "reason": "memory_id_required"}
        if self._backend == "pgvector" and self._postgres is not None:
            try:
                return {"deleted": self._postgres.delete(doc_id=doc_id),
                        "backend": "pgvector", "memory_id": doc_id}
            except PGVectorUnavailable as exc:
                return {"deleted": False, "reason": exc.code, "backend": "pgvector"}
        return {"deleted": False, "backend": "in_memory",
                "reason": "in_memory_delete_not_supported", "memory_id": doc_id}

    # ── reads ───────────────────────────────────────────────────────────
    def recall(self, query: str, top_k: int = 5, *,
               min_similarity: Optional[float] = None,
               filters: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        text = str(query or "").strip()
        if not text:
            return {"results": [], "reason": "empty_query", "backend": self._backend}
        self.initialize()
        limit = max(1, min(int(top_k), 50))
        try:
            vector = self.embeddings.embed(text, kind="query")
        except EmbeddingUnavailable as exc:
            return {"results": [], "reason": exc.code, "backend": self._backend,
                    "detail": exc.detail}
        if self._backend == "pgvector" and self._postgres is not None:
            try:
                hits = self._postgres.search(vector, limit,
                                             min_similarity=min_similarity,
                                             filters=filters)
                with self._lock:
                    self._stats["recalled"] += len(hits)
                    if not hits:
                        self._stats["misses"] += 1
                return {"backend": "pgvector", "results": hits,
                        "embedding": self.embeddings.get_health()["provider"]}
            except PGVectorUnavailable as exc:
                reason = str(getattr(exc, "code", "") or "pgvector_search_failed")[:100]
                log.warning("[MemoryRuntime] pgvector search failed; safe fallback active (%s)",
                            reason)
                with self._lock:
                    self._backend = "in_memory"
                    self._backend_error = reason
        raw = self._memory.search(vector, top_k=limit)
        hits = []
        for item in raw:
            score = float(item.get("score") or 0.0)
            if min_similarity is not None and score < float(min_similarity):
                continue
            metadata = item.get("metadata") or {}
            if filters and any(metadata.get(key) != value
                               for key, value in dict(filters).items()):
                continue
            hits.append({"doc_id": metadata.get("memory_id"),
                         "metadata": metadata, "similarity": score})
        with self._lock:
            self._stats["recalled"] += len(hits)
            if not hits:
                self._stats["misses"] += 1
        return {"backend": "in_memory", "results": hits,
                "embedding": self.embeddings.get_health()["provider"],
                "fallback_reason": self._backend_error or "pgvector_not_configured"}

    # ── observability ───────────────────────────────────────────────────
    def health(self) -> Dict[str, Any]:
        backend_health: Dict[str, Any]
        if self._postgres is not None and self._backend == "pgvector":
            backend_health = self._postgres.get_health()
        else:
            backend_health = {
                **self._memory.get_health(),
                "status": "degraded",
                "reason": self._backend_error or "pgvector_not_configured",
            }
        backend_ready = (
            self._backend == "pgvector"
            and backend_health.get("status") == "healthy"
        )
        return {
            "contract": CONTRACT,
            "status": "ok" if backend_ready else "degraded",
            "backend": self._backend,
            "backend_error": self._backend_error or backend_health.get("error") or backend_health.get("reason"),
            "dimension": self.dimension,
            "backend_health": backend_health,
            "embeddings": self.embeddings.get_health(),
            "derivative_keys": {
                "contract": DERIVATIVE_KEY_CONTRACT,
                "sources": len(self._derivative_sources),
                "max": MAX_DERIVATIVE_KEYS,
                # True when PostgreSQL enforces one row per source_doc_id, i.e.
                # the dedupe verdict survives a restart and a second worker.
                "durable": self._backend == "pgvector",
            },
            "stats": dict(self._stats),
        }


def get_memory_runtime(
    embeddings: Optional[EmbeddingService] = None,
    *,
    config: Any = None,
) -> MemoryRuntime:
    """Process-level singleton used by the gateway and runtime health checks."""
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = MemoryRuntime.from_environment(embeddings, config=config)
        return _runtime


def reset_memory_runtime() -> None:
    """Test hook: close and forget the singleton."""
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            _runtime.close()
        _runtime = None


_runtime: Optional[MemoryRuntime] = None
_runtime_lock = threading.Lock()

__all__ = ["CONTRACT", "MemoryRuntime", "get_memory_runtime", "reset_memory_runtime"]
