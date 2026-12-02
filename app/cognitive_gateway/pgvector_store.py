"""Synchronous, pooled PostgreSQL/pgvector store for MemoryRuntime.

MemoryRuntime is deliberately a synchronous facade. FastAPI invokes its
blocking lifecycle and retrieval methods through a worker thread; this store
therefore uses psycopg's synchronous ConnectionPool rather than exposing
coroutines that callers could accidentally leave un-awaited.
"""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Optional

try:
    from psycopg_pool import ConnectionPool  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional in lightweight test environments
    ConnectionPool = None  # type: ignore[assignment,misc]

try:
    from psycopg import errors as psycopg_errors
except ImportError:  # pragma: no cover - psycopg is a declared runtime dependency
    psycopg_errors = None


def require_connection_pool(pool: Optional[Any]) -> Any:
    if ConnectionPool is None:
        raise RuntimeError(
            "psycopg_pool is not installed in the active Python environment; "
            "provide a fake/stub store for unit tests or install psycopg_pool."
        )
    if pool is None:
        raise RuntimeError("PostgreSQL ConnectionPool was not initialized.")
    return pool


class PGVectorUnavailable(RuntimeError):
    """Typed, secret-safe backend failure."""

    def __init__(self, code: str, detail: str = "pgvector backend unavailable") -> None:
        self.code = str(code or "pgvector_unavailable")
        self.detail = str(detail or "pgvector backend unavailable")
        super().__init__(f"{self.code}: {self.detail}")


def _format_vector(values: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"


class PGVectorStore:
    def __init__(
        self,
        dsn: str | None = None,
        dimension: int = 384,
        min_size: int | None = None,
        max_size: int | None = None,
        table_name: str = "niblit_vectors",
        *,
        pool_min: int | None = None,
        pool_max: int | None = None,
        connect_timeout: float = 10.0,
        statement_timeout_ms: int = 15000,
        index_kind: str = "hnsw",
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.dsn = dsn or os.getenv("NIBLIT_PGVECTOR_DSN") or os.getenv("DATABASE_URL") or ""
        self.dimension = int(dimension)
        self.min_size = int(pool_min if pool_min is not None else (min_size if min_size is not None else 1))
        self.max_size = int(pool_max if pool_max is not None else (max_size if max_size is not None else 8))
        self.connect_timeout = float(connect_timeout)
        self.statement_timeout_ms = int(statement_timeout_ms)
        self.index_kind = str(index_kind or "hnsw").lower()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
            raise ValueError("invalid_pgvector_table_name")
        self.table_name = table_name
        self._connection_factory = connection_factory
        self._pool: ConnectionPool | None = None
        self._initialized = False
        self._last_error: str | None = None
        self._last_probe_at = 0.0
        self._active_index: str | None = None
        if self.dimension < 1 or self.min_size < 1 or self.max_size < self.min_size:
            raise ValueError("invalid_pgvector_pool_or_dimension_configuration")

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._connection_factory is not None:
            conn = self._connection_factory()
            try:
                yield conn
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            return
        if not self.dsn:
            raise PGVectorUnavailable("dsn_missing", "PostgreSQL DSN is not configured")
        if self._pool is None:
            try:
                self._pool = ConnectionPool(
                    conninfo=self.dsn,
                    min_size=self.min_size,
                    max_size=self.max_size,
                    timeout=self.connect_timeout,
                    kwargs={"options": f"-c statement_timeout={self.statement_timeout_ms}"},
                    open=False,
                )
                self._pool.open(wait=True, timeout=self.connect_timeout)
            except Exception as exc:
                self._pool = None
                raise PGVectorUnavailable(
                    "connection_failed", f"PostgreSQL connection/pool initialization failed ({type(exc).__name__})"
                ) from exc
        try:
            with self._pool.connection(timeout=self.connect_timeout) as conn:
                yield conn
        except PGVectorUnavailable:
            raise
        except Exception as exc:
            raise PGVectorUnavailable(
                "connection_failed", f"PostgreSQL operation failed ({type(exc).__name__})"
            ) from exc

    @staticmethod
    def _finish(conn: Any, *, commit: bool) -> None:
        method = getattr(conn, "commit" if commit else "rollback", None)
        if callable(method):
            method()

    def initialize(self) -> None:
        if self._initialized:
            return
        table = self.table_name
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    cur.execute(
                        f"""CREATE TABLE IF NOT EXISTS {table} (
                            id BIGSERIAL PRIMARY KEY,
                            doc_id TEXT NOT NULL UNIQUE,
                            source_doc_id TEXT,
                            text_sha256 TEXT,
                            content TEXT NOT NULL DEFAULT '',
                            vector vector({self.dimension}) NOT NULL,
                            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )"""
                    )
                    cur.execute(
                        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS source_doc_id TEXT"
                    )
                    cur.execute(
                        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS text_sha256 TEXT"
                    )
                    cur.execute(
                        f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_source_idx "
                        f"ON {table} (source_doc_id) WHERE source_doc_id IS NOT NULL"
                    )
                self._finish(conn, commit=True)
            self._ensure_vector_index()
            self._initialized = True
            self._last_error = None
        except PGVectorUnavailable:
            raise
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}"
            raise PGVectorUnavailable(
                "initialize_failed", f"pgvector schema/extension initialization failed ({type(exc).__name__})"
            ) from exc

    def _ensure_vector_index(self) -> None:
        table = self.table_name
        requested = self.index_kind if self.index_kind in {"hnsw", "ivfflat"} else "hnsw"
        candidates = [requested] + (["ivfflat"] if requested == "hnsw" else [])
        last_exc: Exception | None = None
        for kind in candidates:
            try:
                with self._connection() as conn:
                    with conn.cursor() as cur:
                        if kind == "hnsw":
                            cur.execute(
                                f"CREATE INDEX IF NOT EXISTS {table}_vector_idx "
                                f"ON {table} USING hnsw (vector vector_cosine_ops)"
                            )
                        else:
                            cur.execute(
                                f"CREATE INDEX IF NOT EXISTS {table}_vector_idx "
                                f"ON {table} USING ivfflat (vector vector_cosine_ops) WITH (lists = 100)"
                            )
                    self._finish(conn, commit=True)
                self._active_index = kind
                return
            except Exception as exc:
                last_exc = exc
                self._active_index = None
        raise PGVectorUnavailable(
            "vector_index_failed", f"pgvector index creation failed ({type(last_exc).__name__ if last_exc else 'unknown'})"
        ) from last_exc

    def close(self) -> None:
        pool, self._pool = self._pool, None
        self._initialized = False
        if pool is not None:
            try:
                pool.close()
            except Exception as exc:
                raise PGVectorUnavailable("pool_close_failed", f"PostgreSQL pool close failed ({type(exc).__name__})") from exc

    def ping(self) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                alive = cur.fetchone()
                cur.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
                extension = cur.fetchone()
        self._last_probe_at = time.time()
        return bool(alive and alive[0] == 1 and extension and extension[0])

    def get_health(self, *, use_cache: bool = True) -> dict[str, Any]:
        try:
            if not self.ping():
                self._last_error = "vector_extension_missing_or_probe_failed"
                return {"status": "unhealthy", "storage": "postgresql+pgvector",
                        "error": self._last_error, "derivative_source_index": f"{self.table_name}_source_idx"}
            row_count = 0
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT COUNT(*) FROM {self.table_name}")
                    row = cur.fetchone()
                    row_count = int(row[0]) if row else 0
            self._last_error = None
            return {"status": "healthy", "storage": "postgresql+pgvector",
                    "row_count": row_count, "dimension": self.dimension,
                    "index": self._active_index,
                    "derivative_source_index": f"{self.table_name}_source_idx"}
        except PGVectorUnavailable as exc:
            # The typed detail is authored by this adapter and never includes the DSN.
            self._last_error = f"{exc.code}: {exc.detail}"[:300]
            return {"status": "unhealthy", "storage": "postgresql+pgvector",
                    "error": self._last_error,
                    "derivative_source_index": f"{self.table_name}_source_idx"}
        except Exception as exc:
            # Deliberately do not include raw driver exception text or the DSN.
            self._last_error = f"{type(exc).__name__}: postgres_probe_failed"
            return {"status": "unhealthy", "storage": "postgresql+pgvector",
                    "error": self._last_error,
                    "derivative_source_index": f"{self.table_name}_source_idx"}

    def upsert(self, vector: list[float], metadata: Mapping[str, Any],
               doc_id: str | None = None) -> int | None:
        if len(vector) != self.dimension:
            return None
        self.initialize()
        record = dict(metadata or {})
        stable_id = str(doc_id or record.get("memory_id") or "").strip()
        if not stable_id:
            return None
        source = record.get("source_doc_id")
        sha = record.get("text_sha256")
        content = str(record.get("text") or record.get("content") or "")
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""INSERT INTO {self.table_name}
                            (doc_id, source_doc_id, text_sha256, content, vector, metadata, updated_at)
                            VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb, NOW())
                            ON CONFLICT (doc_id) DO UPDATE SET
                              source_doc_id = EXCLUDED.source_doc_id,
                              text_sha256 = EXCLUDED.text_sha256,
                              content = EXCLUDED.content,
                              vector = EXCLUDED.vector,
                              metadata = EXCLUDED.metadata,
                              updated_at = NOW()
                            RETURNING id""",
                        (stable_id, source, sha, content, _format_vector(vector), json.dumps(record)),
                    )
                    row = cur.fetchone()
                self._finish(conn, commit=True)
            return int(row[0]) if row else None
        except PGVectorUnavailable:
            raise
        except Exception as exc:
            raise PGVectorUnavailable("upsert_failed", f"pgvector upsert failed ({type(exc).__name__})") from exc

    def search(self, vector: list[float], top_k: int = 10,
               min_similarity: float | None = None,
               filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        if len(vector) != self.dimension:
            return []
        self.initialize()
        clauses = ["vector IS NOT NULL"]
        params: list[Any] = [_format_vector(vector)]
        for key, value in dict(filters or {}).items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)):
                continue
            clauses.append(f"metadata ->> %s = %s")
            params.extend([str(key), str(value)])
        where = " AND ".join(clauses)
        params.extend([_format_vector(vector), max(1, min(int(top_k), 100))])
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""SELECT id, doc_id, metadata,
                            1.0 - (vector <=> %s::vector) AS similarity
                            FROM {self.table_name}
                            WHERE {where}
                            ORDER BY vector <=> %s::vector ASC LIMIT %s""",
                        tuple(params),
                    )
                    rows = cur.fetchall()
            results = []
            for row in rows:
                metadata = row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}")
                score = float(row[3])
                if min_similarity is None or score >= float(min_similarity):
                    results.append({"id": row[0], "doc_id": row[1],
                                    "metadata": metadata, "similarity": score})
            return results
        except PGVectorUnavailable:
            raise
        except Exception as exc:
            raise PGVectorUnavailable("search_failed", f"pgvector search failed ({type(exc).__name__})") from exc

    def delete(self, doc_id: str | None = None) -> bool:
        if not doc_id:
            raise ValueError("explicit_doc_id_required")
        self.initialize()
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"DELETE FROM {self.table_name} WHERE doc_id = %s", (str(doc_id),))
                    deleted = int(getattr(cur, "rowcount", 0) or 0) > 0
                self._finish(conn, commit=True)
            return deleted
        except PGVectorUnavailable:
            raise
        except Exception as exc:
            raise PGVectorUnavailable("delete_failed", f"pgvector delete failed ({type(exc).__name__})") from exc

    def source_key(self, source_doc_id: str) -> dict[str, str] | None:
        source = str(source_doc_id or "").strip()
        if not source:
            return None
        self.initialize()
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT doc_id, text_sha256 FROM {self.table_name} "
                        "WHERE source_doc_id = %s LIMIT 1", (source,)
                    )
                    row = cur.fetchone()
            return {"doc_id": str(row[0]), "text_sha256": str(row[1] or "")} if row else None
        except Exception as exc:
            raise PGVectorUnavailable("source_key_failed", f"derivative source lookup failed ({type(exc).__name__})") from exc

    def write_derivative(self, vector: list[float], metadata: Mapping[str, Any],
                         *, doc_id: str) -> dict[str, Any]:
        record = dict(metadata or {})
        source = str(record.get("source_doc_id") or "").strip()
        sha = str(record.get("text_sha256") or "").strip()
        if not source:
            return {"written": False, "reason": "source_doc_id_required"}
        if len(vector) != self.dimension:
            return {"written": False, "reason": "vector_rejected"}
        self.initialize()
        for attempt in range(2):
            try:
                with self._connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            f"SELECT doc_id, text_sha256 FROM {self.table_name} "
                            "WHERE source_doc_id = %s FOR UPDATE", (source,)
                        )
                        held = cur.fetchone()
                        existing_doc = str(held[0]) if held else None
                        existing_sha = str(held[1] or "") if held else None
                        if held and existing_doc != doc_id and existing_sha == sha:
                            self._finish(conn, commit=False)
                            return {"written": False, "reason": "duplicate_content_conflict",
                                    "action": "duplicate_content_conflict",
                                    "existing_doc_id": existing_doc}
                        action = ("upsert_same_doc" if held and existing_doc == doc_id
                                  else "supersede" if held else "insert")
                        if held and existing_doc != doc_id:
                            cur.execute(f"DELETE FROM {self.table_name} WHERE doc_id = %s", (existing_doc,))
                        cur.execute(
                            f"""INSERT INTO {self.table_name}
                                (doc_id, source_doc_id, text_sha256, content, vector, metadata, updated_at)
                                VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb, NOW())
                                RETURNING id""",
                            (doc_id, source, sha, str(record.get("text") or ""),
                             _format_vector(vector), json.dumps(record)),
                        )
                        row = cur.fetchone()
                    self._finish(conn, commit=True)
                return {"written": True, "row_id": int(row[0]) if row else None,
                        "action": action, "existing_doc_id": existing_doc,
                        "superseded_doc_id": existing_doc if action == "supersede" else None,
                        "superseded_deleted": True if action == "supersede" else None}
            except Exception as exc:
                try:
                    if 'conn' in locals():
                        self._finish(conn, commit=False)
                except Exception:
                    pass
                # A competing worker may have won the partial unique-index race.
                if attempt == 0:
                    winner = self.source_key(source)
                    if winner:
                        if winner["doc_id"] != doc_id and winner["text_sha256"] == sha:
                            return {"written": False, "reason": "duplicate_content_conflict",
                                    "action": "duplicate_content_conflict",
                                    "existing_doc_id": winner["doc_id"]}
                        if winner["doc_id"] != doc_id:
                            continue
                raise PGVectorUnavailable(
                    "derivative_write_failed", f"pgvector derivative write failed ({type(exc).__name__})"
                ) from exc
        raise PGVectorUnavailable("derivative_write_failed", "pgvector derivative retry exhausted")


__all__ = ["PGVectorStore", "PGVectorUnavailable"]
