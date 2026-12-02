"""Durable derivative identity: one Cloud row per Core memory, across workers.

``MemoryRuntime`` still classifies with the pure ``niblit.derivative-key/1``
policy, but it no longer trusts a per-process map alone. These tests drive
``PGVectorStore.write_derivative`` and ``PGVectorStore.source_key`` through an
injected connection factory, so no PostgreSQL server is required, and then run
two runtime instances against one shared store to prove a restarted or second
worker reaches the same verdict.
"""

from __future__ import annotations

import itertools

import pytest

from app.cognitive_gateway.memory_runtime import (
    REASON_DERIVATIVE_KEY_CONFLICT,
    MemoryRuntime,
)
from app.cognitive_gateway.pgvector_store import PGVectorStore, PGVectorUnavailable
from app.inference.native_memory_bridge import (
    ACTION_DUPLICATE_CONTENT_CONFLICT,
    ACTION_INSERT,
    ACTION_SUPERSEDE,
    ACTION_UPSERT_SAME_DOC,
)

DIMENSION = 4
DOC_ID = "mem-" + "a" * 24
SOURCE_DOC_ID = "mem-" + "b" * 24
SHA = "c" * 64
NEW_DOC_ID = "mem-" + "d" * 24
NEW_SHA = "e" * 64


class TableState:
    """Minimal in-memory table with the columns the durable policy reads."""

    def __init__(self) -> None:
        self.by_doc: dict[str, tuple[str, str]] = {}
        self.by_source: dict[str, tuple[str, str]] = {}
        self.log: list[tuple[str, object]] = []
        self.rollbacks = 0
        self.fail_unique_once = False
        self._ids = itertools.count(1)

    def next_id(self) -> int:
        return next(self._ids)


class TableCursor:
    def __init__(self, state: TableState) -> None:
        self.state = state
        self.rows: list[tuple] = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        text = " ".join(sql.split())
        self.state.log.append((text, params))
        self.rows = []
        self.rowcount = 0
        if text.startswith("SELECT doc_id, text_sha256") and "FOR UPDATE" in text:
            source = (params or ("",))[0]
            held = self.state.by_source.get(source)
            self.rows = [held] if held else []
            self.rowcount = len(self.rows)
        elif text.startswith("SELECT doc_id, text_sha256") and "LIMIT 1" in text:
            source = (params or ("",))[0]
            held = self.state.by_source.get(source)
            self.rows = [held] if held else []
            self.rowcount = len(self.rows)
        elif text.startswith("DELETE FROM niblit_vectors WHERE doc_id"):
            doc_id = (params or ("",))[0]
            held = self.state.by_doc.pop(doc_id, None)
            if held is not None:
                self.state.by_source.pop(held[0], None)
            self.rowcount = 1 if held else 0
        elif text.startswith("INSERT INTO niblit_vectors"):
            doc_id, source, sha = params[0], params[1], params[2]
            if self.state.fail_unique_once:
                self.state.fail_unique_once = False
                raise RuntimeError(
                    'duplicate key value violates unique constraint "niblit_vectors_source_idx"'
                )
            if doc_id in self.state.by_doc:
                previous = self.state.by_doc[doc_id]
                self.state.by_source.pop(previous[0], None)
            self.state.by_doc[doc_id] = (source, sha)
            self.state.by_source[source] = (doc_id, sha)
            self.rows = [(self.state.next_id(),)]
            self.rowcount = 1

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class TableConnection:
    """Connection that models a transaction: rollback restores the snapshot."""

    def __init__(self, state: TableState) -> None:
        self.state = state
        self._snapshot = (dict(state.by_doc), dict(state.by_source))

    def cursor(self):
        return TableCursor(self.state)

    def commit(self):
        return None

    def rollback(self):
        docs, sources = self._snapshot
        self.state.by_doc = dict(docs)
        self.state.by_source = dict(sources)
        self.state.rollbacks += 1

    def close(self):
        return None


def make_store(state: TableState, *, dimension: int = DIMENSION) -> PGVectorStore:
    return PGVectorStore(
        dimension=dimension,
        connection_factory=lambda: TableConnection(state),
        table_name="niblit_vectors",
    )


def metadata(*, doc_id: str = DOC_ID, source: str = SOURCE_DOC_ID, sha: str = SHA):
    return {"memory_id": doc_id, "source_doc_id": source, "text_sha256": sha}


def vector(index: int = 0) -> list[float]:
    values = [0.0] * DIMENSION
    values[index % DIMENSION] = 1.0
    return values


# ── Schema ──────────────────────────────────────────────────────────────────


def test_the_schema_adds_durable_derivative_identity():
    state = TableState()
    store = make_store(state)

    store.initialize()

    sql = " ".join(text for text, _ in state.log)
    assert "source_doc_id TEXT" in sql
    assert "text_sha256 TEXT" in sql
    assert "CREATE UNIQUE INDEX IF NOT EXISTS niblit_vectors_source_idx" in sql
    assert "WHERE source_doc_id IS NOT NULL" in sql
    store.close()


def test_health_reports_the_derivative_source_index():
    store = make_store(TableState())

    health = store.get_health(use_cache=False)

    assert health["derivative_source_index"] == "niblit_vectors_source_idx"
    store.close()


# ── Durable classification ──────────────────────────────────────────────────


def test_the_first_derivative_for_a_source_is_an_insert():
    state = TableState()
    store = make_store(state)

    outcome = store.write_derivative(vector(), metadata(), doc_id=DOC_ID)

    assert outcome["written"] is True
    assert outcome["action"] == ACTION_INSERT
    assert outcome["existing_doc_id"] is None
    assert state.by_source[SOURCE_DOC_ID] == (DOC_ID, SHA)
    assert store.source_key(SOURCE_DOC_ID) == {"doc_id": DOC_ID, "text_sha256": SHA}
    store.close()


def test_replaying_the_same_doc_id_is_an_idempotent_upsert():
    state = TableState()
    store = make_store(state)
    store.write_derivative(vector(), metadata(), doc_id=DOC_ID)

    outcome = store.write_derivative(vector(), metadata(), doc_id=DOC_ID)

    assert outcome["action"] == ACTION_UPSERT_SAME_DOC
    assert list(state.by_doc) == [DOC_ID]
    assert not any(text.startswith("DELETE FROM niblit_vectors WHERE doc_id")
                   for text, _ in state.log)
    store.close()


def test_identical_content_under_a_second_doc_id_is_refused():
    state = TableState()
    store = make_store(state)
    store.write_derivative(vector(), metadata(), doc_id=DOC_ID)

    outcome = store.write_derivative(vector(), metadata(doc_id=NEW_DOC_ID), doc_id=NEW_DOC_ID)

    assert outcome["written"] is False
    assert outcome["reason"] == "duplicate_content_conflict"
    assert outcome["action"] == ACTION_DUPLICATE_CONTENT_CONFLICT
    assert outcome["existing_doc_id"] == DOC_ID
    # A refusal rolls back and leaves the stored row untouched.
    assert state.rollbacks == 1
    assert list(state.by_doc) == [DOC_ID]
    store.close()


def test_new_content_for_the_same_source_supersedes_in_one_transaction():
    state = TableState()
    store = make_store(state)
    store.write_derivative(vector(), metadata(), doc_id=DOC_ID)

    outcome = store.write_derivative(
        vector(1), metadata(doc_id=NEW_DOC_ID, sha=NEW_SHA), doc_id=NEW_DOC_ID
    )

    assert outcome["written"] is True
    assert outcome["action"] == ACTION_SUPERSEDE
    assert outcome["superseded_doc_id"] == DOC_ID
    assert outcome["superseded_deleted"] is True
    assert list(state.by_doc) == [NEW_DOC_ID]
    assert state.by_source[SOURCE_DOC_ID] == (NEW_DOC_ID, NEW_SHA)
    store.close()


def test_a_concurrent_unique_violation_is_retried_against_the_winning_row():
    state = TableState()
    store = make_store(state)
    # Another worker inserted a row for this source between our SELECT and INSERT.
    state.by_doc[DOC_ID] = (SOURCE_DOC_ID, SHA)
    state.by_source[SOURCE_DOC_ID] = (DOC_ID, SHA)
    state.fail_unique_once = True

    outcome = store.write_derivative(
        vector(1), metadata(doc_id=NEW_DOC_ID, sha=NEW_SHA), doc_id=NEW_DOC_ID
    )

    assert outcome["written"] is True
    assert outcome["action"] == ACTION_SUPERSEDE
    assert outcome["superseded_doc_id"] == DOC_ID
    assert list(state.by_doc) == [NEW_DOC_ID]
    store.close()


@pytest.mark.parametrize(
    ("payload", "values", "reason"),
    [
        ({"text_sha256": SHA}, vector(), "source_doc_id_required"),
        ({"source_doc_id": SOURCE_DOC_ID}, [0.1, 0.2], "vector_rejected"),
    ],
)
def test_a_derivative_without_its_identity_is_refused(payload, values, reason):
    state = TableState()
    store = make_store(state)

    outcome = store.write_derivative(values, payload, doc_id=DOC_ID)

    assert outcome["written"] is False
    assert outcome["reason"] == reason
    assert state.by_doc == {}
    store.close()


def test_a_dead_transaction_surfaces_as_a_typed_failure():
    class Broken(TableConnection):
        def cursor(self):
            cursor = TableCursor(self.state)

            def execute(sql, params=None):
                if "INSERT INTO niblit_vectors" in sql:
                    raise RuntimeError("connection reset")
                TableCursor.execute(cursor, sql, params)

            cursor.execute = execute
            return cursor

    state = TableState()
    store = PGVectorStore(
        dimension=DIMENSION,
        connection_factory=lambda: Broken(state),
        table_name="niblit_vectors",
    )

    with pytest.raises(PGVectorUnavailable, match="derivative_write_failed"):
        store.write_derivative(vector(), metadata(), doc_id=DOC_ID)
    store.close()


def test_source_key_reports_absence_without_raising():
    state = TableState()
    store = make_store(state)

    assert store.source_key("mem-" + "0" * 24) is None
    assert store.source_key("") is None
    store.close()


# ── Two workers, one store ──────────────────────────────────────────────────


class RecordingEmbeddings:
    allow_fallback = False

    def initialize(self):
        return True

    def embed(self, text, kind="passage"):
        return vector()

    def get_health(self):
        return {"provider": "stub-e5", "stats": {"fallbacks": 0}, "available": True}


class SharedStore:
    """pgvector-compatible store with the durable methods, backed by TableState."""

    def __init__(self, state: TableState) -> None:
        self.state = state
        # MemoryRuntime rows are 384-d; the store must match or every write is
        # refused for the wrong reason.
        self._store = make_store(state, dimension=384)

    def initialize(self):
        return None

    def get_health(self, **kwargs):
        return {"status": "healthy", "storage": "postgresql+pgvector"}

    def upsert(self, vector, metadata, *, doc_id=None):
        return self._store.upsert(vector, metadata, doc_id=doc_id)

    def write_derivative(self, vector, metadata, *, doc_id):
        return self._store.write_derivative(vector, metadata, doc_id=doc_id)

    def source_key(self, source_doc_id):
        return self._store.source_key(source_doc_id)

    def delete(self, doc_id=None):
        held = self.state.by_doc.pop(doc_id, None)
        if held is not None:
            self.state.by_source.pop(held[0], None)
        return held is not None

    def close(self):
        return None


def proposal(**overrides):
    base = {
        "doc_id": DOC_ID,
        "authority": "niblit-core",
        "derived": True,
        "source_doc_id": SOURCE_DOC_ID,
        "text_sha256": SHA,
        "domain": "memory",
        "score": 0.5,
        "vector": unit_vector_for_bridge(0),
        "vector_norm": 1.0,
        "embedding": {
            "model": "intfloat/multilingual-e5-small",
            "dim": 384,
            "preprocessing_version": "niblit.e5-prefix/1",
            "fallback": True,
        },
    }
    base.update(overrides)
    return base


def unit_vector_for_bridge(index: int = 0):
    values = [0.0] * 384
    values[index] = 1.0
    return values


def runtime_with(state: TableState) -> MemoryRuntime:
    return MemoryRuntime(
        RecordingEmbeddings(), postgres=SharedStore(state), dimension=384
    )


def test_a_second_worker_refuses_a_conflict_it_never_saw_in_process():
    state = TableState()
    first = runtime_with(state)
    first.remember_derivative(proposal())

    second = runtime_with(state)
    assert second.health()["derivative_keys"]["sources"] == 0

    receipt = second.remember_derivative(proposal(doc_id=NEW_DOC_ID))

    assert receipt["stored"] is False
    assert receipt["reason"] == REASON_DERIVATIVE_KEY_CONFLICT
    assert receipt["existing_doc_id"] == DOC_ID
    assert receipt["action"] == ACTION_DUPLICATE_CONTENT_CONFLICT
    assert state.by_doc[DOC_ID][0] == SOURCE_DOC_ID
    first.close()
    second.close()


def test_a_second_worker_supersedes_instead_of_inserting_a_second_row():
    state = TableState()
    first = runtime_with(state)
    first.remember_derivative(proposal())

    second = runtime_with(state)
    receipt = second.remember_derivative(
        proposal(doc_id=NEW_DOC_ID, text_sha256=NEW_SHA, vector=unit_vector_for_bridge(1))
    )

    assert receipt["stored"] is True
    assert receipt["action"] == ACTION_SUPERSEDE
    assert receipt["superseded_doc_id"] == DOC_ID
    assert list(state.by_doc) == [NEW_DOC_ID]
    assert list(state.by_source) == [SOURCE_DOC_ID]
    first.close()
    second.close()


def test_a_durable_conflict_is_reported_with_the_conflict_action():
    state = TableState()
    runtime = runtime_with(state)
    runtime.remember_derivative(proposal())

    receipt = runtime.remember_derivative(proposal(doc_id=NEW_DOC_ID))

    assert receipt["action"] == ACTION_DUPLICATE_CONTENT_CONFLICT
    assert runtime.health()["stats"]["conflicts"] == 1
    assert runtime.health()["derivative_keys"]["durable"] is True
    runtime.close()


def test_a_healthy_pgvector_backend_reports_durable_keys():
    runtime = runtime_with(TableState())

    # ``durable`` describes the backend that is actually serving, so the runtime
    # is initialised first rather than assumed already resolved.
    runtime.initialize()

    assert runtime.health()["backend"] == "pgvector"
    assert runtime.health()["derivative_keys"]["durable"] is True
    runtime.close()


def test_an_in_memory_backend_reports_non_durable_keys():
    runtime = MemoryRuntime(RecordingEmbeddings(), dimension=384)

    assert runtime.health()["derivative_keys"]["durable"] is False
    runtime.close()
