"""Derivative key policy: one row per Core source, never a silent duplicate.

``MemoryRuntime.remember_derivative`` is the only Cloud write that accepts a
Core-authored vector, so it is also the only place a duplicate could appear.
These tests pin the classification rules (``niblit.derivative-key/1``) and the
runtime behaviour they drive: insert, idempotent upsert, an explicit refusal when
identical content arrives under a second doc id, and supersede-with-cleanup when
the Core document changed. No PostgreSQL connection is opened and no embedding
call is spent on any path.
"""

from __future__ import annotations

import pytest

from app.cognitive_gateway import memory_runtime as runtime_module
from app.cognitive_gateway.memory_runtime import (
    MAX_DERIVATIVE_KEYS,
    REASON_DERIVATIVE_KEY_CONFLICT,
    MemoryRuntime,
)
from app.cognitive_gateway.pgvector_store import PGVectorUnavailable
from app.inference.native_memory_bridge import (
    ACTION_DUPLICATE_CONTENT_CONFLICT,
    ACTION_INSERT,
    ACTION_SUPERSEDE,
    ACTION_UPSERT_SAME_DOC,
    CONTRACT as BRIDGE_CONTRACT,
    DERIVATIVE_KEY_CONTRACT,
    classify_derivative_key,
)

DIMENSION = 384
DOC_ID = "mem-" + "a" * 24
SOURCE_DOC_ID = "mem-" + "b" * 24
SHA = "c" * 64
NEW_DOC_ID = "mem-" + "d" * 24
NEW_SHA = "e" * 64


def unit_vector(index: int = 0, *, dimension: int = DIMENSION):
    values = [0.0] * dimension
    values[index % dimension] = 1.0
    return values


def payload(**overrides):
    base = {
        "contract": "niblit.memory-proposal/1",
        "doc_id": DOC_ID,
        "authority": "niblit-core",
        "derived": True,
        "source_doc_id": SOURCE_DOC_ID,
        "text_sha256": SHA,
        "domain": "memory",
        "score": 0.5,
        "vector": unit_vector(0),
        "vector_norm": 1.0,
        "embedding": {
            "model": "intfloat/multilingual-e5-small",
            "dim": DIMENSION,
            "preprocessing_version": "niblit.e5-prefix/1",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "fallback": True,
        },
    }
    base.update(overrides)
    return base


class FakeStore:
    """pgvector-compatible fake: records calls, never connects."""

    def __init__(self, *, accept: bool = True, fail_delete: bool = False, fail_on_write: bool = False):
        self.rows = {}
        self.calls = 0
        self.deletes = []
        self.accept = accept
        self.fail_delete = fail_delete
        self.fail_on_write = fail_on_write

    def initialize(self):
        return None

    def get_health(self, **kwargs):
        return {"status": "healthy", "storage": "postgresql+pgvector", "row_count": len(self.rows)}

    def upsert(self, vector, metadata, *, doc_id=None):
        self.calls += 1
        if self.fail_on_write:
            raise PGVectorUnavailable("upsert_failed", "postgres is down")
        if not self.accept:
            return None
        self.rows[doc_id] = (list(vector), dict(metadata))
        return len(self.rows)

    def search(self, vector, top_k=10, min_similarity=None, filters=None):
        hits = []
        for doc_id, (_vector, metadata) in self.rows.items():
            if filters and any(metadata.get(key) != value for key, value in dict(filters).items()):
                continue
            hits.append({"id": 1, "doc_id": doc_id, "metadata": metadata, "similarity": 0.93})
        return hits[:top_k]

    def delete(self, doc_id=None):
        self.deletes.append(doc_id)
        if self.fail_delete:
            raise PGVectorUnavailable("delete_failed", "postgres is down")
        return self.rows.pop(doc_id, None) is not None

    def close(self):
        return None


class RecordingEmbeddings:
    """Deterministic 384-d embedder that records whether it was consulted."""

    allow_fallback = False

    def __init__(self):
        self.calls = []

    def initialize(self):
        return True

    def embed(self, text, kind="passage"):
        self.calls.append((text, kind))
        return unit_vector(0)

    def get_health(self):
        return {"provider": "stub-e5", "stats": {"fallbacks": 0},
                "fallback": {"vectors": 0}, "available": True}


def runtime_with_store(store=None):
    return MemoryRuntime(
        RecordingEmbeddings(),
        postgres=store if store is not None else FakeStore(),
        dimension=DIMENSION,
    )


# ── Classification is a pure function over the seen map ──────────────────────


def test_classification_actions_are_total_and_ordered():
    seen = {SOURCE_DOC_ID: (DOC_ID, SHA)}

    first = classify_derivative_key(
        doc_id=DOC_ID, source_doc_id=SOURCE_DOC_ID, text_sha256=SHA, seen_by_source={})
    retry = classify_derivative_key(
        doc_id=DOC_ID, source_doc_id=SOURCE_DOC_ID, text_sha256=SHA, seen_by_source=seen)
    conflict = classify_derivative_key(
        doc_id=NEW_DOC_ID, source_doc_id=SOURCE_DOC_ID, text_sha256=SHA, seen_by_source=seen)
    supersede = classify_derivative_key(
        doc_id=NEW_DOC_ID, source_doc_id=SOURCE_DOC_ID, text_sha256=NEW_SHA,
        seen_by_source=seen)

    assert first.action == ACTION_INSERT
    assert first.existing_doc_id is None
    assert retry.action == ACTION_UPSERT_SAME_DOC
    assert retry.existing_doc_id == DOC_ID
    assert conflict.action == ACTION_DUPLICATE_CONTENT_CONFLICT
    assert conflict.is_duplicate is True
    assert supersede.action == ACTION_SUPERSEDE
    assert supersede.supersedes == DOC_ID
    assert supersede.existing_text_sha256 == SHA
    assert supersede.to_dict()["contract"] == DERIVATIVE_KEY_CONTRACT


def test_classification_never_mutates_the_seen_map():
    seen = {SOURCE_DOC_ID: (DOC_ID, SHA)}
    snapshot = dict(seen)

    classify_derivative_key(
        doc_id=NEW_DOC_ID, source_doc_id=SOURCE_DOC_ID, text_sha256=NEW_SHA,
        seen_by_source=seen)

    assert seen == snapshot


# ── Runtime behaviour ───────────────────────────────────────────────────────


def test_the_first_derivative_for_a_source_is_an_insert():
    store = FakeStore()
    runtime = runtime_with_store(store)

    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is True
    assert receipt["action"] == ACTION_INSERT
    assert receipt["existing_doc_id"] is None
    assert receipt["superseded_doc_id"] is None
    assert store.calls == 1
    assert runtime.health()["derivative_keys"]["sources"] == 1
    runtime.close()


def test_replaying_the_same_doc_id_is_idempotent():
    store = FakeStore()
    runtime = runtime_with_store(store)

    runtime.remember_derivative(payload())
    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is True
    assert receipt["action"] == ACTION_UPSERT_SAME_DOC
    assert list(store.rows) == [DOC_ID]
    assert store.deletes == []
    assert runtime.health()["stats"]["derivatives"] == 2
    runtime.close()


def test_identical_content_under_a_new_doc_id_is_refused():
    store = FakeStore()
    runtime = runtime_with_store(store)
    runtime.remember_derivative(payload())

    receipt = runtime.remember_derivative(payload(doc_id=NEW_DOC_ID))

    assert receipt["stored"] is False
    assert receipt["reason"] == REASON_DERIVATIVE_KEY_CONFLICT
    assert receipt["action"] == ACTION_DUPLICATE_CONTENT_CONFLICT
    assert receipt["doc_id"] == NEW_DOC_ID
    assert receipt["existing_doc_id"] == DOC_ID
    assert receipt["source_doc_id"] == SOURCE_DOC_ID
    assert receipt["contract"] == BRIDGE_CONTRACT
    # The refusal happens before any store work: one write, one row, no delete.
    assert store.calls == 1
    assert list(store.rows) == [DOC_ID]
    assert store.deletes == []
    stats = runtime.health()["stats"]
    assert stats["conflicts"] == 1
    assert stats["derivatives"] == 1
    runtime.close()


def test_a_conflict_spends_no_embedding_call():
    embeddings = RecordingEmbeddings()
    runtime = MemoryRuntime(embeddings, postgres=FakeStore(), dimension=DIMENSION)
    runtime.remember_derivative(payload())

    runtime.remember_derivative(payload(doc_id=NEW_DOC_ID))

    assert embeddings.calls == []
    runtime.close()


def test_new_content_supersedes_the_previous_row():
    store = FakeStore()
    runtime = runtime_with_store(store)
    runtime.remember_derivative(payload())

    receipt = runtime.remember_derivative(payload(doc_id=NEW_DOC_ID, text_sha256=NEW_SHA))

    assert receipt["stored"] is True
    assert receipt["action"] == ACTION_SUPERSEDE
    assert receipt["superseded_doc_id"] == DOC_ID
    assert receipt["superseded_deleted"] is True
    assert store.deletes == [DOC_ID]
    assert list(store.rows) == [NEW_DOC_ID]
    assert runtime.health()["stats"]["superseded"] == 1
    runtime.close()


def test_supersede_reports_a_failed_cleanup_without_losing_the_new_row():
    store = FakeStore(fail_delete=True)
    runtime = runtime_with_store(store)
    runtime.remember_derivative(payload())

    receipt = runtime.remember_derivative(payload(doc_id=NEW_DOC_ID, text_sha256=NEW_SHA))

    assert receipt["stored"] is True
    assert receipt["superseded_doc_id"] == DOC_ID
    assert receipt["superseded_deleted"] is False
    assert NEW_DOC_ID in store.rows
    assert runtime.health()["backend"] == "pgvector"
    runtime.close()


def test_in_memory_supersede_leaves_one_row_per_source():
    runtime = MemoryRuntime(RecordingEmbeddings(), dimension=DIMENSION)
    runtime.remember_derivative(payload())

    receipt = runtime.remember_derivative(payload(doc_id=NEW_DOC_ID, text_sha256=NEW_SHA))
    hits = runtime.recall("anything", top_k=10)

    assert receipt["superseded_deleted"] is True
    assert len(hits["results"]) == 1
    assert hits["results"][0]["doc_id"] == NEW_DOC_ID
    assert runtime.health()["backend_health"]["count"] == 1
    runtime.close()


def test_a_pgvector_write_failure_still_records_the_key_on_fallback():
    store = FakeStore(fail_on_write=True)
    runtime = runtime_with_store(store)

    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is True
    assert receipt["backend"] == "in_memory"
    assert runtime.health()["derivative_keys"]["sources"] == 1
    assert runtime.recall("anything")["results"][0]["doc_id"] == DOC_ID
    runtime.close()


# ── Recall / metadata compatibility ─────────────────────────────────────────


def test_recall_metadata_keeps_provenance_and_omits_the_text_preview():
    runtime = MemoryRuntime(RecordingEmbeddings(), dimension=DIMENSION)
    runtime.remember_derivative(payload())

    metadata = runtime.recall("anything")["results"][0]["metadata"]

    assert metadata["source_doc_id"] == SOURCE_DOC_ID
    assert metadata["text_sha256"] == SHA
    assert metadata["authority"] == "niblit-core"
    assert metadata["derived"] is True
    assert metadata["kind"] == "derivative"
    assert metadata["embedding_dim"] == DIMENSION
    assert metadata["preprocessing_version"] == "niblit.e5-prefix/1"
    assert "text" not in metadata
    runtime.close()


def test_recall_can_be_restricted_to_one_core_source():
    runtime = MemoryRuntime(RecordingEmbeddings(), dimension=DIMENSION)
    other_source = "mem-" + "9" * 24
    runtime.remember_derivative(payload())
    runtime.remember_derivative(
        payload(doc_id=NEW_DOC_ID, source_doc_id=other_source, text_sha256=NEW_SHA))

    hits = runtime.recall("anything", top_k=10, filters={"source_doc_id": SOURCE_DOC_ID})

    assert [hit["doc_id"] for hit in hits["results"]] == [DOC_ID]
    runtime.close()


# ── Bounded bookkeeping ─────────────────────────────────────────────────────


def test_the_derivative_key_map_stays_bounded(monkeypatch):
    monkeypatch.setattr(runtime_module, "MAX_DERIVATIVE_KEYS", 4)
    runtime = MemoryRuntime(RecordingEmbeddings(), postgres=FakeStore(), dimension=DIMENSION)

    for index in range(6):
        receipt = runtime.remember_derivative(
            payload(
                doc_id=f"mem-{index:024x}",
                source_doc_id=f"mem-{0x100 + index:024x}",
                text_sha256=f"{index + 1:064x}",
            )
        )
        assert receipt["stored"] is True

    keys = runtime.health()["derivative_keys"]
    assert keys["sources"] == 4
    assert keys["max"] == 4
    assert keys["contract"] == DERIVATIVE_KEY_CONTRACT
    runtime.close()


def test_health_reports_the_bounded_key_policy_by_default():
    runtime = runtime_with_store()

    keys = runtime.health()["derivative_keys"]

    assert keys["max"] == MAX_DERIVATIVE_KEYS
    assert keys["sources"] == 0
    runtime.close()
