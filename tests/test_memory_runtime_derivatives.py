"""Bridge -> MemoryRuntime wiring: Core derivative rows land without re-embedding.

Cloud stores derivative vectors only (``docs/MEMORY_OWNERSHIP.md``), so a
Core-authored proposal carries its own 384-d e5 vector and provenance. These
tests pin the wiring, not the bridge's validation rules (covered by
``test_native_memory_bridge.py``): an accepted row reaches the active backend
unchanged, a refused row never reaches a backend at all, and no embedding call
is spent on either path. No PostgreSQL connection is opened.
"""

from __future__ import annotations

import pytest

from app.cognitive_gateway.memory_runtime import MemoryRuntime
from app.cognitive_gateway.pgvector_store import PGVectorUnavailable
from app.inference.native_memory_bridge import CONTRACT as BRIDGE_CONTRACT

DOC_ID = "mem-" + "a" * 24
SOURCE_DOC_ID = "mem-" + "b" * 24
DIMENSION = 384


def unit_vector(index: int = 0, *, dimension: int = DIMENSION):
    values = [0.0] * dimension
    values[index % dimension] = 1.0
    return values


def embedding(**overrides):
    base = {
        "model": "intfloat/multilingual-e5-small",
        "dim": DIMENSION,
        "preprocessing_version": "niblit.e5-prefix/1",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "fallback": True,
    }
    base.update(overrides)
    return base


def payload(**overrides):
    base = {
        "contract": "niblit.memory-proposal/1",
        "doc_id": DOC_ID,
        "authority": "niblit-core",
        "derived": True,
        "source_doc_id": SOURCE_DOC_ID,
        "text_sha256": "c" * 64,
        "domain": "memory",
        "score": 0.5,
        "vector": unit_vector(0),
        "vector_norm": 1.0,
        "embedding": embedding(),
    }
    base.update(overrides)
    return base


class FakeStore:
    """pgvector-compatible fake that records calls instead of connecting."""

    def __init__(self, *, accept: bool = True, fail_on_write: bool = False):
        self.rows = {}
        self.calls = 0
        self.accept = accept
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
        if DOC_ID not in self.rows:
            return []
        return [{"id": 1, "doc_id": DOC_ID, "metadata": self.rows[DOC_ID][1],
                 "similarity": 0.93}]

    def delete(self, doc_id=None):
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


# ── Accepted rows ─────────────────────────────────────────────────────────────


def test_derivative_row_reaches_pgvector_without_re_embedding():
    store = FakeStore()
    embeddings = RecordingEmbeddings()
    runtime = MemoryRuntime(embeddings, postgres=store, dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is True
    assert receipt["backend"] == "pgvector"
    assert receipt["contract"] == BRIDGE_CONTRACT
    assert receipt["memory_id"] == DOC_ID
    assert receipt["source_doc_id"] == SOURCE_DOC_ID
    assert receipt["dimension"] == DIMENSION
    assert receipt["fallback"] is True
    assert embeddings.calls == []
    vector, metadata = store.rows[DOC_ID]
    assert vector == unit_vector(0)
    assert metadata["authority"] == "niblit-core"
    assert metadata["derived"] is True
    assert metadata["source_doc_id"] == SOURCE_DOC_ID
    assert metadata["text_sha256"] == "c" * 64
    assert metadata["preprocessing_version"] == "niblit.e5-prefix/1"
    assert metadata["embedding_dim"] == DIMENSION
    assert metadata["memory_id"] == DOC_ID
    assert metadata["kind"] == "derivative"
    runtime.close()


def test_derivative_row_round_trips_through_the_in_memory_backend():
    embeddings = RecordingEmbeddings()
    runtime = MemoryRuntime(embeddings, dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload())
    hits = runtime.recall("anything", top_k=3)

    assert receipt["stored"] is True
    assert receipt["backend"] == "in_memory"
    assert hits["backend"] == "in_memory"
    assert hits["results"][0]["doc_id"] == DOC_ID
    assert hits["results"][0]["metadata"]["derived"] is True
    runtime.close()


def test_derivative_rows_are_counted_separately_from_embedded_writes():
    store = FakeStore()
    runtime = MemoryRuntime(RecordingEmbeddings(), postgres=store, dimension=DIMENSION)

    runtime.remember_derivative(payload())

    stats = runtime.health()["stats"]
    assert stats["derivatives"] == 1
    assert stats["written"] == 0
    runtime.close()


def test_store_refusal_is_reported_not_swallowed():
    store = FakeStore(accept=False)
    runtime = MemoryRuntime(RecordingEmbeddings(), postgres=store, dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is False
    assert receipt["reason"] == "vector_rejected"
    assert runtime.health()["stats"]["derivatives"] == 0
    runtime.close()


def test_a_pgvector_write_failure_falls_back_to_memory():
    store = FakeStore(fail_on_write=True)
    runtime = MemoryRuntime(RecordingEmbeddings(), postgres=store, dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload())

    assert receipt["stored"] is True
    assert receipt["backend"] == "in_memory"
    assert runtime.health()["backend"] == "in_memory"
    assert runtime.recall("anything")["results"][0]["doc_id"] == DOC_ID
    runtime.close()


# ── Refusals happen before any backend work ───────────────────────────────────


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"authority": "niblit-cloud"}, "authority_not_niblit_core"),
        ({"derived": False}, "authoritative_proposal_not_accepted"),
        ({"doc_id": "not-a-memory-id"}, "invalid_doc_id"),
        ({"source_doc_id": ""}, "missing_source_doc_id"),
        ({"source_doc_id": "core-42"}, "invalid_source_doc_id"),
        ({"text_sha256": "not-a-digest"}, "invalid_text_sha256"),
        ({"vector": unit_vector(0, dimension=383)}, "vector_dimension_mismatch"),
        ({"vector": [0.5] * DIMENSION}, "vector_not_normalised"),
        ({"vector_norm": 2.0}, "vector_norm_invalid"),
        ({"score": 1.5}, "score_out_of_range"),
        ({"embedding": embedding(model="other/model")}, "embedding_model_mismatch"),
        ({"embedding": embedding(dim=512)}, "embedding_dim_mismatch"),
        ({"embedding": embedding(preprocessing_version="other/1")},
         "embedding_preprocessing_mismatch"),
    ],
)
def test_invalid_proposals_never_reach_the_store(overrides, reason):
    store = FakeStore()
    runtime = MemoryRuntime(RecordingEmbeddings(), postgres=store, dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload(**overrides))

    assert receipt["stored"] is False
    assert receipt["reason"] == reason
    assert receipt["contract"] == BRIDGE_CONTRACT
    assert store.calls == 0
    assert store.rows == {}
    assert runtime.health()["backend"] == "uninitialised"
    assert runtime.health()["stats"]["derivatives"] == 0
    runtime.close()


def test_non_finite_vector_is_refused():
    vector = unit_vector(0)
    vector[1] = float("nan")
    runtime = MemoryRuntime(RecordingEmbeddings(), dimension=DIMENSION)

    receipt = runtime.remember_derivative(payload(vector=vector, vector_norm=None))

    assert receipt["stored"] is False
    assert receipt["reason"] == "vector_not_finite"
    runtime.close()
