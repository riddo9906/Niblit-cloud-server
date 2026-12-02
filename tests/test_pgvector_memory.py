"""Tests for the pgvector store, e5 adapter and memory runtime.

No PostgreSQL and no transformer weights are required: the store is driven by
an injected connection factory and the embedder by a stubbed inference service.
"""

from __future__ import annotations

import math

import pytest

from app.cognitive_gateway.embeddings import (
    EmbeddingService,
    EmbeddingUnavailable,
    _fallback_vector,
)
from app.cognitive_gateway.memory_runtime import MemoryRuntime
from app.cognitive_gateway.pgvector_store import PGVectorStore, PGVectorUnavailable


class FakeCursor:
    def __init__(self, log, rows=None):
        self.log = log
        self.rows = rows or []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.log.append((" ".join(sql.split()), params))
        if "COUNT(*)" in sql:
            self.rows = [(3,)]
            self.rowcount = 1
        elif "RETURNING id" in sql:
            self.rows = [(11,)]
            self.rowcount = 1
        elif sql.strip().startswith("SELECT id, doc_id"):
            self.rows = [(11, "doc-1", {"memory_id": "doc-1"}, 0.91)]
            self.rowcount = 1

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakeConnection:
    def __init__(self, log):
        self.log = log
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return FakeCursor(self.log)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        pass


def make_store(log, **kwargs):
    return PGVectorStore(
        dimension=3,
        connection_factory=lambda: FakeConnection(log),
        **kwargs,
    )


def test_initialize_creates_extension_table_and_hnsw_index():
    log = []
    store = make_store(log)
    store.initialize()
    sql = " ".join(text for text, _ in log)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS niblit_vectors" in sql
    assert "vector(3)" in sql
    assert "USING hnsw (vector vector_cosine_ops)" in sql
    assert store._active_index == "hnsw"
    store.close()


def test_ivfflat_is_used_when_hnsw_is_rejected():
    log = []

    class RejectHnsw(FakeConnection):
        def cursor(self):
            cursor = FakeCursor(log)

            def execute(sql, params=None):
                if "USING hnsw" in sql:
                    raise RuntimeError("hnsw unsupported")
                FakeCursor.execute(cursor, sql, params)

            cursor.execute = execute
            return cursor

    store = PGVectorStore(dimension=3, connection_factory=lambda: RejectHnsw(log))
    store.initialize()
    sql = " ".join(text for text, _ in log)
    assert "USING ivfflat" in sql
    assert store._active_index == "ivfflat"
    store.close()


def test_dimension_mismatch_is_refused_without_touching_the_database():
    log = []
    store = make_store(log)
    assert store.upsert([0.1, 0.2], {"a": 1}) is None
    assert store.search([0.1, 0.2]) == []
    assert log == []
    store.close()


def test_upsert_uses_stable_doc_id_conflict_and_search_maps_similarity():
    log = []
    store = make_store(log)
    row_id = store.upsert([0.1, 0.2, 0.3], {"memory_id": "doc-1"}, doc_id="doc-1")
    assert row_id == 11
    insert_sql = next(text for text, _ in log if "INSERT INTO niblit_vectors" in text)
    assert "ON CONFLICT (doc_id) DO UPDATE" in insert_sql
    hits = store.search([0.1, 0.2, 0.3], top_k=5, min_similarity=0.5)
    assert hits == [{"id": 11, "doc_id": "doc-1",
                     "metadata": {"memory_id": "doc-1"}, "similarity": 0.91}]
    assert store.search([0.1, 0.2, 0.3], min_similarity=0.99) == []
    store.close()


def test_health_is_truthful_when_postgres_is_unreachable():
    def broken():
        raise PGVectorUnavailable("connection_failed", "refused")

    store = PGVectorStore(dimension=384, connection_factory=broken)
    health = store.get_health(use_cache=False)
    assert health["status"] == "unhealthy"
    assert "refused" in health["error"]
    assert "password" not in str(health).lower()
    store.close()


def test_delete_requires_an_explicit_target():
    store = make_store([])
    with pytest.raises(ValueError):
        store.delete()
    store.close()


def test_fallback_embedding_is_deterministic_and_normalised():
    first = _fallback_vector("risk adjusted momentum", 384)
    second = _fallback_vector("risk adjusted momentum", 384)
    assert first == second
    assert len(first) == 384
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-9)
    assert first != _fallback_vector("different text", 384)


def test_adapter_raises_when_model_is_unavailable_and_fallback_is_off(monkeypatch):
    import app.inference.embeddings as inference

    def unavailable():
        raise ImportError("sentence_transformers is not installed")

    monkeypatch.setattr(inference, "get_embedding_service", unavailable)
    service = EmbeddingService(allow_fallback=False)
    assert service.initialize() is False
    with pytest.raises(EmbeddingUnavailable):
        service.embed("hello")


def test_adapter_fallback_is_marked_and_never_zero(monkeypatch):
    import app.inference.embeddings as inference

    def unavailable():
        raise ImportError("sentence_transformers is not installed")

    monkeypatch.setattr(inference, "get_embedding_service", unavailable)
    service = EmbeddingService(allow_fallback=True)
    vectors = service.embed_batch(["alpha", "beta"], kind="query")
    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)
    assert all(any(value != 0.0 for value in vector) for vector in vectors)
    health = service.get_health()
    assert health["available"] is False
    assert health["fallback"]["vectors"] == 2


class HealthyPostgres:
    def __init__(self):
        self.rows = {}

    def initialize(self):
        return None

    def get_health(self, **kwargs):
        return {"status": "healthy", "storage": "postgresql+pgvector", "row_count": len(self.rows)}

    def upsert(self, vector, metadata, doc_id=None):
        self.rows[doc_id] = (vector, metadata)
        return len(self.rows)

    def search(self, vector, top_k=10, min_similarity=None, filters=None):
        return [{"id": 1, "doc_id": "doc-1", "metadata": self.rows["doc-1"][1],
                 "similarity": 0.88}]

    def delete(self, doc_id=None):
        return self.rows.pop(doc_id, None) is not None

    def close(self):
        pass


class BrokenPostgres(HealthyPostgres):
    def initialize(self):
        raise PGVectorUnavailable("connection_failed", "postgres is down")


class StubEmbeddings:
    allow_fallback = True

    def __init__(self):
        self.calls = []
        self._stats = {"fallbacks": 0}

    def initialize(self):
        return True

    def embed(self, text, kind="passage"):
        self.calls.append((text, kind))
        return [0.1, 0.2, 0.3]

    def get_health(self):
        return {"provider": "stub-e5", "stats": dict(self._stats),
                "fallback": {"vectors": 0}, "available": True}


def test_memory_runtime_uses_pgvector_when_healthy():
    store = HealthyPostgres()
    runtime = MemoryRuntime(StubEmbeddings(), postgres=store, dimension=3)
    health = runtime.initialize()
    assert health["backend"] == "pgvector"
    receipt = runtime.remember("momentum signal", {"symbol": "EURUSD"}, memory_id="doc-1")
    assert receipt["stored"] is True and receipt["backend"] == "pgvector"
    metadata = store.rows["doc-1"][1]
    assert metadata["authority"] == "niblit-core" and metadata["derived"] is True
    assert metadata["symbol"] == "EURUSD"
    hits = runtime.recall("momentum", top_k=3)
    assert hits["backend"] == "pgvector" and hits["results"][0]["similarity"] == 0.88
    runtime.close()


def test_memory_runtime_falls_back_to_in_memory_when_postgres_is_down():
    runtime = MemoryRuntime(StubEmbeddings(), postgres=BrokenPostgres(), dimension=3)
    health = runtime.initialize()
    assert health["backend"] == "in_memory"
    assert "connection_failed" in (health["backend_error"] or "")
    receipt = runtime.remember("range breakout", {"symbol": "GBPUSD"}, memory_id="m-2")
    assert receipt["stored"] is True and receipt["backend"] == "in_memory"
    hits = runtime.recall("breakout", top_k=3)
    assert hits["backend"] == "in_memory"
    assert hits["results"][0]["doc_id"] == "m-2"
    runtime.close()


def test_memory_runtime_refuses_to_store_without_an_embedder(monkeypatch):
    import app.inference.embeddings as inference

    def unavailable():
        raise ImportError("no model")

    monkeypatch.setattr(inference, "get_embedding_service", unavailable)
    embedder = EmbeddingService(allow_fallback=False)
    runtime = MemoryRuntime(embedder)
    runtime.initialize()
    receipt = runtime.remember("cannot index this")
    assert receipt["stored"] is False
    assert receipt["reason"] == "embedding_model_unavailable"
    assert runtime.recall("anything")["results"] == []
    runtime.close()


class RecordingMemory:
    def __init__(self):
        self.written = []
        self.queries = []

    def remember(self, text, metadata=None, *, memory_id=None, kind="passage"):
        self.written.append({"text": text, "metadata": metadata, "memory_id": memory_id,
                             "kind": kind})
        return {"stored": True, "backend": "in_memory", "memory_id": memory_id}

    def recall(self, query, top_k=5, **kwargs):
        self.queries.append({"query": query, "top_k": top_k, **kwargs})
        return {"results": [{"doc_id": "market:EURUSD:1", "similarity": 0.9}],
                "backend": "in_memory"}


def test_market_intelligence_indexes_and_recalls_states():
    from app.trading.market_intelligence import MarketIntelligenceEngine
    from app.trading.models import MarketState

    memory = RecordingMemory()
    engine = MarketIntelligenceEngine()
    engine.attach_memory(memory)
    state = MarketState(symbol="EURUSD", regime="Trending", trend="bullish",
                        momentum="positive", volatility="medium",
                        market_bias="long", confidence=0.8, timestamp=1000.25)
    engine._store_state(state)
    assert len(memory.written) == 1
    entry = memory.written[0]
    assert "EURUSD regime=Trending" in entry["text"]
    assert entry["metadata"]["source"] == "cloud.market_intelligence"
    assert entry["metadata"]["symbol"] == "EURUSD"
    assert entry["memory_id"] == "market:EURUSD:1000250"

    result = engine.recall_similar("EURUSD", limit=3)
    assert result["results"][0]["similarity"] == 0.9
    assert memory.queries[0]["filters"] == {"symbol": "EURUSD"}
    assert engine.status()["memory_attached"] is True


def test_market_intelligence_without_memory_still_analyzes():
    from app.trading.market_intelligence import MarketIntelligenceEngine
    from app.trading.models import MarketState

    engine = MarketIntelligenceEngine()
    engine._store_state(MarketState(symbol="GBPUSD"))
    assert engine.recall_similar("GBPUSD")["reason"] == "memory_not_attached"
    assert engine.get_latest_state("GBPUSD") is not None
