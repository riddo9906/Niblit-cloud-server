from __future__ import annotations

from app.cognitive_gateway.memory_runtime import MemoryRuntime


class ReadyEmbeddings:
    allow_fallback = False

    def initialize(self):
        return True

    def get_health(self):
        return {"available": True, "provider": "test-e5", "stats": {"fallbacks": 0}}

    def embed(self, text, *, kind="passage"):
        return [0.0, 0.0, 0.0, 0.0]


class BrokenPostgres:
    def initialize(self):
        raise RuntimeError("postgres://user:secret@host/db")

    def close(self):
        return None


def test_missing_pgvector_configuration_is_explicitly_degraded():
    runtime = MemoryRuntime(ReadyEmbeddings(), postgres=None, dimension=4)
    try:
        health = runtime.initialize()
        assert health["status"] == "degraded"
        assert health["backend"] == "in_memory"
        assert health["backend_error"] == "pgvector_not_configured"
        assert health["backend_health"]["status"] == "degraded"
        assert health["backend_health"]["reason"] == "pgvector_not_configured"
        receipt = runtime.remember("bounded memory probe")
        assert receipt["stored"] is True
        assert receipt["backend"] == "in_memory"
        assert receipt["fallback_reason"] == "pgvector_not_configured"
    finally:
        runtime.close()


def test_pgvector_initialization_error_is_sanitized():
    runtime = MemoryRuntime(ReadyEmbeddings(), postgres=BrokenPostgres(), dimension=4)
    try:
        health = runtime.initialize()
        rendered = repr(health)
        assert health["status"] == "degraded"
        assert health["backend_error"] == "pgvector_initialization_failed"
        assert "secret" not in rendered
        assert "postgres://" not in rendered
    finally:
        runtime.close()
