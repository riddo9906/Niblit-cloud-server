import sys
from types import ModuleType, SimpleNamespace

from fastapi.testclient import TestClient

from app.config import CloudConfig
from app.main import create_app


def install_fake_memory_module(monkeypatch, runtime, reset=lambda: None):
    module = ModuleType("app.cognitive_gateway.memory_runtime")
    module.requested_configs = []

    def get_runtime(*args, **kwargs):
        module.requested_configs.append(kwargs.get("config"))
        return runtime

    module.get_memory_runtime = get_runtime
    module.reset_memory_runtime = reset
    monkeypatch.setitem(sys.modules, "app.cognitive_gateway.memory_runtime", module)
    return module


class FakePool:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakePGVectorStore:
    def __init__(self):
        self._pool = FakePool()

    def get_health(self):
        return {"status": "healthy", "storage": "postgresql+pgvector"}

    def close(self):
        self._pool.close()


class FakeMemoryRuntime:
    def __init__(self, *, fail=False, postgres=None):
        self.initialize_calls = 0
        self.fail = fail
        self._postgres = postgres
        self._health = {
            "status": "ok",
            "backend": "pgvector" if postgres is not None else "in_memory",
            "dimension": 384,
            "backend_health": {"status": "healthy"},
            "embeddings": {"available": True},
        }

    def initialize(self):
        self.initialize_calls += 1
        if self.fail:
            raise RuntimeError("controlled memory startup failure")
        return self._health

    def health(self):
        if self._postgres is not None:
            self._health["backend_health"] = self._postgres.get_health()
        return self._health


def test_supervised_lifespan_initializes_shared_memory_runtime(monkeypatch):
    store = FakePGVectorStore()
    runtime = FakeMemoryRuntime(postgres=store)
    reset_calls = []

    def reset():
        reset_calls.append(True)
        store.close()

    monkeypatch.delenv("NIBLIT_EMBEDDINGS_DISABLED", raising=False)
    memory_module = install_fake_memory_module(monkeypatch, runtime, reset)

    app = create_app()
    with TestClient(app):
        assert memory_module.requested_configs == [app.state.cloud_config]
        assert app.state.memory_runtime is runtime
        assert app.state.vector_store is runtime._postgres
        assert app.state.memory_runtime_status == "ready"
        assert app.state.memory_runtime_health["backend"] == "pgvector"
        assert runtime.initialize_calls == 1
        assert store._pool.closed is False

    assert reset_calls == [True]
    assert store._pool.closed is True


def test_supervised_lifespan_marks_non_pgvector_backend_degraded(monkeypatch):
    runtime = FakeMemoryRuntime()
    runtime.initialize = lambda: {
        "status": "degraded",
        "backend": "in_memory",
        "dimension": 384,
        "backend_health": {"status": "ok"},
        "embeddings": {"available": True},
    }
    monkeypatch.delenv("NIBLIT_EMBEDDINGS_DISABLED", raising=False)
    install_fake_memory_module(monkeypatch, runtime)

    app = create_app()
    with TestClient(app):
        assert app.state.memory_runtime_status == "degraded"


def test_supervised_lifespan_respects_explicit_embeddings_disable(monkeypatch):
    monkeypatch.setenv("NIBLIT_EMBEDDINGS_DISABLED", "true")

    app = create_app()
    with TestClient(app):
        assert app.state.memory_runtime_status == "disabled"
        assert app.state.memory_runtime is None
        assert app.state.vector_store is None
        assert app.state.memory_runtime_health["reason"] == "embeddings_disabled_by_configuration"


def test_supervised_lifespan_cleans_up_after_initialization_failure(monkeypatch):
    runtime = FakeMemoryRuntime(fail=True)
    reset_calls = []
    monkeypatch.delenv("NIBLIT_EMBEDDINGS_DISABLED", raising=False)
    install_fake_memory_module(monkeypatch, runtime, lambda: reset_calls.append(True))

    app = create_app()
    try:
        with TestClient(app):
            raise AssertionError("startup failure should abort lifespan entry")
    except RuntimeError as exc:
        assert "controlled memory startup failure" in str(exc)

    assert reset_calls == [True]



def test_health_endpoint_exposes_supervised_pgvector_contract(monkeypatch):
    store = FakePGVectorStore()
    runtime = FakeMemoryRuntime(postgres=store)
    monkeypatch.delenv("NIBLIT_EMBEDDINGS_DISABLED", raising=False)
    install_fake_memory_module(monkeypatch, runtime)

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code in (200, 503)
        memory = response.json()["memory_runtime"]
        assert memory["status"] == "ready"
        assert memory["startup_mode"] == "supervised_lifespan"
        assert memory["initialized"] is True
        assert memory["initialized_at_utc"]
        assert memory["backend_selected"] == "pgvector"
        assert memory["pgvector_configured"] is True
        assert memory["pgvector_reachable"] is True
        assert memory["pool_open"] is True
        assert response.json()["pgbouncer_pool_open"] is True
        assert app.state.vector_store is runtime._postgres
        assert memory["fallback_reason"] is None


def test_cloud_config_requires_explicit_pgvector_dsn_and_redacts_summary():
    default_config = CloudConfig.from_dict({})
    assert default_config.pg_dsn == ""
    assert "pg_dsn" not in default_config.summary()

    configured = CloudConfig.from_dict({
        "NIBLIT_PGVECTOR_DSN": "postgresql://pg.example.test/niblit"
    })
    assert configured.pg_dsn == "postgresql://pg.example.test/niblit"
    assert configured.pg_dsn not in repr(configured.summary())


def test_memory_runtime_uses_only_explicit_cloud_config_dsn(monkeypatch):
    from app.cognitive_gateway import memory_runtime as memory_module

    captured = {}

    class StoreCapture:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(memory_module, "PGVectorStore", StoreCapture)
    monkeypatch.delenv("NIBLIT_PGVECTOR_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("NIBLIT_VECTOR_STORE_DISABLED", raising=False)

    runtime = memory_module.MemoryRuntime.from_environment(
        embeddings=object(),
        config=SimpleNamespace(pg_dsn="postgresql://pg.example.test/niblit"),
    )

    assert runtime._postgres is not None
    assert captured["dsn"] == "postgresql://pg.example.test/niblit"


def test_health_endpoint_reports_disabled_memory_without_claiming_pgvector(monkeypatch):
    monkeypatch.setenv("NIBLIT_EMBEDDINGS_DISABLED", "true")

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code in (200, 503)
        memory = response.json()["memory_runtime"]
        assert memory["status"] == "disabled"
        assert memory["initialized"] is False
        assert memory["backend_selected"] == "disabled"
        assert memory["pgvector_configured"] is False
        assert memory["pgvector_reachable"] is False
        assert memory["fallback_reason"] == "embeddings_disabled_by_configuration"
