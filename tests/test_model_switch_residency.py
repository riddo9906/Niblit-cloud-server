"""Regression tests for the Cloud model-switch freeze.

Root cause (2026-12-22 live test): ModelManager.chat() built a cold engine
while holding self._lock. Building a llama-server engine blocks until the
model is loaded, so /health and every model lookup hung for the whole load.
A second model loaded next to the resident one also stalled in Vulkan
warmup until the ready timeout, because one 8 GB card cannot hold both.
"""
import threading
import time

from app import main as app_main
from app.inference import llama_server as llama_mod


class _BlockingEngine:
    started = threading.Event()
    release = threading.Event()

    def __init__(self, model_path, n_ctx, n_threads, runtime_options=None, model_id=None):
        type(self).started.set()
        assert type(self).release.wait(10), "test never released the engine load"
        self.model_id = model_id

    def chat(self, messages, temperature, max_tokens, **kwargs):
        return app_main.ModelEngineResult(
            text="OK", finish_reason="stop", usage={"completion_tokens": 1}
        )

    def close(self):
        pass


def test_model_lookup_stays_responsive_during_cold_load(monkeypatch):
    _BlockingEngine.started.clear()
    _BlockingEngine.release.clear()
    mgr = app_main.ModelManager({"slow-model": "fake.gguf"}, "slow-model")
    monkeypatch.setattr(mgr, "_engine_type", lambda mid: _BlockingEngine)

    result: dict = {}

    def run():
        result["out"] = mgr.chat(
            model_id="slow-model",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=8,
        )

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert _BlockingEngine.started.wait(5), "engine load never started"

    # While the engine is loading, health/model lookups must answer at once.
    ticker_box: dict = {}
    ticker = threading.Thread(
        target=lambda: ticker_box.setdefault("info", mgr.get_default_model_info()),
        daemon=True,
    )
    ticker.start()
    ticker.join(timeout=2)
    assert not ticker.is_alive(), "model lookup blocked while a cold engine was loading"
    assert ticker_box["info"]["model_id"] == "slow-model"

    _BlockingEngine.release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert result["out"].text == "OK"


def test_concurrent_cold_requests_start_one_engine(monkeypatch):
    created: list = []
    release = threading.Event()

    class _Engine:
        def __init__(self, model_path, n_ctx, n_threads, runtime_options=None, model_id=None):
            release.wait(5)
            created.append(model_id)

        def chat(self, messages, temperature, max_tokens, **kwargs):
            return app_main.ModelEngineResult(
                text="OK", finish_reason="stop", usage={"completion_tokens": 1}
            )

    mgr = app_main.ModelManager({"m": "fake.gguf"}, "m")
    monkeypatch.setattr(mgr, "_engine_type", lambda mid: _Engine)

    def call():
        mgr.chat(model_id="m", messages=[{"role": "user", "content": "hi"}],
                 temperature=0.0, max_tokens=8)

    threads = [threading.Thread(target=call, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.3)
    release.set()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    assert created == ["m"], f"expected one engine load, got {created}"


def test_loading_second_model_stops_resident_llama_server(monkeypatch):
    closed: list = []

    class _FakeLlamaServerEngine:
        def __init__(self, tag):
            self.tag = tag

        def close(self):
            closed.append(self.tag)

    monkeypatch.setattr(llama_mod, "LlamaServerEngine", _FakeLlamaServerEngine)

    class _NewEngine:
        def __init__(self, model_path, n_ctx, n_threads, runtime_options=None, model_id=None):
            self.model_id = model_id

        def chat(self, messages, temperature, max_tokens, **kwargs):
            return app_main.ModelEngineResult(
                text="OK", finish_reason="stop", usage={"completion_tokens": 1}
            )

    mgr = app_main.ModelManager({"model-a": "a.gguf", "model-b": "b.gguf"}, "model-a")
    mgr._engines["model-a"] = _FakeLlamaServerEngine("model-a")
    monkeypatch.setattr(mgr, "_engine_type", lambda mid: _NewEngine)

    mgr.chat(model_id="model-b", messages=[{"role": "user", "content": "hi"}],
             temperature=0.0, max_tokens=8)

    assert closed == ["model-a"], "resident llama-server was not stopped before loading the next model"
    assert "model-a" not in mgr._engines
    assert "model-b" in mgr._engines
