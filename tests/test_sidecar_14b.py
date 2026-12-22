"""Do not substitute the 3B backend when the user selected 14B."""
import pytest
from fastapi import HTTPException
from app.main import ModelManager
from app.sidecar_gguf import Sidecar14BEngine, sidecar_base, sidecar_ready


def test_14b_uses_existing_sidecar_not_duplicate_model_load(monkeypatch):
    monkeypatch.setattr("app.sidecar_gguf.sidecar_ready", lambda: True)
    manager=ModelManager({"qwen2.5-coder-3b":"small.gguf",
                          "qwen2.5-coder-14b":"large.gguf"}, "qwen2.5-coder-3b")
    assert manager._engine_type("qwen2.5-coder-14b") is Sidecar14BEngine
    assert manager._engine_type("qwen2.5-coder-3b") is not Sidecar14BEngine
    assert manager.resolve_model_id("large-coder",None)=="qwen2.5-coder-14b"
    assert any(m["id"]=="qwen2.5-coder-14b" for m in manager.list_models())
    assert manager.get_active_model_id()=="qwen2.5-coder-3b"


def test_unavailable_14b_does_not_claim_readiness_or_fallback(monkeypatch):
    monkeypatch.setattr("app.sidecar_gguf.sidecar_ready", lambda: False)
    manager=ModelManager({"qwen2.5-coder-3b":"small.gguf",
                          "qwen2.5-coder-14b":"large.gguf"}, "qwen2.5-coder-3b")
    assert [x["id"] for x in manager.list_models()]==["qwen2.5-coder-3b"]
    with pytest.raises(HTTPException) as exc:
        manager.resolve_model_id("qwen2.5-coder-14b",None)
    assert exc.value.status_code==503


def test_unknown_model_message_lists_only_available_models(monkeypatch):
    monkeypatch.setattr("app.sidecar_gguf.sidecar_ready", lambda: False)
    manager=ModelManager({"qwen2.5-coder-3b":"small.gguf",
                          "qwen2.5-coder-14b":"large.gguf"}, "qwen2.5-coder-3b")
    with pytest.raises(HTTPException) as exc:
        manager.resolve_model_id("not-a-model",None)
    assert exc.value.status_code==404
    assert "Available models: qwen2.5-coder-3b" in exc.value.detail
    assert "qwen2.5-coder-14b" not in exc.value.detail


def test_unknown_model_message_lists_14b_when_sidecar_is_ready(monkeypatch):
    monkeypatch.setattr("app.sidecar_gguf.sidecar_ready", lambda: True)
    manager=ModelManager({"qwen2.5-coder-3b":"small.gguf",
                          "qwen2.5-coder-14b":"large.gguf"}, "qwen2.5-coder-3b")
    with pytest.raises(HTTPException) as exc:
        manager.resolve_model_id("not-a-model",None)
    assert exc.value.status_code==404
    assert "qwen2.5-coder-14b" in exc.value.detail


def test_sidecar_url_rejects_network_addresses(monkeypatch):
    for url in ("http://0.0.0.0:8967", "https://127.0.0.1:8967",
                "http://evil.example:8967", "http://127.0.0.1:5200",
                "http://127.0.0.1:8967/something"):
        monkeypatch.setenv("NIBLIT_14B_SIDECAR_URL",url)
        with pytest.raises(ValueError):
            sidecar_base()


def test_sidecar_14b_actual_model_file_is_present():
    import os
    assert os.path.isfile(r"D:\Models\qwen2.5-coder-14b-instruct-q4_k_m.gguf")
