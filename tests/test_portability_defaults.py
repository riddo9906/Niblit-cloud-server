"""Portable defaults: loopback Cloud, real Ollama port, repo-relative paths."""

from __future__ import annotations

from pathlib import Path

from app import local_models
from app.config import CloudConfig, default_onnx_model_dir
from app.providers.llamacpp_provider import LlamaCppProvider
from app.providers.ollama_provider import OllamaProvider
from app.trading.governed_ledger import DurableGovernedLedger


def test_cloud_config_defaults_use_loopback_8791_and_ollama_11435():
    cfg = CloudConfig.from_dict({})
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8791
    assert cfg.ollama_base_url == "http://127.0.0.1:11435"
    assert cfg.qwen_port == 8081


def test_cloud_config_env_overrides_are_preserved():
    cfg = CloudConfig.from_dict({
        "NIBLIT_CLOUD_BIND_HOST": "0.0.0.0",
        "NIBLIT_PORT": "9000",
        "OLLAMA_BASE_URL": "http://127.0.0.1:1234",
        "NIBLIT_QWEN_PORT": "9090",
    })
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9000
    assert cfg.ollama_base_url == "http://127.0.0.1:1234"
    assert cfg.qwen_port == 9090


def test_provider_defaults_do_not_point_at_docker_model_runner(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LLAMA_CPP_SERVER_URL", raising=False)
    assert OllamaProvider().base_url == "http://127.0.0.1:11435"
    assert LlamaCppProvider().base_url == "http://127.0.0.1:8766"


def test_model_and_onnx_defaults_resolve_without_a_fixed_drive(monkeypatch, tmp_path):
    monkeypatch.delenv("NIBLIT_GGUF_MODEL_DIR", raising=False)
    monkeypatch.delenv("NIBLIT_ONNX_MODEL_DIR", raising=False)
    monkeypatch.delenv("NIBLIT_ONNX_EMBED_DIR", raising=False)
    monkeypatch.delenv("NIBLIT_EMBEDDING_MODEL_DIR", raising=False)
    assert local_models.gguf_model_dir() == local_models.DEFAULT_GGUF_DIR
    assert Path(local_models.DEFAULT_GGUF_DIR).is_absolute()
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    assert local_models.gguf_model_dir() == str(tmp_path)
    assert Path(default_onnx_model_dir()) == tmp_path / "onnx" / "e5-small"


def test_governed_ledger_accepts_any_explicit_path(tmp_path):
    ledger = DurableGovernedLedger(tmp_path / "ledger.sqlite3")
    try:
        ledger.append_audit({"actor": "test", "action": "x", "result": "ok"})
        assert ledger.verify_audit_chain()["valid"] is True
    finally:
        ledger.close()
