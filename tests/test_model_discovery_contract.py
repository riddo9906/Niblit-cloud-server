"""Fail-closed contracts for local GGUF and Ollama model discovery.

Companion to ``test_local_models.py``: that file proves the three required
models are found when present, this one pins what happens when they are not.
Every test uses ``tmp_path`` (or a patched transport) so no real model
directory, daemon or live runtime state is read or written.
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from app.local_models import (
    CONTEXT_MODEL_ID,
    DEFAULT_GGUF_DIR,
    GEMMA3_4B_MODEL_ID,
    LARGE_CODER_MODEL_ID,
    PRIMARY_MODEL_ID,
    QWEN25_7B_MODEL_ID,
    QWEN3_1_7B_MODEL_ID,
    QWEN3_4B_MODEL_ID,
    SUMMARIZER_MODEL_ID,
    discover_local_models,
    gguf_model_dir,
    resolve_alias,
)
from app.model_registry import _discover_ollama_models

REQUIRED = {
    "qwen2.5-coder-3b-instruct-q4_k_m.gguf": PRIMARY_MODEL_ID,
    "llama-3.2-1b-instruct-q4_k_m.gguf": SUMMARIZER_MODEL_ID,
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": CONTEXT_MODEL_ID,
}


# ── Authoritative directory selection ─────────────────────────────────────────


def test_env_override_is_authoritative(tmp_path, monkeypatch):
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    assert gguf_model_dir() == str(tmp_path)


def test_unset_env_falls_back_to_declared_default(monkeypatch):
    monkeypatch.delenv("NIBLIT_GGUF_MODEL_DIR", raising=False)
    assert gguf_model_dir() == DEFAULT_GGUF_DIR


# ── Missing artifacts are reported, never fabricated ──────────────────────────


def test_missing_directory_yields_empty_registry(tmp_path):
    missing = tmp_path / "no-such-models-dir"
    assert discover_local_models(directory=str(missing)) == {}


def test_empty_directory_yields_empty_registry(tmp_path):
    assert discover_local_models(directory=str(tmp_path)) == {}


def test_partial_catalogue_reports_only_present_models(tmp_path):
    (tmp_path / "qwen2.5-coder-3b-instruct-q4_k_m.gguf").write_bytes(b"weights")
    specs = discover_local_models(directory=str(tmp_path))
    assert set(specs) == {PRIMARY_MODEL_ID}
    assert SUMMARIZER_MODEL_ID not in specs
    assert CONTEXT_MODEL_ID not in specs


# ── Real catalogue from D:/models ─────────────────────────────────────────────

# Filename -> (canonical id, family, parameter size, quantisation). These are
# the artifacts actually present in the authoritative model directory.
REAL_CATALOGUE = {
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf": (SUMMARIZER_MODEL_ID, "llama3.2", "1B", "Q4_K_M"),
    "Qwen3-1.7B-Q8_0.gguf": (QWEN3_1_7B_MODEL_ID, "qwen3", "1.7B", "Q8_0"),
    "Qwen3-4B-Q4_K_M.gguf": (QWEN3_4B_MODEL_ID, "qwen3", "4B", "Q4_K_M"),
    "gemma-3-4b-it-Q4_K_M.gguf": (GEMMA3_4B_MODEL_ID, "gemma3", "4B", "Q4_K_M"),
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": (CONTEXT_MODEL_ID, "qwen2.5", "0.5B", "Q4_K_M"),
    "qwen2.5-7b-instruct-q4_k_m.gguf": (QWEN25_7B_MODEL_ID, "qwen2.5", "7B", "Q4_K_M"),
    "qwen2.5-coder-14b-instruct-q4_k_m.gguf": (LARGE_CODER_MODEL_ID, "qwen2.5-coder", "14B", "Q4_K_M"),
    "qwen2.5-coder-3b-instruct-q4_k_m.gguf": (PRIMARY_MODEL_ID, "qwen2.5-coder", "3B", "Q4_K_M"),
}


def test_real_model_directory_names_are_recognised(tmp_path):
    for filename in REAL_CATALOGUE:
        (tmp_path / filename).write_bytes(b"weights")
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"projector")

    specs = discover_local_models(directory=str(tmp_path))

    assert set(specs) == {entry[0] for entry in REAL_CATALOGUE.values()}


@pytest.mark.parametrize("filename", sorted(REAL_CATALOGUE))
def test_real_model_metadata_is_truthful(tmp_path, filename):
    (tmp_path / filename).write_bytes(b"weights")
    canonical, family, parameter_size, quantization = REAL_CATALOGUE[filename]

    spec = discover_local_models(directory=str(tmp_path))[canonical]

    assert (spec.family, spec.parameter_size, spec.quantization) == (
        family,
        parameter_size,
        quantization,
    )
    assert spec.recommended_role
    assert spec.runtime_context_limit > 0
    assert spec.available is True


@pytest.mark.parametrize(
    "filename",
    [
        "mmproj-model-f16.gguf",
        "audio-lora-adapters.gguf",
        "totally-unrelated.gguf",
    ],
)
def test_non_chat_and_unmatched_gguf_files_are_excluded(tmp_path, filename):
    """Companion artifacts and unrecognised weights must not be guessed in."""
    (tmp_path / filename).write_bytes(b"weights")
    assert discover_local_models(directory=str(tmp_path)) == {}


def test_new_family_aliases_resolve_truthfully():
    assert resolve_alias("qwen3") == QWEN3_4B_MODEL_ID
    assert resolve_alias("gemma") == GEMMA3_4B_MODEL_ID
    assert resolve_alias("mid") == QWEN25_7B_MODEL_ID
    assert resolve_alias("llama3") == SUMMARIZER_MODEL_ID
    assert resolve_alias("default") == PRIMARY_MODEL_ID


def test_non_gguf_files_are_ignored(tmp_path):
    (tmp_path / "qwen2.5-coder-3b-readme.txt").write_text("not weights")
    (tmp_path / "qwen2.5-coder-3b.gguf.part").write_bytes(b"partial")
    assert discover_local_models(directory=str(tmp_path)) == {}


def test_duplicate_canonical_ids_keep_first_in_sorted_order(tmp_path):
    (tmp_path / "qwen2.5-coder-3b-b.gguf").write_bytes(b"b")
    (tmp_path / "qwen2.5-coder-3b-a.gguf").write_bytes(b"a")
    specs = discover_local_models(directory=str(tmp_path))
    assert set(specs) == {PRIMARY_MODEL_ID}
    assert specs[PRIMARY_MODEL_ID].path.endswith("qwen2.5-coder-3b-a.gguf")


def test_discovery_does_not_scan_parent_or_sibling_directories(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "qwen2.5-coder-3b-parent.gguf").write_bytes(b"parent")
    (models / "llama-3.2-1b-instruct-q4_k_m.gguf").write_bytes(b"child")
    specs = discover_local_models(directory=str(models))
    assert set(specs) == {SUMMARIZER_MODEL_ID}
    assert specs[SUMMARIZER_MODEL_ID].path.startswith(str(models))


# ── Discovered metadata ───────────────────────────────────────────────────────


def test_discovered_spec_reports_real_size_and_identity(tmp_path):
    payload = b"0123456789"
    (tmp_path / "qwen2.5-coder-3b-instruct-q4_k_m.gguf").write_bytes(payload)
    spec = discover_local_models(directory=str(tmp_path))[PRIMARY_MODEL_ID]
    assert spec.file_size_bytes == len(payload)
    assert spec.provider == "local_gguf"
    assert spec.family == "qwen2.5-coder"
    assert spec.parameter_size == "3B"
    assert spec.quantization == "Q4_K_M"
    assert spec.available is True
    assert spec.loaded is False
    assert spec.recommended_role == "primary"


def test_discovery_writes_no_state_into_the_model_directory(tmp_path):
    (tmp_path / "llama-3.2-1b-instruct-q4_k_m.gguf").write_bytes(b"weights")
    before = sorted(p.name for p in tmp_path.iterdir())
    discover_local_models(directory=str(tmp_path))
    after = sorted(p.name for p in tmp_path.iterdir())
    assert before == after


def test_env_driven_discovery_matches_explicit_directory(tmp_path, monkeypatch):
    for filename in REQUIRED:
        (tmp_path / filename).write_bytes(b"weights")
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    assert set(discover_local_models()) == set(discover_local_models(directory=str(tmp_path)))


# ── Ollama discovery fails closed ─────────────────────────────────────────────


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def test_ollama_discovery_without_base_url_makes_no_request(monkeypatch):
    import urllib.request

    def _explode(*_args, **_kwargs):
        raise AssertionError("urlopen must not be called for an empty base url")

    monkeypatch.setattr(urllib.request, "urlopen", _explode)
    assert _discover_ollama_models("") == []


def test_unreachable_daemon_yields_no_models(monkeypatch):
    import urllib.request

    def _refuse(*_args, **_kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _refuse)
    assert _discover_ollama_models("http://127.0.0.1:11434", timeout=0.1) == []


def test_ollama_discovery_reports_only_served_models(monkeypatch):
    import urllib.request

    payload = {"models": [{"name": "qwen3:8b"}, {"name": ""}, {}, {"name": "nomic-embed-text"}]}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: _FakeResponse(payload))
    assert _discover_ollama_models("http://127.0.0.1:11434") == ["qwen3:8b", "nomic-embed-text"]


def test_empty_ollama_catalogue_is_not_backfilled(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: _FakeResponse({"models": []}))
    assert _discover_ollama_models("http://127.0.0.1:11434") == []
