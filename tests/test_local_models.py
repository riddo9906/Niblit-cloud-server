"""Tests for local GGUF model registry and resolution."""

from __future__ import annotations

import os

from app.local_models import (
    CONTEXT_MODEL_ID,
    PRIMARY_MODEL_ID,
    SUMMARIZER_MODEL_ID,
    discover_local_models,
    gguf_model_dir,
    is_known_alias,
    resolve_alias,
)


def _seed_required_model_files(directory) -> None:
    for filename in (
        "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "llama-3.2-1b-instruct-q4_k_m.gguf",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    ):
        (directory / filename).write_bytes(b"test-fixture")


def test_three_required_models_discovered(tmp_path, monkeypatch) -> None:
    """All required model identities must be discoverable from an explicit directory."""
    _seed_required_model_files(tmp_path)
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    assert PRIMARY_MODEL_ID in specs, f"Primary model {PRIMARY_MODEL_ID} not discovered"
    assert SUMMARIZER_MODEL_ID in specs, f"Summarizer model {SUMMARIZER_MODEL_ID} not discovered"
    assert CONTEXT_MODEL_ID in specs, f"Context model {CONTEXT_MODEL_ID} not discovered"


def test_discovered_models_have_valid_paths(tmp_path, monkeypatch) -> None:
    """Every discovered model must point to a real GGUF file."""
    _seed_required_model_files(tmp_path)
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    for model_id, spec in specs.items():
        assert os.path.isfile(spec.path), f"Model {model_id} path does not exist: {spec.path}"
        assert spec.path.lower().endswith(".gguf"), f"Model {model_id} path is not a .gguf file"
        assert spec.available, f"Model {model_id} should be available"


def test_model_context_limits_are_model_specific(tmp_path, monkeypatch) -> None:
    """Models must have per-model context limits, not a blanket 16384."""
    _seed_required_model_files(tmp_path)
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    assert specs[PRIMARY_MODEL_ID].runtime_context_limit == 16384
    assert specs[SUMMARIZER_MODEL_ID].runtime_context_limit == 8192
    assert specs[CONTEXT_MODEL_ID].runtime_context_limit == 4096


def test_truthful_role_aliases() -> None:
    """Aliases must resolve to their documented targets, never cross-family."""
    # 'llama3' must resolve to the Llama model, NOT to Qwen
    assert resolve_alias("llama3") == SUMMARIZER_MODEL_ID
    assert resolve_alias("llama") == SUMMARIZER_MODEL_ID
    assert resolve_alias("default") == PRIMARY_MODEL_ID
    assert resolve_alias("primary") == PRIMARY_MODEL_ID
    assert resolve_alias("coder") == PRIMARY_MODEL_ID
    assert resolve_alias("small-summary") == SUMMARIZER_MODEL_ID
    assert resolve_alias("small-context") == CONTEXT_MODEL_ID


def test_explicit_unknown_model_is_not_aliased() -> None:
    """Unknown model refs must pass through unchanged for clean model_not_found."""
    assert not is_known_alias("nonexistent-model-xyz")
    assert resolve_alias("nonexistent-model-xyz") == "nonexistent-model-xyz"


def test_stale_llama_cpp_default_alias_resolves_to_primary_model() -> None:
    """The old MCS narrator name resolves to the declared primary model."""
    assert is_known_alias("llama.cpp/default")
    assert resolve_alias("llama.cpp/default") == PRIMARY_MODEL_ID


def test_gguf_dir_from_env(tmp_path, monkeypatch) -> None:
    """The GGUF directory should be configurable via env var."""
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    assert gguf_model_dir() == str(tmp_path)


def test_canonical_ids_are_truthful(tmp_path, monkeypatch) -> None:
    """The canonical IDs must match the actual model families."""
    _seed_required_model_files(tmp_path)
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    assert "qwen" in specs[PRIMARY_MODEL_ID].family.lower()
    assert "llama" in specs[SUMMARIZER_MODEL_ID].family.lower()
    assert "qwen" in specs[CONTEXT_MODEL_ID].family.lower()


def test_local_model_profiles_match_verified_vulkan_baseline(tmp_path, monkeypatch) -> None:
    _seed_required_model_files(tmp_path)
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    for model_id in (PRIMARY_MODEL_ID, SUMMARIZER_MODEL_ID, CONTEXT_MODEL_ID):
        options = specs[model_id].runtime_options
        assert options["gpu_backend"] == "vulkan"
        assert options["n_gpu_layers"] == -1
        assert options["use_mmap"] is True
        assert options["n_batch"] == 128
        assert options["n_ubatch"] == 128
    assert specs[PRIMARY_MODEL_ID].runtime_options["n_threads"] == 6

def test_qwen3_4b_profile_declares_port_and_context(tmp_path, monkeypatch) -> None:
    from app.local_models import QWEN3_4B_MODEL_ID
    (tmp_path / "Qwen3-4B-Q4_K_M.gguf").write_bytes(b"test-fixture")
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    spec = specs[QWEN3_4B_MODEL_ID]
    assert spec.runtime_context_limit == 16384
    assert spec.runtime_options["n_threads"] == 6
    assert spec.runtime_options["n_gpu_layers"] == -1
    assert spec.runtime_options["port"] == 8767


def test_four_model_catalog_including_14b(tmp_path, monkeypatch):
    from app.local_models import LARGE_CODER_MODEL_ID
    _seed_required_model_files(tmp_path)
    (tmp_path / "qwen2.5-coder-14b-instruct-q4_k_m.gguf").write_bytes(b"test-fixture")
    monkeypatch.setenv("NIBLIT_GGUF_MODEL_DIR", str(tmp_path))
    specs = discover_local_models()
    assert set(specs)=={PRIMARY_MODEL_ID,LARGE_CODER_MODEL_ID,SUMMARIZER_MODEL_ID,CONTEXT_MODEL_ID}
    large=specs[LARGE_CODER_MODEL_ID]
    assert large.available and large.parameter_size=='14B'
    assert large.quantization=='Q4_K_M'
    assert large.runtime_context_limit==2048
    assert large.recommended_role=='large-coding-assistant'
    assert resolve_alias('large-coder')==LARGE_CODER_MODEL_ID
    assert resolve_alias('coder-14b')==LARGE_CODER_MODEL_ID
    assert resolve_alias('default')==PRIMARY_MODEL_ID
