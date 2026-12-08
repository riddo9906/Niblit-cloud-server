"""Tests for GUFF role routing and mmproj vision discovery in niblit-cloud-server."""

from __future__ import annotations

from app.agent_team import route_guff_role
from app.local_models import GEMMA3_4B_MODEL_ID, PRIMARY_MODEL_ID, discover_local_models


def test_route_guff_role_respects_available_models():
    dev = route_guff_role("developer", available_models=[PRIMARY_MODEL_ID])
    assert dev["model_id"] == PRIMARY_MODEL_ID
    assert dev["tool_budget"] >= 4

    vision = route_guff_role("vision", available_models=[GEMMA3_4B_MODEL_ID])
    assert vision["model_id"] == GEMMA3_4B_MODEL_ID
    assert vision["requires_mmproj"] is True


def test_discover_local_models_pairs_mmproj_with_gemma3(tmp_path):
    (tmp_path / "gemma-3-4b-it-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 16)
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"GGUF" + b"\x00" * 16)
    specs = discover_local_models(str(tmp_path))
    assert GEMMA3_4B_MODEL_ID in specs
    assert "mmproj" not in " ".join(specs.keys()).lower()
    caps = specs[GEMMA3_4B_MODEL_ID].capabilities
    assert caps.get("vision") is True
    assert str(caps.get("mmproj_path", "")).endswith("mmproj-model-f16.gguf")
