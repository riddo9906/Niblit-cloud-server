"""GGUF header/body-floor validator and native capability descriptor for Niblit."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_governance import NIBLIT_CLOUD_PORT, OLLAMA_PORT

GGUF_HEADER_SIZE = 24
GGUF_TENSOR_STRIDE = 24
GGUF_META_STRIDE = 13


def compute_gguf_body_floor(tensor_count: int, metadata_field_count: int) -> int:
    """Return GGUF structural floor bytes: 24 + tensor_count*24 + metadata_field_count*13."""
    return (
        GGUF_HEADER_SIZE
        + max(0, int(tensor_count)) * GGUF_TENSOR_STRIDE
        + max(0, int(metadata_field_count)) * GGUF_META_STRIDE
    )


def build_gguf_agent_capability_manifest(
    gguf_files: List[str],
    ollama_endpoint: str = f"http://127.0.0.1:{OLLAMA_PORT}",
    cloud_endpoint: str = f"http://127.0.0.1:{NIBLIT_CLOUD_PORT}",
) -> Dict[str, Any]:
    """Describe full GGUF + LLM engine capabilities available to native Niblit modules and MCP skills."""
    filtered = [p for p in gguf_files if "onnx/e5-small" not in p.replace("\\", "/").lower()]
    return {
        "header_bytes": GGUF_HEADER_SIZE,
        "body_floor_formula": "24 + tensor_count * 24 + metadata_field_count * 13",
        "gguf_candidates": filtered,
        "ollama_endpoint": ollama_endpoint,
        "cloud_runtime_endpoint": cloud_endpoint,
        "agent_skill_access": True,
        "gguf_direct_access": True,
    }
