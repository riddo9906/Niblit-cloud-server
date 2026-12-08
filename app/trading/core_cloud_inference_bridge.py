"""Core-to-Cloud governed inference envelope builder preserving GGUF and step bounds."""

from __future__ import annotations

from typing import Any, Dict

from app.trading.gguf_capability_ops import compute_gguf_body_floor
from app.trading.mt5_governance import MAX_STEPS_PER_CALL, NIBLIT_CLOUD_PORT
from app.trading.pattern_cognition import DERIVATIVE_PARAMETER_ROLE_COUNT, DERIVATIVE_SCHEMA_VERSION


def build_governed_core_inference_payload(
    model_id: str,
    prompt: str,
    derivative_key: str,
    tensor_count: int = 10,
    metadata_field_count: int = 5,
    requested_steps: int = 8,
    core_authorized: bool = False,
    cloud_endpoint: str = f"http://127.0.0.1:{NIBLIT_CLOUD_PORT}",
) -> Dict[str, Any]:
    """Build a bounded Core-to-Cloud inference envelope preserving GGUF floor and step limits."""
    bounded_steps = max(1, min(int(requested_steps), MAX_STEPS_PER_CALL))
    body_floor = compute_gguf_body_floor(tensor_count, metadata_field_count)
    return {
        "core_authorized": bool(core_authorized),
        "target_runtime": cloud_endpoint,
        "model_id": model_id,
        "derivative_key": derivative_key,
        "bounded_steps": bounded_steps,
        "max_steps_per_call": MAX_STEPS_PER_CALL,
        "schema_version": DERIVATIVE_SCHEMA_VERSION,
        "parameter_role_count": DERIVATIVE_PARAMETER_ROLE_COUNT,
        "gguf_body_floor_bytes": body_floor,
        "prompt_chars": len(prompt),
    }
