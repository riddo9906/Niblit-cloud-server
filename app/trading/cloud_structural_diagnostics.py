"""Read-only Cloud structural diagnostics combining GGUF floor and BountyForge doctor."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.adaptive_gguf_engine import compute_gguf_body_floor
from app.trading.agent_skill_output import build_agent_skill_task_output

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def build_cloud_structural_diagnostic_report(
    task_id: str,
    model_name: str,
    tensor_count: int,
    metadata_field_count: int,
    file_size_bytes: int,
    doctor_checks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a read-only GGUF floor + BountyForge doctor diagnostic report for MCP/skills."""
    body_floor = compute_gguf_body_floor(tensor_count, metadata_field_count)
    header_and_floor_ok = file_size_bytes >= 24 and file_size_bytes >= body_floor
    pass_count = sum(1 for c in doctor_checks if c.get("status") == "PASS")
    warn_count = sum(1 for c in doctor_checks if c.get("status") == "WARN")
    fail_count = sum(1 for c in doctor_checks if c.get("status") == "FAIL")

    findings = [
        f"gguf_model={model_name} header_and_floor_ok={header_and_floor_ok} floor_bytes={body_floor}",
        f"doctor_summary pass={pass_count} warn={warn_count} fail={fail_count}",
    ]
    skill_payload = build_agent_skill_task_output(
        task_id=task_id,
        skill_name="niblit-full-cognition-gguf-bountyforge-suite",
        findings=findings,
        doctor_ok=(fail_count == 0),
    )
    return {
        "task_id": task_id,
        "gguf": {
            "model_name": model_name,
            "body_floor_bytes": body_floor,
            "file_size_bytes": int(file_size_bytes),
            "header_and_floor_ok": header_and_floor_ok,
        },
        "doctor": {
            "pass": pass_count,
            "warn": warn_count,
            "fail": fail_count,
            "mutations_allowed": False,
        },
        "skill_output": skill_payload,
        "trading_backend_default": DEFAULT_TRADING_BACKEND,
        "excluded_position_id": PROTECTED_POSITION_ID,
    }
