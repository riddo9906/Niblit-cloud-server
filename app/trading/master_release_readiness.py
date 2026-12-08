"""Read-only master release and repackaging readiness summary without mutations."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.cloud_structural_diagnostics import build_cloud_structural_diagnostic_report

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def build_master_release_readiness(
    release_tag: str,
    model_name: str,
    tensor_count: int,
    metadata_field_count: int,
    file_size_bytes: int,
    doctor_checks: List[Dict[str, Any]],
    parity_roots_matched: int,
    total_parity_roots: int = 3,
) -> Dict[str, Any]:
    """Assemble a read-only release and repackaging readiness summary without mutations."""
    diag = build_cloud_structural_diagnostic_report(
        task_id=f"release-{release_tag}",
        model_name=model_name,
        tensor_count=tensor_count,
        metadata_field_count=metadata_field_count,
        file_size_bytes=file_size_bytes,
        doctor_checks=doctor_checks,
    )
    return {
        "release_tag": release_tag,
        "trading_backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched_default": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "skill_mirror_parity": f"{parity_roots_matched}/{total_parity_roots}",
        "diagnostics": diag,
        "gated_prerequisites": [
            "active_logged_in_mt5_terminal_with_MetaTrader5_and_core_read_projection",
            "freebuff_host_token_NIBLIT_EXTERNAL_TOKEN_and_approved_core_gateway_restart",
            "explicit_niblit_core_approval_for_demo_or_live_orders_and_ui_launch",
        ],
    }
