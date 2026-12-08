"""Approval-gated live MT5 telemetry and 3-hour session readiness evaluator."""

from __future__ import annotations

from typing import Any, Dict

from app.trading.mt5_live_session_runner import probe_sanitized_mt5_terminal

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def evaluate_live_session_readiness(
    # readiness-terminal-exempt: evaluates a caller-supplied live session for
    # session gating only. It is not demo-account evidence; eligibility comes
    # solely from the Core demo profile (profile_status).
    mt5_module: Any,
    external_token_provisioned: bool = False,
    service_restart_approved: bool = False,
    core_order_authorized: bool = False,
    ui_launch_approved: bool = False,
) -> Dict[str, Any]:
    """Summarize live MT5 telemetry and explicit approval gates without dispatching orders."""
    probe = probe_sanitized_mt5_terminal(mt5_module)
    return {
        "mt5_probe": probe,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "gates": {
            "external_token_and_restart_ready": bool(
                external_token_provisioned and service_restart_approved
            ),
            "niblit_core_order_authorized": bool(core_order_authorized),
            "niblit_ui_launch_approved": bool(ui_launch_approved),
        },
        "session_constraints": {
            "allowed_symbols": ["ETHUSD", "ETHUSDm", "BTCUSD", "BTCUSDm"],
            "lot_size": 0.01,
            "duration_minutes": 180,
            "max_total_trades": 3,
            "max_simultaneous_trades": 2,
            "early_loss_minimization": True,
        },
    }
