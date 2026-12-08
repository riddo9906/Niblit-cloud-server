"""Dedicated Developer Mode & manual fine-tuning configuration builder."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    MAX_STEPS_PER_CALL,
    PROTECTED_POSITION_ID,
)


def build_developer_mode_profile(
    profile_name: str = "niblit-dev-tuning",
    max_steps: int = MAX_STEPS_PER_CALL,
    base_lot: float = 0.01,
    min_trades_to_scale: int = 25,
    min_win_rate: float = 0.58,
    min_regime_confidence: float = 0.70,
    enabled_plugins: List[str] | None = None,
    enabled_agentic_tools: List[str] | None = None,
    auth_mode: str = "governed-host-env",
) -> Dict[str, Any]:
    """Build a manual developer fine-tuning configuration without secrets or live order bypass."""
    bounded_steps = max(1, min(int(max_steps), MAX_STEPS_PER_CALL))
    safe_lot = max(0.01, min(float(base_lot), 0.10))
    return {
        "profile_name": profile_name,
        "developer_mode_enabled": True,
        "trading_backend": DEFAULT_TRADING_BACKEND,
        "max_steps_per_call": bounded_steps,
        "schema_version": "1.3.0",
        "micro_lot_tuning": {
            "base_lot": safe_lot,
            "min_trades_to_scale": max(1, int(min_trades_to_scale)),
            "min_win_rate": float(min_win_rate),
            "min_regime_confidence": float(min_regime_confidence),
        },
        "plugins": list(enabled_plugins or ["bountyforge-doctor", "gguf-inspector"]),
        "agentic_tools": list(
            enabled_agentic_tools or ["niblit_mt5_account_snapshot", "niblit_gguf_inference"]
        ),
        "auth_configuration": {
            "mode": auth_mode,
            "stores_plaintext_secrets": False,
            "requires_core_approval_for_mutations": True,
            "requires_core_approval_for_demo_live_orders": True,
        },
        "excluded_position_id": PROTECTED_POSITION_ID,
    }
