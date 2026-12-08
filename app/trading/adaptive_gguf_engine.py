"""Bidirectional GGUF <-> Adaptive Trading Engine & micro-lot sizing policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from app.trading.mt5_governance import (  # single governance source
    MAX_STEPS_PER_CALL,
    PROTECTED_POSITION_ID,
)


@dataclass(frozen=True)
class MicroLotPolicy:
    account_balance_usd: float = 10.0
    base_lot: float = 0.01
    max_lot: float = 0.02
    min_win_rate_for_scale: float = 0.58
    min_closed_trades_for_scale: int = 25


def compute_gguf_body_floor(tensor_count: int, metadata_field_count: int) -> int:
    """Metadata-aware GGUF structural floor check."""
    return 24 + max(0, int(tensor_count)) * 24 + max(0, int(metadata_field_count)) * 13


def recommend_adaptive_lot(
    policy: MicroLotPolicy,
    closed_trades: int,
    win_rate: float,
    regime_confidence: float,
) -> float:
    """Start at 0.01 lots on small accounts ($10) and step up only after verified performance."""
    if (
        closed_trades >= policy.min_closed_trades_for_scale
        and win_rate >= policy.min_win_rate_for_scale
        and regime_confidence >= 0.70
        and policy.account_balance_usd >= 10.0
    ):
        return min(policy.max_lot, round(policy.base_lot * 2, 2))
    return policy.base_lot


def build_bidirectional_cognition_cycle(
    symbol: str,
    patterns_detected: List[Dict[str, Any]],
    gguf_model: str,
    tensor_count: int,
    metadata_field_count: int,
    file_size_bytes: int,
    performance_stats: Dict[str, Any],
    backend_mode: str = "paper",
) -> Dict[str, Any]:
    """Connect market pattern/strategy feedback with GGUF structural & inference telemetry."""
    safe_backend = backend_mode if backend_mode in {"paper", "demo", "live"} else "paper"
    body_floor = compute_gguf_body_floor(tensor_count, metadata_field_count)
    gguf_structurally_valid = file_size_bytes >= body_floor and file_size_bytes >= 24

    policy = MicroLotPolicy(
        account_balance_usd=float(performance_stats.get("balance_usd", 10.0)),
    )
    recommended_lot = recommend_adaptive_lot(
        policy=policy,
        closed_trades=int(performance_stats.get("closed_trades", 0)),
        win_rate=float(performance_stats.get("win_rate", 0.0)),
        regime_confidence=float(performance_stats.get("regime_confidence", 0.5)),
    )

    engine_to_gguf = {
        "symbol": symbol,
        "pattern_count": len(patterns_detected),
        "win_rate": float(performance_stats.get("win_rate", 0.0)),
        "avg_slippage_points": float(performance_stats.get("avg_slippage_points", 0.0)),
        "max_steps_per_call": MAX_STEPS_PER_CALL,
    }
    gguf_to_engine = {
        "model": gguf_model,
        "schema_version": "1.3.0",
        "body_floor_bytes": body_floor,
        "gguf_structurally_valid": gguf_structurally_valid,
        "recommended_volume_lots": recommended_lot,
        "advisory_only": True,
    }
    return {
        "backend_mode": safe_backend,
        "dispatched": False,
        "requires_core_approval": safe_backend in {"demo", "live"},
        "excluded_position_id": PROTECTED_POSITION_ID,
        "engine_to_gguf": engine_to_gguf,
        "gguf_to_engine": gguf_to_engine,
    }
