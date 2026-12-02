"""Strategy setup and bounded candidate builder over closed OHLCV patterns."""

from __future__ import annotations

from typing import Any, Dict, Sequence

from app.trading.mt5_governance import MAX_STEPS_PER_CALL, RESERVED_BROKER_POSITION, trading_backend_mode
from app.trading.pattern_cognition import analyze_ohlcv_patterns


def build_strategy_candidate(
    symbol: str,
    timeframe_label: str,
    candles: Sequence[Dict[str, Any]],
    volume: float = 0.01,
    backend_mode: str | None = None,
) -> Dict[str, Any]:
    """Build a bounded strategy setup from pattern analysis without dispatching live/demo orders."""
    effective_backend = (backend_mode or trading_backend_mode()).strip().lower()
    if effective_backend not in {"paper", "demo", "live"}:
        effective_backend = "paper"

    signal = analyze_ohlcv_patterns(symbol, timeframe_label, candles, max_steps=MAX_STEPS_PER_CALL)
    actionable = signal.side in {"BUY", "SELL"} and signal.confidence >= 0.55
    return {
        "symbol": symbol,
        "timeframe": timeframe_label,
        "regime": signal.regime,
        "pattern": signal.pattern,
        "proposed_side": signal.side,
        "confidence": signal.confidence,
        "actionable": actionable,
        "volume": float(volume),
        "backend_mode": effective_backend,
        "reserved_position_excluded": str(RESERVED_BROKER_POSITION),
        "requires_core_approval_for_dispatch": effective_backend != "paper",
        "dispatched": False,
    }
