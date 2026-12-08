"""Deterministic OHLCV pattern/regime cognition and strategy signal builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from app.trading.mt5_governance import MAX_STEPS_PER_CALL  # single governance source
DERIVATIVE_SCHEMA_VERSION = "1.3.0"
DERIVATIVE_PARAMETER_ROLE_COUNT = 6_855_168


@dataclass(frozen=True)
class PatternSignal:
    """Immutable read-only pattern and regime assessment over closed OHLCV bars."""

    symbol: str
    timeframe_label: str
    regime: str
    pattern: str
    side: str  # "BUY" | "SELL" | "HOLD"
    confidence: float
    close_delta: float
    range_span: float
    bounded_bars_used: int
    schema_version: str = DERIVATIVE_SCHEMA_VERSION


def analyze_ohlcv_patterns(
    symbol: str,
    timeframe_label: str,
    candles: Sequence[Dict[str, Any]],
    max_steps: int = MAX_STEPS_PER_CALL,
) -> PatternSignal:
    """Compute bounded regime and pattern signal over closed OHLCV candles without order dispatch."""
    step_cap = max(1, min(int(max_steps), MAX_STEPS_PER_CALL))
    bounded_bars: List[Dict[str, Any]] = list(candles)[-max(2, step_cap * 4) :] if candles else []
    if len(bounded_bars) < 2:
        return PatternSignal(
            symbol=symbol,
            timeframe_label=timeframe_label,
            regime="insufficient_data",
            pattern="none",
            side="HOLD",
            confidence=0.0,
            close_delta=0.0,
            range_span=0.0,
            bounded_bars_used=len(bounded_bars),
        )

    closes = [float(c["close"]) for c in bounded_bars]
    highs = [float(c["high"]) for c in bounded_bars]
    lows = [float(c["low"]) for c in bounded_bars]
    close_delta = closes[-1] - closes[0]
    range_span = max(highs) - min(lows)
    last_bar = bounded_bars[-1]
    body = abs(float(last_bar["close"]) - float(last_bar["open"]))
    full_range = max(float(last_bar["high"]) - float(last_bar["low"]), 1e-12)

    if body / full_range < 0.15:
        pattern = "compression_doji"
    elif close_delta > 0 and closes[-1] >= max(closes[:-1]):
        pattern = "breakout_high"
    elif close_delta < 0 and closes[-1] <= min(closes[:-1]):
        pattern = "breakdown_low"
    else:
        pattern = "pullback_continuation"

    if range_span <= 1e-12 or abs(close_delta) < (range_span * 0.1):
        regime = "range_bound"
        side = "HOLD"
        confidence = 0.35
    elif close_delta > 0:
        regime = "bullish_trend"
        side = "BUY"
        confidence = min(0.9, 0.5 + (close_delta / range_span) * 0.4)
    else:
        regime = "bearish_trend"
        side = "SELL"
        confidence = min(0.9, 0.5 + (abs(close_delta) / range_span) * 0.4)

    return PatternSignal(
        symbol=symbol,
        timeframe_label=timeframe_label,
        regime=regime,
        pattern=pattern,
        side=side,
        confidence=round(confidence, 4),
        close_delta=round(close_delta, 6),
        range_span=round(range_span, 6),
        bounded_bars_used=len(bounded_bars),
    )
