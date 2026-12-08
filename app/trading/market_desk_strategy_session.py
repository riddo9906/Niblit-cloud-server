"""Editable live trading session controls, chart strategy markers, and intraday review."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    evaluate_adaptive_loss_cut,
)

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


@dataclass
class EditableSessionConfig:
    duration_minutes: int = 180
    lot_size: float = 0.01
    max_total_trades: int = 3
    max_simultaneous_trades: int = 2
    max_active_symbols: int = 2
    active_symbols: List[str] = field(default_factory=lambda: ["ETHUSDm", "BTCUSDm"])
    early_cut_threshold_usd: float = -0.35
    regime_confidence_floor: float = 0.50
    spread_ratio_ceiling: float = 1.80


def update_session_config(
    current: EditableSessionConfig,
    duration_minutes: int | None = None,
    lot_size: float | None = None,
    max_total_trades: int | None = None,
    max_simultaneous_trades: int | None = None,
    max_active_symbols: int | None = None,
    active_symbols: List[str] | None = None,
    early_cut_threshold_usd: float | None = None,
) -> EditableSessionConfig:
    """Update session parameters cleanly with safe positive bounds."""
    symbols = list(active_symbols) if active_symbols is not None else list(current.active_symbols)
    sym_limit = max(
        1, int(max_active_symbols if max_active_symbols is not None else current.max_active_symbols)
    )
    trimmed_symbols = symbols[:sym_limit]
    return EditableSessionConfig(
        duration_minutes=max(
            1, int(duration_minutes if duration_minutes is not None else current.duration_minutes)
        ),
        lot_size=max(0.01, float(lot_size if lot_size is not None else current.lot_size)),
        max_total_trades=max(
            1, int(max_total_trades if max_total_trades is not None else current.max_total_trades)
        ),
        max_simultaneous_trades=max(
            1,
            int(
                max_simultaneous_trades
                if max_simultaneous_trades is not None
                else current.max_simultaneous_trades
            ),
        ),
        max_active_symbols=sym_limit,
        active_symbols=trimmed_symbols,
        early_cut_threshold_usd=min(
            0.0,
            float(
                early_cut_threshold_usd
                if early_cut_threshold_usd is not None
                else current.early_cut_threshold_usd
            ),
        ),
        regime_confidence_floor=current.regime_confidence_floor,
        spread_ratio_ceiling=current.spread_ratio_ceiling,
    )


def generate_marked_chart_strategy(
    symbol: str,
    timeframe: str,
    candles: List[Dict[str, float]],
    config: EditableSessionConfig,
) -> Dict[str, Any]:
    """Generate a transparent pattern-based strategy signal with marked chart points."""
    closes = [float(c["close"]) for c in candles if "close" in c]
    if len(closes) < 3:
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "signal": "HOLD",
            "rationale": "Insufficient candles for pattern structure confirmation",
            "chart_markers": [],
            "backend_default": DEFAULT_TRADING_BACKEND,
            "dispatched": False,
            "requires_core_approval": True,
        }

    last_close = closes[-1]
    prev_close = closes[-2]
    swing_low = min(closes[-5:]) if len(closes) >= 5 else min(closes)
    swing_high = max(closes[-5:]) if len(closes) >= 5 else max(closes)
    bullish_break = last_close > prev_close and last_close >= (swing_high + swing_low) / 2.0

    signal = "BUY" if bullish_break else "SELL"
    entry_price = last_close
    stop_loss = swing_low if signal == "BUY" else swing_high
    early_cut_price = (
        entry_price - abs(entry_price - stop_loss) * 0.45
        if signal == "BUY"
        else entry_price + abs(swing_high - entry_price) * 0.45
    )
    take_profit = (
        entry_price + abs(entry_price - stop_loss) * 1.6
        if signal == "BUY"
        else entry_price - abs(swing_high - entry_price) * 1.6
    )

    markers = [
        {"role": "PATTERN_PIVOT_LOW", "price": swing_low, "label": "Swing Low"},
        {"role": "PATTERN_PIVOT_HIGH", "price": swing_high, "label": "Swing High"},
        {"role": "ENTRY_SIGNAL", "price": entry_price, "label": f"{signal} @ {entry_price:.5f}"},
        {"role": "EARLY_LOSS_CUT", "price": early_cut_price, "label": "Adaptive Early Cut"},
        {"role": "STOP_LOSS", "price": stop_loss, "label": "Hard Stop"},
        {"role": "TAKE_PROFIT", "price": take_profit, "label": "Target TP"},
    ]
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "signal": signal,
        "lot_size": config.lot_size,
        "rationale": (
            f"{signal} bias from {timeframe} structure ({swing_low:.5f}..{swing_high:.5f}) "
            "with early loss-cut before hard SL"
        ),
        "chart_markers": markers,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "requires_core_approval": True,
    }


def run_intraday_session_review(
    config: EditableSessionConfig,
    session_state: ThreeHourSessionState,
    open_positions: List[Dict[str, Any]],
    pattern_adverse_shift: bool = False,
    regime_confidence: float = 0.65,
) -> Dict[str, Any]:
    """Review open trades, apply early loss-minimization decisions, and summarize intraday health."""
    actions: List[Dict[str, Any]] = []
    for pos in open_positions:
        ticket = str(pos.get("ticket") or pos.get("id") or "")
        if ticket == PROTECTED_POSITION_ID:
            actions.append({"ticket": ticket, "action": "SKIP_PROTECTED"})
            continue
        decision = evaluate_adaptive_loss_cut(
            position=pos,
            current_pnl_usd=float(pos.get("floating_pnl_usd", 0.0)),
            pattern_adverse_shift=pattern_adverse_shift,
            regime_confidence=regime_confidence,
            early_cut_threshold_usd=config.early_cut_threshold_usd,
        )
        actions.append(decision)

    early_cuts_triggered = sum(1 for a in actions if a.get("action") == "CLOSE_EARLY_MINIMIZE_LOSS")
    return {
        "configured_symbols": config.active_symbols,
        "duration_minutes": config.duration_minutes,
        "lot_size": config.lot_size,
        "max_total_trades": config.max_total_trades,
        "opened_trades_count": session_state.opened_trades_count,
        "max_simultaneous_trades": config.max_simultaneous_trades,
        "early_cuts_triggered": early_cuts_triggered,
        "position_actions": actions,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "dispatched": False,
    }
