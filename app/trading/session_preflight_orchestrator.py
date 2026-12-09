"""Non-dispatched MT5 terminal probe, session cycle, and order_check preflight runner."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_live_session_runner import probe_sanitized_mt5_terminal
from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    evaluate_session_cycle,
)

from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    preflight_order_check,
)
from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def run_non_dispatched_preflight_and_cycle(
    mt5_module: Any,
    symbol: str,
    side: str,
    session_state: ThreeHourSessionState,
    market_signals: Dict[str, Any] | None = None,
    current_pnl_usd: float = 0.0,
    pattern_adverse_shift: bool = False,
    regime_confidence: float = 0.65,
    spread_ratio: float = 1.0,
    trace_id: str = "",
    sl_points: int = 120,
    tp_points: int = 180,
) -> Dict[str, Any]:
    """Run sanitized terminal probe, adaptive session cycle, and read-only order_check."""
    probe = probe_sanitized_mt5_terminal(mt5_module)
    effective_signals: Dict[str, Any] = dict(market_signals or {})
    effective_signals.setdefault("pattern_adverse_shift", bool(pattern_adverse_shift))
    effective_signals.setdefault("regime_confidence", float(regime_confidence))
    effective_signals.setdefault("spread_expansion_ratio", float(spread_ratio))
    effective_signals.setdefault("current_pnl_usd", float(current_pnl_usd))

    cycle = evaluate_session_cycle(
        state=session_state,
        candidate_symbol=symbol,
        market_signals=effective_signals,
        core_approved=False,
    )
    # order_check reads margin and symbol rules; it is not a mutation, so this
    # preflight needs no Core grant and can never reach order_send.
    request = build_mt5_market_request(
        mt5_module=mt5_module,
        symbol=symbol,
        side=side,
        volume=session_state.lot_size,
        sl_points=sl_points,
        tp_points=tp_points,
    )
    order_check_only = preflight_order_check(
        mt5_module, request, trace_id=trace_id, symbol=symbol
    )
    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "terminal_probe": probe,
        "session_cycle": cycle,
        "order_check_preflight": order_check_only,
    }
