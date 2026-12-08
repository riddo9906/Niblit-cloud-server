"""Guarded live MT5 terminal probe, preflight runner, and 3-hour session evaluator."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_live_projection import sanitize_mt5_positions
from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    gated_order_check_and_send,
)
from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    can_open_session_trade,
)

from app.trading.mt5_governance import PROTECTED_POSITION_ID  # single governance source


def probe_sanitized_mt5_terminal(mt5_module: Any) -> Dict[str, Any]:
    """Initialize MT5, read sanitized terminal/account/position metrics, and shut down cleanly."""
    if not mt5_module.initialize():
        return {
            "connected": False,
            "error": str(mt5_module.last_error()),
            "excluded_position_id": PROTECTED_POSITION_ID,
        }
    try:
        term = mt5_module.terminal_info()
        acc = mt5_module.account_info()
        raw_positions = mt5_module.positions_get() or []
        pos_dicts: List[Dict[str, Any]] = [
            {
                "ticket": str(getattr(p, "ticket", "")),
                "symbol": str(getattr(p, "symbol", "")),
                "side": "buy" if int(getattr(p, "type", 0)) == 0 else "sell",
                "volume": float(getattr(p, "volume", 0.0)),
            }
            for p in raw_positions
        ]
        safe_positions = sanitize_mt5_positions(pos_dicts)
        return {
            "connected": bool(acc is not None),
            "trade_allowed": bool(getattr(term, "trade_allowed", False)),
            "currency": str(getattr(acc, "currency", "USD")),
            "balance": float(getattr(acc, "balance", 0.0)),
            "equity": float(getattr(acc, "equity", 0.0)),
            "margin_free": float(getattr(acc, "margin_free", 0.0)),
            "open_positions_count": len(safe_positions),
            "excluded_position_id": PROTECTED_POSITION_ID,
        }
    finally:
        mt5_module.shutdown()


def run_guarded_session_order_cycle(
    mt5_module: Any,
    session_state: ThreeHourSessionState,
    symbol: str,
    side: str,
    sl_points: int = 120,
    tp_points: int = 180,
    core_approved: bool = False,
    execute_live_send: bool = False,
    core_approval_id: str | None = None,
    core_lease_id: str | None = None,
    trace_id: str | None = None,
) -> Dict[str, Any]:
    """Evaluate 3h session caps, run mt5.order_check(), and gate order_send() on Core approval."""
    gate = can_open_session_trade(session_state, symbol, core_approved=core_approved)
    if not gate["permitted"]:
        return {"dispatched": False, "reason": "session_cap_or_symbol_blocked", "gate": gate}

    req = build_mt5_market_request(
        mt5_module=mt5_module,
        symbol=symbol,
        side=side,
        volume=session_state.lot_size,
        sl_points=sl_points,
        tp_points=tp_points,
    )
    return gated_order_check_and_send(
        mt5_module=mt5_module,
        request=req,
        core_approved=bool(core_approved),
        execute_send=bool(execute_live_send),
        core_approval_id=core_approval_id,
        core_lease_id=core_lease_id,
        trace_id=trace_id,
    )
