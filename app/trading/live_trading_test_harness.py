"""Guarded live-trading preflight harness for 0.01-lot MT5 validation."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.adaptive_gguf_engine import MicroLotPolicy, recommend_adaptive_lot
from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    gated_order_check_and_send,
    preflight_order_check,
)

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def run_guarded_live_test_preflight(
    mt5_module: Any,
    symbol: str,
    side: str,
    balance_usd: float = 10.14,
    closed_trades: int = 0,
    win_rate: float = 0.0,
    regime_confidence: float = 0.50,
    sl_points: int = 120,
    tp_points: int = 180,
    core_approved: bool = False,
    execute_live_send: bool = False,
    active_tickets: List[str] | None = None,
    trace_id: str = "",
) -> Dict[str, Any]:
    """Run pre-trade validation (order_check) for a 0.01-lot test trade without bypassing Core approval."""
    tickets = [str(t) for t in (active_tickets or []) if str(t) != PROTECTED_POSITION_ID]
    policy = MicroLotPolicy(account_balance_usd=float(balance_usd))
    sized_lot = recommend_adaptive_lot(
        policy=policy,
        closed_trades=int(closed_trades),
        win_rate=float(win_rate),
        regime_confidence=float(regime_confidence),
    )
    request = build_mt5_market_request(
        mt5_module=mt5_module,
        symbol=symbol,
        side=side,
        volume=sized_lot,
        sl_points=sl_points,
        tp_points=tp_points,
    )
    # The read-only preflight needs no grant; the send gate below still does.
    preflight = preflight_order_check(
        mt5_module, request, trace_id=trace_id, symbol=symbol
    )
    execution_result = gated_order_check_and_send(
        mt5_module=mt5_module,
        request=request,
        core_approved=bool(core_approved),
        execute_send=bool(execute_live_send),
    )
    execution_result = {
        **preflight,
        "gate": execution_result,
        "dispatched": False,
        "order_sent": False,
    }
    return {
        "symbol": symbol,
        "side": side,
        "recommended_lot": sized_lot,
        "non_protected_tickets": tickets,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "default_backend_mode": DEFAULT_TRADING_BACKEND,
        "preflight_and_gate": execution_result,
    }
