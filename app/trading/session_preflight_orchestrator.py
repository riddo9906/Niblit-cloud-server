"""Non-dispatched MT5 terminal probe, session cycle, and order_check preflight runner."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_live_session_runner import (
    probe_sanitized_mt5_terminal,
    run_guarded_session_order_cycle,
)
from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    evaluate_session_cycle,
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
) -> Dict[str, Any]:
    """Run sanitized terminal probe, adaptive session cycle, and order_check with dispatched=False."""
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
    order_check_only = run_guarded_session_order_cycle(
        mt5_module=mt5_module,
        session_state=session_state,
        symbol=symbol,
        side=side,
        core_approved=False,
        execute_live_send=False,
    )
    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "terminal_probe": probe,
        "session_cycle": cycle,
        "order_check_preflight": order_check_only,
    }
