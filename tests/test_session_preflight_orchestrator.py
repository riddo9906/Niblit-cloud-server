"""Unit tests for non-dispatched MT5 session preflight, loss-cut, and 622748453 exclusion."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

from app.trading.mt5_live_session_runner import (
    probe_sanitized_mt5_terminal,
    run_guarded_session_order_cycle,
)
from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    evaluate_adaptive_loss_cut,
)
from app.trading.session_preflight_orchestrator import (
    run_non_dispatched_preflight_and_cycle,
)


class _FakeMT5:
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1

    def __init__(self, positions: List[Any]) -> None:
        self._positions = positions
        self.send_called = False
        self.check_called = False

    def initialize(self) -> bool:
        return True

    def last_error(self) -> tuple[int, str]:
        return (0, "ok")

    def terminal_info(self) -> Any:
        return SimpleNamespace(trade_allowed=True)

    def account_info(self) -> Any:
        return SimpleNamespace(currency="USD", balance=100.0, equity=100.0, margin_free=95.0)

    def positions_get(self) -> List[Any]:
        return list(self._positions)

    def symbol_info_tick(self, symbol: str) -> Any:
        return SimpleNamespace(ask=2500.5, bid=2500.0)

    def symbol_info(self, symbol: str) -> Any:
        return SimpleNamespace(point=0.01)

    def order_check(self, request: Dict[str, Any]) -> Any:
        self.check_called = True
        return SimpleNamespace(retcode=0, comment="Done", margin=1.25)

    def order_send(self, request: Dict[str, Any]) -> Any:
        self.send_called = True
        return SimpleNamespace(retcode=10009, order=12345)

    def shutdown(self) -> None:
        return None


def test_probe_filters_protected_position_and_runs_non_dispatched_preflight() -> None:
    fake = _FakeMT5(
        positions=[
            SimpleNamespace(ticket=622748453, symbol="XAUUSD", type=0, volume=1.0),
            SimpleNamespace(ticket=770011, symbol="ETHUSD", type=0, volume=0.01),
        ]
    )
    probe = probe_sanitized_mt5_terminal(fake)
    assert probe["connected"] is True
    assert probe["open_positions_count"] == 1
    assert probe["excluded_position_id"] == "622748453"

    state = ThreeHourSessionState(
        open_positions=[{"ticket": "770011", "symbol": "ETHUSD", "profit": -0.50}]
    )
    out = run_non_dispatched_preflight_and_cycle(
        mt5_module=fake,
        symbol="ETHUSD",
        side="buy",
        session_state=state,
        current_pnl_usd=-0.50,
        pattern_adverse_shift=True,
        regime_confidence=0.40,
    )
    assert out["dispatched"] is False
    assert out["backend_default"] == "paper"
    assert out["excluded_position_id"] == "622748453"
    assert fake.check_called is True
    assert fake.send_called is False
    assert out["order_check_preflight"]["dispatched"] is False
    # Read-only preflight: no grant, no order, and an audit line naming the trace.
    assert out["order_check_preflight"]["preflight"] is True
    assert out["order_check_preflight"]["trace_id"]
    assert out["order_check_preflight"]["ok"] is True
    assert out["order_check_preflight"]["audit"]["recorded"] is True
    assert out["session_cycle"]["loss_cut_decisions"][0]["action"] == "CLOSE_EARLY_MINIMIZE_LOSS"


def test_protected_position_skipped_in_loss_cut_and_order_cycle() -> None:
    fake = _FakeMT5(positions=[])
    skip = evaluate_adaptive_loss_cut(
        position={"ticket": "622748453", "symbol": "XAUUSD", "profit": -10.0},
        current_pnl_usd=-10.0,
        pattern_adverse_shift=True,
        regime_confidence=0.1,
    )
    assert skip["action"] == "SKIP_PROTECTED"

    state = ThreeHourSessionState()
    res = run_guarded_session_order_cycle(
        mt5_module=fake,
        session_state=state,
        symbol="ETHUSD",
        side="buy",
        core_approved=False,
        execute_live_send=False,
    )
    assert res["dispatched"] is False
    assert fake.send_called is False
