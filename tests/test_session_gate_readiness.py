"""Unit tests for approval-gated live session readiness and telemetry sanitization."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

from app.trading.session_gate_readiness import evaluate_live_session_readiness


class _ReadyProbeMT5:
    def __init__(self, positions: List[Any]) -> None:
        self._positions = positions

    def initialize(self) -> bool:
        return True

    def last_error(self) -> tuple[int, str]:
        return (0, "ok")

    def terminal_info(self) -> Any:
        return SimpleNamespace(trade_allowed=True)

    def account_info(self) -> Any:
        return SimpleNamespace(currency="USD", balance=10.14, equity=10.14, margin_free=9.80)

    def positions_get(self) -> List[Any]:
        return list(self._positions)

    def shutdown(self) -> None:
        return None


def test_readiness_defaults_to_paper_undispatched_and_gates_locked() -> None:
    fake = _ReadyProbeMT5(
        positions=[
            SimpleNamespace(ticket=622748453, symbol="XAUUSD", type=0, volume=1.0),
            SimpleNamespace(ticket=880012, symbol="ETHUSDm", type=0, volume=0.01),
        ]
    )
    out = evaluate_live_session_readiness(fake)
    assert out["backend_default"] == "paper"
    assert out["dispatched"] is False
    assert out["excluded_position_id"] == "622748453"
    assert out["mt5_probe"]["connected"] is True
    assert out["mt5_probe"]["open_positions_count"] == 1
    assert out["gates"] == {
        "external_token_and_restart_ready": False,
        "niblit_core_order_authorized": False,
        "niblit_ui_launch_approved": False,
    }
    assert out["session_constraints"]["lot_size"] == 0.01
    assert out["session_constraints"]["max_total_trades"] == 3
    assert out["session_constraints"]["max_simultaneous_trades"] == 2
    assert out["session_constraints"]["early_loss_minimization"] is True


def test_readiness_reflects_explicit_approvals_while_keeping_dispatched_false() -> None:
    fake = _ReadyProbeMT5(positions=[])
    out = evaluate_live_session_readiness(
        fake,
        external_token_provisioned=True,
        service_restart_approved=True,
        core_order_authorized=True,
        ui_launch_approved=True,
    )
    assert out["dispatched"] is False
    assert out["backend_default"] == "paper"
    assert out["gates"] == {
        "external_token_and_restart_ready": True,
        "niblit_core_order_authorized": True,
        "niblit_ui_launch_approved": True,
    }
