"""Contract tests for the dispatch path `gated_order_check_and_send` actually ships.

Complements tests/test_phase6_consolidated_trading.py, which covers both blocked
branches (unapproved plan, rejected order_check) but never a successful dispatch.
These use a call log because the guarantee is about what the gate does *not*
call, not only about the dict it returns.
"""
from types import SimpleNamespace

from app.trading.mt5_official_order_control import gated_order_check_and_send

REQUEST = {"symbol": "EURUSDm", "volume": 0.01}


def _broker(calls):
    return SimpleNamespace(
        order_check=lambda req: calls.append("order_check") or SimpleNamespace(retcode=0),
        order_send=lambda req: calls.append("order_send") or SimpleNamespace(retcode=10009),
    )


def test_blocked_dispatch_checks_first_and_never_sends():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls), REQUEST, core_approved=True, execute_send=False
    )

    assert calls == ["order_check"]
    assert result["dispatched"] is False
    assert "order_send" not in result


def test_approved_passing_check_dispatches_after_the_check():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls), REQUEST, core_approved=True, execute_send=True
    )

    assert calls == ["order_check", "order_send"]
    assert result["dispatched"] is True
    assert result["order_send"]["retcode"] == 10009
