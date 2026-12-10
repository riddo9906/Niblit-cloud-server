"""The repeat-order guard on the demo executor path.

The audit rows are injected, so the production ledger is never read or written
and no terminal is touched.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import security
from app.trading import mt5_executor_terminal
from app.trading import repeat_guard as guard
from app.trading.router import router as trading_router


def _row(
    *,
    symbol: str = "EURUSDm",
    minutes_ago: float = 1.0,
    result: str = "dispatched",
    action: str = "trading.demo.dispatch",
    order_ticket: int | None = 1001,
) -> dict:
    when = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    detail = json.dumps({"broker_response": {"order": order_ticket}})
    return {
        "action": action,
        "result": result,
        "scope": f"demo:{symbol}",
        "timestamp": when.isoformat(),
        "detail": detail,
        "correlation_id": "trace-repeat",
    }


@pytest.fixture(autouse=True)
def _no_production_ledger(monkeypatch):
    """The route writes a receipt through this engine. Keep it out of D:."""
    from app.trading import governed_workflows

    class _Engine:
        audit_log: list = []

        def _record_audit(self, **_kwargs):
            return None

    monkeypatch.setattr(governed_workflows, "get_governed_workflow_engine", lambda: _Engine())


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    rows: list[dict] = []
    monkeypatch.setattr(guard, "_audit_rows", lambda: list(rows))
    monkeypatch.delenv(guard.MAX_ORDERS_ENV, raising=False)
    monkeypatch.delenv(guard.REPEAT_WINDOW_ENV, raising=False)
    return rows


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(trading_router)
    from app.security import require_trading_control_access, require_trading_read_access

    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None
    app.dependency_overrides[security.require_trading_control_access] = lambda: None
    return TestClient(app)


def _dispatch_body(symbol: str = "EURUSDm") -> dict:
    return {
        "environment": "demo",
        "approval_id": "apr-repeat",
        "trace_id": "trace-repeat",
        "timeframe": "1m",
        "action_digest": "0" * 64,
        "order_request": {"symbol": symbol, "side": "buy", "volume": 0.01},
    }


def test_first_order_passes(_rows) -> None:
    guard.check_repeat("EURUSDm")


def test_second_order_inside_window_is_refused(_rows) -> None:
    _rows.append(_row(order_ticket=1001))
    with pytest.raises(guard.RepeatGuardRefused) as excinfo:
        guard.check_repeat("EURUSDm")
    refused = excinfo.value
    assert refused.code == "executor_repeat_refused"
    assert refused.symbol == "EURUSDm"
    assert refused.window_seconds == 900.0
    assert refused.count == 1
    assert refused.earliest_order_ticket == 1001


def test_second_order_after_window_passes(_rows) -> None:
    _rows.append(_row(minutes_ago=20))
    guard.check_repeat("EURUSDm")


def test_different_symbol_inside_window_passes(_rows) -> None:
    _rows.append(_row(symbol="US500m"))
    guard.check_repeat("EURUSDm")


def test_refusals_and_closes_do_not_count(_rows) -> None:
    _rows.append(_row(result="refused"))
    _rows.append(_row(action="trading.demo.flatten", symbol="EURUSDm"))
    guard.check_repeat("EURUSDm")


def test_limit_two_allows_two_and_refuses_the_third(_rows, monkeypatch) -> None:
    monkeypatch.setenv(guard.MAX_ORDERS_ENV, "2")
    _rows.append(_row(order_ticket=1001))
    guard.check_repeat("EURUSDm")
    _rows.append(_row(order_ticket=1002))
    with pytest.raises(guard.RepeatGuardRefused) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.count == 2
    assert excinfo.value.earliest_order_ticket == 1001


def test_default_guard_refuses_a_second_order_on_one_symbol_inside_15_minutes(
    _rows,
) -> None:
    """The shipped defaults: one order per symbol per 15 minutes."""
    _rows.append(_row(minutes_ago=14.0, order_ticket=3001))
    with pytest.raises(guard.RepeatGuardRefused) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.window_seconds == 900.0
    assert excinfo.value.max_orders == 1
    assert excinfo.value.count == 1
    assert excinfo.value.earliest_order_ticket == 3001


@pytest.mark.parametrize("raw", ["0", "-1"])
def test_max_below_one_is_refused_as_invalid_configuration(_rows, monkeypatch, raw) -> None:
    """A limit below 1 would loosen the guard, so it is an invalid setting."""
    monkeypatch.setenv(guard.MAX_ORDERS_ENV, raw)
    with pytest.raises(guard.RepeatGuardConfigError) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.code == "executor_repeat_guard_misconfigured"
    assert excinfo.value.variable == guard.MAX_ORDERS_ENV


@pytest.mark.parametrize("raw", ["0", "60", "899"])
def test_window_below_900_is_refused_as_invalid_configuration(_rows, monkeypatch, raw) -> None:
    """A window shorter than 900 s would loosen the guard, so it is refused."""
    monkeypatch.setenv(guard.REPEAT_WINDOW_ENV, raw)
    with pytest.raises(guard.RepeatGuardConfigError) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.code == "executor_repeat_guard_misconfigured"
    assert excinfo.value.variable == guard.REPEAT_WINDOW_ENV


def test_non_numeric_setting_is_refused_as_invalid_configuration(_rows, monkeypatch) -> None:
    """A typo must fail closed, not fall back to a number nobody chose."""
    monkeypatch.setenv(guard.MAX_ORDERS_ENV, "two")
    with pytest.raises(guard.RepeatGuardConfigError) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.variable == guard.MAX_ORDERS_ENV


def test_a_tighter_setting_is_accepted(_rows, monkeypatch) -> None:
    """A longer window and a higher limit are allowed: they only tighten."""
    monkeypatch.setenv(guard.MAX_ORDERS_ENV, "2")
    monkeypatch.setenv(guard.REPEAT_WINDOW_ENV, "1800")
    _rows.append(_row(minutes_ago=20.0, order_ticket=4001))
    _rows.append(_row(minutes_ago=10.0, order_ticket=4002))
    with pytest.raises(guard.RepeatGuardRefused) as excinfo:
        guard.check_repeat("EURUSDm")
    assert excinfo.value.window_seconds == 1800.0
    assert excinfo.value.max_orders == 2
    assert excinfo.value.count == 2
    assert excinfo.value.earliest_order_ticket == 4001


def test_misconfigured_guard_refuses_at_the_route_before_the_terminal(
    _rows, monkeypatch
) -> None:
    """The dispatch route answers 409 and touches no terminal when a setting loosens."""
    monkeypatch.setenv(guard.REPEAT_WINDOW_ENV, "60")

    def _no_terminal(_mt5):
        raise AssertionError("the terminal was attached despite an invalid setting")

    monkeypatch.setattr(mt5_executor_terminal, "initialize_executor_terminal", _no_terminal)
    client = _client()
    response = client.post("/trading/governed/dispatch", json=_dispatch_body())
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "executor_repeat_guard_misconfigured"
    assert detail["variable"] == guard.REPEAT_WINDOW_ENV
    assert detail["broker_calls"] == 0
    assert detail["terminal_attached"] is False


def test_repeat_refusal_is_before_the_terminal(_rows, monkeypatch) -> None:
    _rows.append(_row(order_ticket=1001))

    def _no_terminal(_mt5):
        raise AssertionError("the terminal was attached despite a repeat refusal")

    monkeypatch.setattr(mt5_executor_terminal, "initialize_executor_terminal", _no_terminal)
    client = _client()
    response = client.post("/trading/governed/dispatch", json=_dispatch_body())
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "executor_repeat_refused"
    assert detail["symbol"] == "EURUSDm"
    assert detail["window_seconds"] == 900.0
    assert detail["count"] == 1
    assert detail["earliest_order_ticket"] == 1001
    assert detail["broker_calls"] == 0
    assert detail["terminal_attached"] is False
