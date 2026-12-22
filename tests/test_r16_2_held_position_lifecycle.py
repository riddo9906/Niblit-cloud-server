"""Held simulated position lifecycle: enter holds, mark updates or closes, operator close."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.execution.local_simulator import reset_local_simulator
from app.main import create_app
from app.trading import auth
from app.trading.pretrade_risk import reset_pretrade_risk_engine

TOKEN = "s" * 48
HEADERS = {"Authorization": "Bearer " + TOKEN}

ENTER = {
    "symbol": "EURUSDm",
    "side": "long",
    "volume": 0.02,
    "stop_loss": 1.08600,
    "take_profit": 1.08800,
    "bid": 1.08692,
    "ask": 1.08700,
    "idempotency_key": "held-enter-0001",
    "volatility_atr_price": 0.00018,
    "volatility_measure": "atr14_5m",
    "volatility_source": "test_bars",
    "volatility_observed_at": time.time(),
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(auth.TRADING_TOKEN_ENV, TOKEN)
    reset_local_simulator()
    reset_pretrade_risk_engine()
    yield TestClient(create_app())
    reset_local_simulator()
    reset_pretrade_risk_engine()


def _enter(client, **overrides):
    body = {**ENTER, **overrides}
    response = client.post("/trading/sim/enter", headers=HEADERS, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_enter_holds_position_open_and_reconciles(client):
    body = _enter(client)
    assert body["simulated"] is True
    assert body["environment"] == "niblit-local-simulation"
    assert "position_opened" in body["steps"]
    assert body["order"]["status"] == "filled"
    assert body["position"]["status"] == "open"
    assert body["position"]["entry_price"] == pytest.approx(1.08700)
    assert body["account"]["open_positions"] == 1
    assert body["reconcile"]["matched"] is True


def test_second_entry_is_refused_while_position_is_open(client):
    _enter(client)
    body = _enter(client, idempotency_key="held-enter-0002")
    assert body["permit"]["permitted"] is False
    assert body["order"] is None
    assert body["position"] is None
    failed = [check["name"] for check in body["permit"]["permits"] if check["passed"] is False]
    assert "instrument_position_count" in failed
    assert "max_positions_in_instrument_reached" in body["permit"]["detail"]
    assert body["account"]["open_positions"] == 1
    assert body["reconcile"]["matched"] is True


def test_mark_keeps_position_open_and_updates_mark(client):
    opened = _enter(client)
    position_id = opened["position"]["position_id"]
    response = client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": position_id, "symbol": "EURUSDm", "bid": 1.08695, "ask": 1.08700,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["position"]["status"] == "open"
    assert body["closed_now"] is False
    assert body["position"]["marks"] == 1
    assert body["position"]["last_mark"] == pytest.approx(1.08695)
    assert body["position"]["unrealized_pnl"] == pytest.approx(-0.10, abs=1e-6)
    assert body["account"]["open_positions"] == 1
    assert body["reconcile"]["matched"] is True


def test_mark_closes_on_stop_loss(client):
    opened = _enter(client)
    position_id = opened["position"]["position_id"]
    response = client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": position_id, "symbol": "EURUSDm", "bid": 1.08590, "ask": 1.08598,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["closed_now"] is True
    assert body["position"]["status"] == "closed"
    assert body["position"]["close_reason"] == "simulated_stop_loss"
    assert body["position"]["exit_price"] == pytest.approx(1.08600)
    assert body["position"]["realized_pnl"] == pytest.approx(-2.00, abs=1e-6)
    assert body["account"]["balance"] == pytest.approx(9998.00, abs=1e-6)
    assert body["account"]["open_positions"] == 0
    assert body["reconcile"]["matched"] is True


def test_mark_closes_on_take_profit(client):
    opened = _enter(client)
    position_id = opened["position"]["position_id"]
    body = client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": position_id, "symbol": "EURUSDm", "bid": 1.08810, "ask": 1.08820,
    }).json()
    assert body["closed_now"] is True
    assert body["position"]["close_reason"] == "simulated_take_profit"
    assert body["position"]["exit_price"] == pytest.approx(1.08800)
    assert body["position"]["realized_pnl"] == pytest.approx(2.00, abs=1e-6)
    assert body["reconcile"]["matched"] is True


def test_manual_close_uses_last_quote_and_closes_position(client):
    opened = _enter(client)
    position_id = opened["position"]["position_id"]
    client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": position_id, "symbol": "EURUSDm", "bid": 1.08695, "ask": 1.08700,
    })
    response = client.post("/trading/sim/close", headers=HEADERS,
                           json={"position_id": position_id})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["simulated"] is True
    assert body["position"]["status"] == "closed"
    assert body["position"]["close_reason"] == "operator_close"
    assert body["position"]["exit_price"] == pytest.approx(1.08695)
    assert body["position"]["realized_pnl"] == pytest.approx(-0.10, abs=1e-6)
    assert body["account"]["open_positions"] == 0
    assert body["reconcile"]["matched"] is True

    again = client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": position_id, "symbol": "EURUSDm", "bid": 1.08695, "ask": 1.08700,
    })
    assert again.status_code == 409
    assert "position_not_open" in again.json()["detail"]


def test_mark_unknown_position_is_refused(client):
    response = client.post("/trading/sim/mark", headers=HEADERS, json={
        "position_id": "pos-missing", "symbol": "EURUSDm", "bid": 1.08695, "ask": 1.08700,
    })
    assert response.status_code == 409
    assert "unknown_position" in response.json()["detail"]


def test_after_close_a_new_entry_is_permitted_again(client):
    opened = _enter(client)
    position_id = opened["position"]["position_id"]
    client.post("/trading/sim/close", headers=HEADERS, json={"position_id": position_id})
    second = _enter(client, idempotency_key="held-enter-0003")
    assert second["permit"]["permitted"] is True
    assert second["position"]["status"] == "open"
    assert second["account"]["open_positions"] == 1
    assert second["reconcile"]["matched"] is True
