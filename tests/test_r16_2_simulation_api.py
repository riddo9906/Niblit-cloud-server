"""R16.2 — HTTP integration tests for the authenticated simulation surface.

These go through the real application object (routes, bearer auth, request
validation) rather than calling handlers directly, and they run the documented
acceptance scenario exactly as the Market Desk delegate will.
"""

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

ACCEPTED_CYCLE = {
    "symbol": "EURUSDm",
    "side": "long",
    "volume": 0.02,
    "stop_loss": 1.08600,
    "take_profit": 1.08800,
    "entry_bid": 1.08692,
    "entry_ask": 1.08700,
    "exit_bid": 1.08810,
    "exit_ask": 1.08820,
    "outcome": "target",
    "idempotency_key": "acceptance-target-0001",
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


def test_simulation_routes_require_the_operator_token(client):
    response = client.get("/trading/sim/status")
    assert response.status_code in (401, 403)


def test_status_declares_simulation_and_no_broker(client):
    body = client.get("/trading/sim/status", headers=HEADERS).json()
    assert body["environment"] == "niblit-local-simulation"
    assert body["simulated"] is True
    assert body["broker_connected"] is False
    assert body["live_trading"] is False
    assert "EURUSDm" in body["symbols"]


def test_instruments_come_from_recorded_broker_facts(client):
    body = client.get("/trading/sim/instruments", headers=HEADERS).json()
    table = {row["symbol"]: row for row in body["instruments"]}
    assert table["EURUSDm"]["contract_size"] == 100_000.0
    assert table["EURUSDm"]["volume_step"] == 0.01
    assert table["USDJPYm"]["point"] == 0.001
    assert all("metatrader5" in row["source"] for row in table.values())


def test_unknown_symbol_is_refused(client):
    response = client.post("/trading/sim/quote", headers=HEADERS,
                           json={"symbol": "XAUUSDm", "bid": 1.0, "ask": 1.1})
    assert response.status_code == 400
    assert "unknown_simulation_symbol" in response.json()["detail"]


def test_permit_then_order_lifecycle(client):
    quote = client.post("/trading/sim/quote", headers=HEADERS,
                        json={"symbol": "EURUSDm", "bid": 1.08692, "ask": 1.08700})
    assert quote.status_code == 200

    pretrade = client.post("/trading/sim/pretrade", headers=HEADERS, json={
        "symbol": "EURUSDm", "side": "long", "volume": 0.02, "stop_loss": 1.08600,
        "volatility_atr_price": 0.00018, "volatility_measure": "atr14_5m",
        "volatility_source": "test_bars", "volatility_observed_at": time.time(),
    }).json()
    permit = pretrade["permit"]
    assert permit["permitted"] is True
    assert permit["execution_authorized"] is False

    order = client.post("/trading/sim/order", headers=HEADERS, json={
        "permit_id": permit["permit_id"], "idempotency_key": "http-order-0001",
        "symbol": "EURUSDm", "side": "long", "volume": 0.02,
        "stop_loss": 1.08600, "take_profit": 1.08800,
    }).json()
    assert order["order"]["status"] == "filled"
    assert order["order"]["broker_order_submitted"] is False


def test_order_without_a_real_permit_is_refused(client):
    client.post("/trading/sim/quote", headers=HEADERS,
                json={"symbol": "EURUSDm", "bid": 1.08692, "ask": 1.08700})
    response = client.post("/trading/sim/order", headers=HEADERS, json={
        "permit_id": "permit-" + "0" * 24, "idempotency_key": "forged-order-0001",
        "symbol": "EURUSDm", "side": "long", "volume": 0.02, "stop_loss": 1.08600,
    })
    assert response.status_code == 409
    assert "permit_refused" in response.json()["detail"]


def test_acceptance_cycle_reaches_close_and_reconciles(client):
    body = client.post("/trading/sim/cycle", headers=HEADERS, json=ACCEPTED_CYCLE).json()
    assert body["simulated"] is True
    assert "observation" in body["steps"]
    assert "risk_permitted" in body["steps"]
    assert "simulated_acknowledgement" in body["steps"]
    assert "closed_by_take_profit" in body["steps"]
    assert "reconciled" in body["steps"]
    assert body["order"]["status"] == "closed"
    assert body["closed"][0]["realized_pnl"] == pytest.approx(2.00, abs=1e-6)
    assert body["reconcile"]["matched"] is True
    assert body["account"]["balance"] == pytest.approx(10_002.00, abs=1e-6)


def test_rejected_cycle_creates_no_order(client):
    scenario = {**ACCEPTED_CYCLE, "stop_loss": 0.98700, "idempotency_key": "acceptance-reject-0001"}
    body = client.post("/trading/sim/cycle", headers=HEADERS, json=scenario).json()
    assert "risk_rejected" in body["steps"]
    assert body["order"] is None
    assert body["permit"]["permitted"] is False
    assert body["permit"]["permitted_volume"] == 0.0
    assert body["reconcile"]["matched"] is True


def test_cycle_can_hold_a_position_open(client):
    scenario = {**ACCEPTED_CYCLE, "exit_bid": 1.08710, "exit_ask": 1.08720,
                "outcome": "hold", "idempotency_key": "acceptance-hold-0001"}
    body = client.post("/trading/sim/cycle", headers=HEADERS, json=scenario).json()
    assert "position_held_open" in body["steps"]
    assert body["account"]["open_positions"] == 1


def test_cycle_is_idempotent(client):
    first = client.post("/trading/sim/cycle", headers=HEADERS, json=ACCEPTED_CYCLE).json()
    second = client.post("/trading/sim/cycle", headers=HEADERS, json=ACCEPTED_CYCLE).json()
    assert first["order"]["order_id"] == second["order"]["order_id"]
    # The second cycle reuses the same order; it must not create a second position.
    assert second["duplicate"] is True


def test_events_endpoint_exposes_the_audit_chain(client):
    client.post("/trading/sim/cycle", headers=HEADERS, json=ACCEPTED_CYCLE)
    events = client.get("/trading/sim/events?limit=50", headers=HEADERS).json()["events"]
    assert events
    assert all(event["environment"] == "niblit-local-simulation" for event in events)
    assert all(event["event_hash"] for event in events)
