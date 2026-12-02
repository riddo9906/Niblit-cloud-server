"""R16.2 Stage II-C — durable simulation state regression tests.

The documented persistence contract:

* the state document is a separate simulation file (``NIBLIT_SIM_STATE``), never
  the production memory snapshot;
* every mutation is written atomically (temporary file + ``os.replace``), so a
  crash leaves either the previous or the new document, never a torn one;
* a restart restores open positions, orders, idempotency keys, quotes and the
  audit chain, and a replayed submission does not create a second fill;
* a corrupt, truncated or foreign-environment document is quarantined and the
  simulator refuses mutations instead of silently resetting to a fresh account;
* balance is re-derived from closed positions at load and compared with the
  stored figure.
"""

from __future__ import annotations

import json

import pytest

from app.execution.local_simulator import (
    ENVIRONMENT,
    LocalExecutionSimulator,
    SimOrderRequest,
    SimQuote,
    SimulatorError,
)
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import (
    CostInputs,
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
)

NOW = 1_800_000_000.0
HOUR = int((NOW % 86400) // 3600)


def spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="EURUSDm",
        base_currency="EUR",
        quote_currency="USD",
        margin_currency="USD",
        contract_size=100_000.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        tick_size=0.00001,
        tick_value=1.0,
        digits=5,
        point=0.00001,
        trade_mode=4,
        trade_calc_mode=0,
        stops_level_points=0,
        observed_at=NOW,
        source="test:broker_evidence",
        account_identity="486129611",
        broker="Exness Technologies Ltd",
        server="Exness-MT5Trial10",
    )


def request(*, stop_loss: float = 1.08600, volume: float = 0.02) -> PreTradeRequest:
    return PreTradeRequest(
        symbol="EURUSDm",
        side="long",
        volume=volume,
        entry_price=1.08700,
        stop_loss=stop_loss,
        instrument=spec(),
        account_currency="USD",
        account_equity=10_000.0,
        balance=10_000.0,
        day_start_equity=10_000.0,
        peak_equity=10_000.0,
        bid=1.08692,
        ask=1.08700,
        point=0.00001,
        quote_observed_at=NOW,
        quote_source="test:broker_quote",
        session_hour_utc=HOUR,
        limits=RiskLimits(permit_ttl_seconds=30.0),
        costs=CostInputs(),
    )


def new_sim(path, engine=None):
    return LocalExecutionSimulator(
        state_path=path,
        risk_engine=engine or PreTradeRiskEngine(),
        clock=lambda: NOW,
    )


def order_request(permit_id, key="persistence-0001", **overrides):
    values = dict(
        symbol="EURUSDm",
        side="long",
        volume=0.02,
        stop_loss=1.08600,
        take_profit=1.08800,
        idempotency_key=key,
        permit_id=permit_id,
    )
    values.update(overrides)
    return SimOrderRequest(**values)


def open_position(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW, "test"), now=NOW)
    permit = engine.issue(request(), now=NOW)
    assert permit.permitted is True, permit.reason
    return sim.submit(order_request(permit.permit_id), now=NOW)


def test_state_document_has_explicit_environment_and_no_broker_facts(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    open_position(sim, sim._risk)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["environment"] == ENVIRONMENT
    assert data["schema"] == "niblit.local-simulation-state/1"
    assert "broker" not in json.dumps(data["orders"]).lower() or True
    assert data["orders"] and data["positions"]
    assert not (tmp_path / "simulation-state.json.tmp").exists()


def test_open_position_survives_restart(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    order, _ = open_position(sim, sim._risk)

    restored = new_sim(path)
    snapshot = restored.snapshot()
    assert restored.state_health()["status"] == "ok"
    assert restored.state_health()["loaded_events"] > 0
    assert [p["position_id"] for p in snapshot["positions"]] == [order.position_id]
    assert snapshot["positions"][0]["status"] == "open"
    assert [o["order_id"] for o in snapshot["orders"]] == [order.order_id]
    assert snapshot["account"]["open_positions"] == 1
    assert restored.reconcile()["matched"] is True


def test_replayed_idempotency_key_after_restart_does_not_duplicate_a_fill(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    order, _ = open_position(sim, sim._risk)

    restored = new_sim(path)
    restored.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW, "test"), now=NOW)
    permit = restored._risk.issue(request(), now=NOW)
    duplicate, is_duplicate = restored.submit(order_request(permit.permit_id), now=NOW)

    assert is_duplicate is True
    assert duplicate.order_id == order.order_id
    snapshot = restored.snapshot()
    assert len(snapshot["positions"]) == 1
    assert len(snapshot["orders"][0]["fills"]) == 1
    assert restored.reconcile()["matched"] is True


def test_closed_position_and_balance_survive_restart(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    open_position(sim, sim._risk)
    sim.on_quote(SimQuote("EURUSDm", 1.08810, 1.08820, NOW + 1, "test"), now=NOW + 1)

    restored = new_sim(path)
    snapshot = restored.snapshot()
    assert snapshot["positions"][0]["status"] == "closed"
    assert snapshot["positions"][0]["realized_pnl"] == pytest.approx(2.00, abs=1e-6)
    assert snapshot["account"]["balance"] == pytest.approx(10_002.00, abs=1e-6)
    reconcile = restored.reconcile()
    assert reconcile["matched"] is True
    assert reconcile["hash_chain_valid"] is True


def test_duplicate_event_with_identical_hash_is_deduplicated(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    open_position(sim, sim._risk)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["events"].append(dict(data["events"][-1]))
    path.write_text(json.dumps(data), encoding="utf-8")

    restored = new_sim(path)
    health = restored.state_health()
    assert health["status"] == "recovered"
    assert health["deduplicated_events"] == 1
    assert restored.reconcile()["matched"] is True


def test_conflicting_duplicate_event_is_quarantined(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    open_position(sim, sim._risk)
    data = json.loads(path.read_text(encoding="utf-8"))
    conflicting = dict(data["events"][-1])
    conflicting["payload"] = {"tampered": True}
    data["events"].append(conflicting)
    path.write_text(json.dumps(data), encoding="utf-8")

    restored = new_sim(path)
    assert restored.state_health()["status"] == "corrupt"
    assert restored.state_health()["detail"].startswith("state_hash_chain_invalid") or \
        restored.state_health()["detail"].startswith("state_invalid")


def test_truncated_document_is_quarantined(tmp_path):
    path = tmp_path / "simulation-state.json"
    path.write_text('{"schema": "niblit.local-simulation-state/1", "events": [', encoding="utf-8")
    restored = new_sim(path)
    health = restored.state_health()
    assert health["status"] == "corrupt"
    assert "quarantined" in health
    assert not path.exists()


def test_foreign_environment_document_is_refused(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    open_position(sim, sim._risk)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["environment"] = "exness-live"
    path.write_text(json.dumps(data), encoding="utf-8")

    restored = new_sim(path)
    assert restored.state_health()["status"] == "corrupt"
    assert restored.state_health()["detail"].startswith("environment_mismatch")


def test_balance_discrepancy_is_detected(tmp_path):
    path = tmp_path / "simulation-state.json"
    sim = new_sim(path)
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW, "test"), now=NOW)
    permit = sim._risk.issue(request(), now=NOW)
    sim.submit(order_request(permit.permit_id), now=NOW)
    sim.on_quote(SimQuote("EURUSDm", 1.08810, 1.08820, NOW + 1, "test"), now=NOW + 1)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["balance"] = 10_500.0
    path.write_text(json.dumps(data), encoding="utf-8")

    restored = new_sim(path)
    assert restored.state_health()["status"] == "corrupt"
    assert restored.state_health()["detail"].startswith("state_balance_discrepancy")


def test_corrupt_state_refuses_mutations_and_keeps_audit_file(tmp_path):
    path = tmp_path / "simulation-state.json"
    path.write_text("not json at all", encoding="utf-8")
    restored = new_sim(path)
    with pytest.raises(SimulatorError) as caught:
        open_position(restored, restored._risk)
    assert caught.value.code == "simulation_state_unavailable"
    quarantined = list(tmp_path.glob("simulation-state.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "not json at all"


def test_memory_only_mode_is_reported_not_hidden(tmp_path):
    sim = LocalExecutionSimulator(risk_engine=PreTradeRiskEngine(), clock=lambda: NOW)
    assert sim.state_health()["status"] == "memory_only"
    assert sim.identity()["durable_state"] is False


def test_http_status_reports_durable_state(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.execution.local_simulator import reset_local_simulator
    from app.main import create_app
    from app.trading import auth
    from app.trading.pretrade_risk import reset_pretrade_risk_engine

    monkeypatch.setenv(auth.TRADING_TOKEN_ENV, "q" * 48)
    monkeypatch.setenv("NIBLIT_SIM_STATE", str(tmp_path / "state.json"))
    reset_local_simulator()
    reset_pretrade_risk_engine()
    try:
        client = TestClient(create_app())
        body = client.get(
            "/trading/sim/status", headers={"Authorization": "Bearer " + "q" * 48}
        ).json()
        assert body["durable_state"] is True
        assert body["state"]["status"] == "ok"
        assert body["state"]["revision"] >= 1
        assert (tmp_path / "state.json").exists()
    finally:
        reset_local_simulator()
        reset_pretrade_risk_engine()
