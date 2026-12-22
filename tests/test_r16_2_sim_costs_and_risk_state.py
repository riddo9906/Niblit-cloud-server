"""R16.2 follow-up: simulator cost accounting and durable risk state."""

from __future__ import annotations

import pytest

from app.execution.local_simulator import LocalExecutionSimulator, SimOrderRequest, SimQuote
from app.trading import sim_api
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import CostInputs, PreTradeRequest, PreTradeRiskEngine, RiskLimits

NOW = 1_800_000_000.0
HOUR = int((NOW % 86400) // 3600)


def make_spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="EURUSDm", base_currency="EUR", quote_currency="USD", margin_currency="USD",
        contract_size=100_000.0, volume_min=0.01, volume_max=100.0, volume_step=0.01,
        tick_size=0.00001, tick_value=1.0, digits=5, point=0.00001,
        trade_mode=4, trade_calc_mode=0, stops_level_points=0,
        observed_at=NOW, source="test:broker_evidence",
    )


def make_request(now: float, **overrides) -> PreTradeRequest:
    values = dict(
        symbol="EURUSDm", side="long", volume=0.02, entry_price=1.08700, stop_loss=1.08600,
        instrument=make_spec(), account_currency="USD", account_equity=10_000.0,
        balance=10_000.0, day_start_equity=10_000.0, peak_equity=10_000.0,
        bid=1.08692, ask=1.08700, point=0.00001,
        quote_observed_at=now, quote_source="test:broker_quote",
        session_hour_utc=int((now % 86400) // 3600), trading_day_open=True, limits=RiskLimits(),
    )
    values.update(overrides)
    return PreTradeRequest(**values)


def costs() -> CostInputs:
    return CostInputs(
        commission_per_lot=5.0, commission_source="test:schedule",
        financing_per_lot_per_day=2.0, financing_source="test:schedule",
    )


def open_position(sim, engine, now: float, key: str, request_now: float | None = None) -> str:
    request_now = now if request_now is None else request_now
    permit = engine.issue(make_request(request_now, costs=costs()), now=request_now)
    assert permit.permitted
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, now), now=now)
    order, duplicate = sim.submit(
        SimOrderRequest(
            symbol="EURUSDm", side="long", volume=0.02, stop_loss=1.08600, take_profit=1.08800,
            idempotency_key=key, permit_id=permit.permit_id, submitted_by="test-operator",
        ),
        now=now,
    )
    assert duplicate is False
    assert order.position_id
    return order.position_id


def test_closed_position_charges_commission_and_prorated_financing():
    clock = {"now": NOW}
    engine = PreTradeRiskEngine()
    sim = LocalExecutionSimulator(starting_balance=10_000.0, risk_engine=engine, clock=lambda: clock["now"])
    position_id = open_position(sim, engine, NOW, "cost-run-0001")

    clock["now"] = NOW + 12 * 3600
    closed = sim.close_position(position_id)
    assert closed.gross_pnl == pytest.approx(-0.16, abs=1e-9)
    assert closed.commission_cost == pytest.approx(0.10, abs=1e-9)
    assert closed.financing_cost == pytest.approx(0.02, abs=1e-9)
    assert closed.realized_pnl == pytest.approx(-0.28, abs=1e-9)
    assert closed.costs_status == "complete"
    account = sim.account()
    assert account["balance"] == pytest.approx(9_999.72, abs=1e-9)
    assert account["costs_paid"] == pytest.approx(0.12, abs=1e-9)
    reconcile = sim.reconcile()
    assert reconcile["matched"] is True


def test_unconfigured_costs_charge_nothing_and_report_missing():
    engine = PreTradeRiskEngine()
    sim = LocalExecutionSimulator(starting_balance=10_000.0, risk_engine=engine, clock=lambda: NOW)
    permit = engine.issue(make_request(NOW), now=NOW)
    assert permit.permitted
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW), now=NOW)
    order, _ = sim.submit(
        SimOrderRequest(
            symbol="EURUSDm", side="long", volume=0.02, stop_loss=1.08600, take_profit=1.08800,
            idempotency_key="nocost-run-0001", permit_id=permit.permit_id,
        ),
        now=NOW,
    )
    closed = sim.close_position(order.position_id or "")
    assert closed.realized_pnl == pytest.approx(-0.16, abs=1e-9)
    assert closed.commission_cost == 0.0
    assert closed.financing_cost == 0.0
    assert closed.costs_status == "incomplete"
    assert set(closed.costs_missing) == {"commission_per_lot", "financing_per_lot_per_day"}


def test_daily_and_peak_equity_follow_trades_and_roll_at_utc_midnight():
    clock = {"now": NOW}
    engine = PreTradeRiskEngine()
    sim = LocalExecutionSimulator(starting_balance=10_000.0, risk_engine=engine, clock=lambda: clock["now"])

    first = open_position(sim, engine, NOW, "risk-run-0001", request_now=NOW)
    clock["now"] = NOW + 60
    sim.on_quote(SimQuote("EURUSDm", 1.08800, 1.08808, clock["now"]), now=clock["now"])
    account = sim.account()
    assert account["balance"] == pytest.approx(10_001.9, abs=1e-3)
    assert account["day_start_equity"] == pytest.approx(10_000.0, abs=1e-9)
    assert account["peak_equity"] == pytest.approx(10_001.9, abs=1e-3)
    assert first

    next_day = NOW + 25 * 3600
    clock["now"] = next_day
    account = sim.account()
    assert account["day_start_equity"] == pytest.approx(10_001.9, abs=1e-3)
    assert account["peak_equity"] == pytest.approx(10_001.9, abs=1e-3)
    assert account["risk_day"] == "2027-01-16"

    second = open_position(sim, engine, next_day, "risk-run-0002", request_now=next_day)
    clock["now"] = next_day + 60
    sim.close_position(second)
    account = sim.account()
    assert account["balance"] == pytest.approx(10_001.64, abs=1e-3)
    assert account["day_start_equity"] == pytest.approx(10_001.9, abs=1e-3)
    assert account["peak_equity"] == pytest.approx(10_001.9, abs=1e-3)


def test_cost_and_risk_state_survive_reopen(tmp_path):
    state = tmp_path / "sim-state.json"
    clock = {"now": NOW}
    engine = PreTradeRiskEngine()
    sim = LocalExecutionSimulator(
        starting_balance=10_000.0, risk_engine=engine, clock=lambda: clock["now"], state_path=state,
    )
    position_id = open_position(sim, engine, NOW, "persist-run-0001")
    clock["now"] = NOW + 24 * 3600
    sim.close_position(position_id)
    before = sim.account()

    reopened = LocalExecutionSimulator(
        starting_balance=10_000.0, risk_engine=PreTradeRiskEngine(), clock=lambda: clock["now"], state_path=state,
    )
    after = reopened.account()
    assert after["balance"] == pytest.approx(before["balance"], abs=1e-9)
    assert after["costs_paid"] == pytest.approx(before["costs_paid"], abs=1e-9)
    assert after["day_start_equity"] == pytest.approx(before["day_start_equity"], abs=1e-9)
    assert after["peak_equity"] == pytest.approx(before["peak_equity"], abs=1e-9)
    closed = [p for p in reopened.snapshot()["positions"] if p["position_id"] == position_id][0]
    assert closed["commission_cost"] == pytest.approx(0.10, abs=1e-9)
    assert closed["financing_cost"] == pytest.approx(0.04, abs=1e-9)
    assert reopened.reconcile()["matched"] is True


def test_pretrade_body_uses_simulator_day_start_and_peak(monkeypatch):
    clock = {"now": NOW}
    engine = PreTradeRiskEngine()
    sim = LocalExecutionSimulator(starting_balance=10_000.0, risk_engine=engine, clock=lambda: clock["now"])
    open_position(sim, engine, NOW, "body-run-0001")
    clock["now"] = NOW + 60
    sim.on_quote(SimQuote("EURUSDm", 1.08800, 1.08808, clock["now"]), now=clock["now"])
    monkeypatch.setattr(sim_api, "get_local_simulator", lambda: sim)
    body = sim_api.PretradeBody(symbol="EURUSDm", side="long", volume=0.02, stop_loss=1.08700)
    request = sim_api._pretrade_body(body, bid=1.08800, ask=1.08808, observed_at=clock["now"])
    assert request.day_start_equity == pytest.approx(10_000.0, abs=1e-9)
    assert request.peak_equity == pytest.approx(10_001.9, abs=1e-3)
