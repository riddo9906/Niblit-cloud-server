"""R16.2 — local execution simulator lifecycle, isolation and accounting.

These tests exercise the downstream architecture with a real server-issued
permit, a real quote stream and real arithmetic. Nothing here pretends to be a
broker: the module under test cannot import or reach one, and every record it
emits carries the simulation environment identity.
"""

from __future__ import annotations

import ast
import inspect
import json
from dataclasses import replace

import pytest

from app.execution import local_simulator
from app.execution.local_simulator import (
    ENVIRONMENT,
    REASON_IDEMPOTENCY_CONFLICT,
    REASON_INVALID_PROTECTION,
    REASON_NO_QUOTE,
    REASON_REJECTED_PERMIT,
    REASON_STALE_QUOTE,
    STATUS_CLOSED,
    STATUS_FILLED,
    STATUS_PARTIALLY_FILLED,
    LocalExecutionSimulator,
    SimOrderRequest,
    SimQuote,
    SimulatorError,
)
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import (
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
)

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


def make_request(**overrides) -> PreTradeRequest:
    values = dict(
        symbol="EURUSDm", side="long", volume=0.02, entry_price=1.08700, stop_loss=1.08600,
        instrument=make_spec(), account_currency="USD", account_equity=10_000.0,
        balance=10_000.0, day_start_equity=10_000.0, peak_equity=10_000.0,
        bid=1.08692, ask=1.08700, point=0.00001,
        quote_observed_at=NOW, quote_source="test:broker_quote",
        session_hour_utc=HOUR, trading_day_open=True, limits=RiskLimits(),
    )
    values.update(overrides)
    return PreTradeRequest(**values)


@pytest.fixture
def engine() -> PreTradeRiskEngine:
    return PreTradeRiskEngine()


@pytest.fixture
def sim(tmp_path, engine) -> LocalExecutionSimulator:
    return LocalExecutionSimulator(
        starting_balance=10_000.0,
        account_currency="USD",
        journal_path=tmp_path / "sim-journal.jsonl",
        risk_engine=engine,
        clock=lambda: NOW,
    )


def permit_id(engine, **overrides) -> str:
    return engine.issue(make_request(**overrides), now=NOW).permit_id


def order_request(permit: str, **overrides) -> SimOrderRequest:
    values = dict(
        symbol="EURUSDm", side="long", volume=0.02, stop_loss=1.08600,
        take_profit=1.08800, idempotency_key="acceptance-run-0001",
        permit_id=permit, submitted_by="test-operator",
    )
    values.update(overrides)
    return SimOrderRequest(**values)


# ── identity and isolation ──────────────────────────────────────────────────


def test_simulator_identifies_itself_and_denies_broker_access(sim):
    identity = sim.identity()
    assert identity["environment"] == ENVIRONMENT == "niblit-local-simulation"
    assert identity["simulated"] is True
    assert identity["broker_connected"] is False
    assert identity["live_trading"] is False
    assert "No broker" in identity["statement"]


def test_module_cannot_reach_a_broker():
    """No broker transport may be importable from the simulator module."""
    tree = ast.parse(inspect.getsource(local_simulator))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    forbidden_roots = {"MetaTrader5", "app.trading.market_adapter", "app.trading.freqtrade_adapter",
                       "app.trading.broker_evidence", "app.trading.execution"}
    assert not {module for module in imported if module.split(".")[0] in {"MetaTrader5", "mt5"}}
    for module in imported:
        assert not any(module == bad or module.startswith(bad + ".") for bad in forbidden_roots), module
    calls = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert not calls & {"order_send", "order_check"}


def test_every_record_carries_simulation_identity(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    order, _ = sim.submit(order_request(permit_id(engine)), now=NOW)
    assert order.to_dict()["simulated"] is True
    assert order.to_dict()["broker_order_submitted"] is False
    snapshot = sim.snapshot()
    assert snapshot["environment"] == ENVIRONMENT
    assert all(event["environment"] == ENVIRONMENT for event in sim.events())


# ── happy path ──────────────────────────────────────────────────────────────


def test_accepted_order_fills_and_opens_a_position(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    order, duplicate = sim.submit(order_request(permit_id(engine)), now=NOW)
    assert duplicate is False
    assert order.status == STATUS_FILLED
    assert order.fills[0].price == pytest.approx(1.08700, abs=1e-9)
    assert order.filled_volume == pytest.approx(0.02, abs=1e-9)
    assert order.position_id

    snapshot = sim.snapshot()
    assert len(snapshot["positions"]) == 1
    position = snapshot["positions"][0]
    assert position["status"] == "open"
    assert position["entry_price"] == pytest.approx(1.08700, abs=1e-9)
    assert snapshot["account"]["balance"] == pytest.approx(10_000.0, abs=1e-9)
    assert snapshot["account"]["open_positions"] == 1


def test_order_ids_are_unique_per_idempotency_key(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    first, _ = sim.submit(order_request(permit_id(engine), idempotency_key="run-alpha-0001"), now=NOW)
    second, _ = sim.submit(order_request(permit_id(engine), idempotency_key="run-beta-0002"), now=NOW)
    assert first.order_id != second.order_id


# ── duplicate and idempotency protection ────────────────────────────────────


def test_duplicate_submission_returns_the_original_order(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    request = order_request(permit_id(engine))
    first, duplicate = sim.submit(request, now=NOW)
    again, duplicate_flag = sim.submit(request, now=NOW)
    assert duplicate is False and duplicate_flag is True
    assert again.order_id == first.order_id
    assert len(sim.snapshot()["positions"]) == 1


def test_same_key_with_different_payload_is_a_conflict(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit_id(engine), volume=0.03), now=NOW)
    assert exc.value.code == REASON_IDEMPOTENCY_CONFLICT


# ── authorisation ───────────────────────────────────────────────────────────


def test_forged_permit_is_refused(sim):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request("permit-" + "0" * 24), now=NOW)
    assert exc.value.code == REASON_REJECTED_PERMIT


def test_permit_cannot_be_reused_for_a_second_order(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    permit = permit_id(engine)
    sim.submit(order_request(permit, idempotency_key="run-first"), now=NOW)
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit, idempotency_key="run-second"), now=NOW)
    assert exc.value.code == REASON_REJECTED_PERMIT


def test_permit_stop_must_match_the_order_stop(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit_id(engine), stop_loss=1.08000), now=NOW)
    assert exc.value.code == REASON_REJECTED_PERMIT


def test_permit_volume_must_match_the_order_volume(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit_id(engine), volume=0.03), now=NOW)
    assert exc.value.code == REASON_REJECTED_PERMIT


# ── validation ──────────────────────────────────────────────────────────────


def test_submission_without_a_quote_is_refused(sim, engine):
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit_id(engine)), now=NOW)
    assert exc.value.code == REASON_NO_QUOTE


def test_stale_quote_is_refused(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW - 60))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit_id(engine)), now=NOW)
    assert exc.value.code == REASON_STALE_QUOTE


def test_stop_on_wrong_side_at_fill_time_is_refused(sim, engine):
    # The permit was valid against the evaluated price, but the market moved
    # below the stop before the fill: the order must not be accepted.
    permit = permit_id(engine)
    sim.on_quote(SimQuote("EURUSDm", 1.08545, 1.08550, NOW))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit), now=NOW)
    assert exc.value.code == REASON_INVALID_PROTECTION


def test_short_stop_must_remain_above_the_fill(sim, engine):
    permit = engine.issue(
        make_request(side="short", stop_loss=1.08800, entry_price=1.08692), now=NOW
    ).permit_id
    sim.on_quote(SimQuote("EURUSDm", 1.08850, 1.08860, NOW))
    with pytest.raises(SimulatorError) as exc:
        sim.submit(order_request(permit, side="short", stop_loss=1.08800,
                                 take_profit=1.08600), now=NOW)
    assert exc.value.code == REASON_INVALID_PROTECTION


# ── partial fills ───────────────────────────────────────────────────────────


def test_partial_fill_is_represented(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    order, _ = sim.submit(order_request(permit_id(engine), fill_ratio=0.5), now=NOW)
    assert order.status == STATUS_PARTIALLY_FILLED
    assert order.filled_volume == pytest.approx(0.01, abs=1e-9)
    assert order.remaining_volume == pytest.approx(0.01, abs=1e-9)
    position = sim.snapshot()["positions"][0]
    assert position["volume"] == pytest.approx(0.01, abs=1e-9)


# ── market updates, exits, accounting ───────────────────────────────────────


def test_stop_loss_closes_the_position_at_a_known_loss(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    closed = sim.on_quote(SimQuote("EURUSDm", 1.08590, 1.08595, NOW + 1))
    assert len(closed) == 1
    position = closed[0]
    assert position.status == "closed"
    assert position.close_reason == "simulated_stop_loss"
    # (1.08600 - 1.08700) * 0.02 * 100000 = -2.00
    assert position.realized_pnl == pytest.approx(-2.00, abs=1e-9)
    assert sim.account()["balance"] == pytest.approx(9_998.00, abs=1e-9)
    assert sim.account()["open_positions"] == 0


def test_take_profit_closes_with_profit(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    closed = sim.on_quote(SimQuote("EURUSDm", 1.08810, 1.08815, NOW + 1))
    assert closed[0].close_reason == "simulated_take_profit"
    assert closed[0].realized_pnl == pytest.approx(2.00, abs=1e-9)
    assert sim.account()["balance"] == pytest.approx(10_002.00, abs=1e-9)


def test_mark_to_market_updates_equity_without_closing(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    sim.on_quote(SimQuote("EURUSDm", 1.08740, 1.08745, NOW + 1))
    account = sim.account()
    # (1.08740 - 1.08700) * 0.02 * 100000 = +0.80
    assert account["unrealized_pnl"] == pytest.approx(0.80, abs=1e-9)
    assert account["equity"] == pytest.approx(10_000.80, abs=1e-9)
    assert account["open_positions"] == 1


def test_manual_close_is_recorded(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    order, _ = sim.submit(order_request(permit_id(engine)), now=NOW)
    closed = sim.close_position(order.position_id, now=NOW + 2)
    assert closed.close_reason == "operator_close"
    assert closed.status == STATUS_CLOSED
    assert any(order["status"] == STATUS_CLOSED for order in sim.snapshot()["orders"])


# ── reconciliation and audit ────────────────────────────────────────────────


def test_reconciliation_matches_state_to_events(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    sim.on_quote(SimQuote("EURUSDm", 1.08590, 1.08595, NOW + 1))
    report = sim.reconcile()
    assert report["matched"] is True
    assert report["hash_chain_valid"] is True
    assert report["discrepancies"] == []


def test_reconciliation_detects_a_tampered_event(sim, engine):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    sim._events[-1] = replace(sim._events[-1], payload={"tampered": True})
    report = sim.reconcile()
    assert report["hash_chain_valid"] is False
    assert report["matched"] is False


def test_journal_records_every_event(sim, engine, tmp_path):
    sim.on_quote(SimQuote("EURUSDm", 1.08692, 1.08700, NOW))
    sim.submit(order_request(permit_id(engine)), now=NOW)
    lines = [json.loads(line) for line in (tmp_path / "sim-journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == len(sim.events())
    assert lines[-1]["environment"] == ENVIRONMENT
    kinds = [line["kind"] for line in lines]
    assert "order.acknowledged" in kinds and "position.opened" in kinds


def test_snapshot_reports_no_broker_connection(sim):
    snapshot = sim.snapshot()
    assert snapshot["broker_connected"] is False
    assert snapshot["broker_order_submitted"] is False
    assert snapshot["account"]["simulated"] is True
