"""R16.2 — known-answer tests for the deterministic pre-trade risk engine.

Every expected number is derived by hand from the inputs in the test, not read
back from the engine, so a change in behaviour fails the test rather than
redefining it.
"""

from __future__ import annotations

import math
import time

import pytest

from app.trading.instrument_spec import InstrumentSpec
from app.trading.mt5_governance import HARD_MAX_POSITIONS, HARD_MAX_VOLUME
from app.trading.pretrade_risk import (
    REASON_DAILY_LOSS,
    REASON_DRAWDOWN,
    REASON_EXPOSURE,
    REASON_INSTRUMENT_VOLUME,
    REASON_MAX_POSITIONS,
    REASON_MAX_POSITIONS_INSTRUMENT,
    REASON_MARGIN,
    REASON_MISSING_CONVERSION,
    REASON_PERMITTED,
    REASON_RISK_BUDGET,
    REASON_SESSION_CLOSED,
    REASON_SPREAD_WIDE,
    REASON_STALE_CONVERSION,
    REASON_STALE_QUOTE,
    REASON_COST_UNAVAILABLE,
    REASON_VOLUME_ABOVE_MAXIMUM,
    ConversionInput,
    CostInputs,
    PositionExposure,
    PreTradeError,
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
)

NOW = 1_800_000_000.0  # 2027-01-15 08:00:00 UTC
HOUR = int((NOW % 86400) // 3600)


def make_spec(symbol="EURUSDm", base="EUR", quote="USD", *, contract=100_000.0,
              point=0.00001, min_volume=0.01, max_volume=100.0) -> InstrumentSpec:
    return InstrumentSpec(
        symbol=symbol,
        base_currency=base,
        quote_currency=quote,
        margin_currency="USD",
        contract_size=contract,
        volume_min=min_volume,
        volume_max=max_volume,
        volume_step=0.01,
        tick_size=point,
        tick_value=1.0,
        digits=5,
        point=point,
        trade_mode=4,
        trade_calc_mode=0,
        stops_level_points=0,
        observed_at=NOW,
        source="test:broker_evidence",
        account_identity="486129611",
        broker="Exness Technologies Ltd",
        server="Exness-MT5Trial10",
    )


def make_request(**overrides) -> PreTradeRequest:
    defaults = dict(
        symbol="EURUSDm",
        side="long",
        volume=0.02,
        entry_price=1.08700,
        stop_loss=1.08600,
        instrument=make_spec(),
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
        session_weekday=4,
        trading_day_open=True,
    )
    defaults.update(overrides)
    return PreTradeRequest(**defaults)


@pytest.fixture
def engine() -> PreTradeRiskEngine:
    return PreTradeRiskEngine()


# ── permitted path, exact arithmetic ────────────────────────────────────────


def test_valid_trade_is_permitted_with_expected_loss(engine):
    permit = engine.issue(make_request(), now=NOW)
    assert permit.permitted, permit.detail
    assert permit.reason == REASON_PERMITTED
    assert permit.permitted_volume == 0.02
    # |1.08700 - 1.08600| * 100000 * 0.02 = 2.00 account currency
    assert permit.max_loss_at_stop == pytest.approx(2.00, abs=1e-9)
    assert permit.risk_fraction == pytest.approx(0.0002, abs=1e-12)
    # 0.02 * 100000 * 1.08700 = 2174.00
    assert permit.notional_account == pytest.approx(2174.00, abs=1e-6)
    # 8 points * 0.00001 * 100000 * 0.02 = 0.16
    assert permit.costs.spread_cost == pytest.approx(0.16, abs=1e-9)
    assert permit.spread_points == pytest.approx(8.0, abs=1e-9)
    assert permit.execution_authorized is False
    assert permit.conversion_source == "identity:quote_matches_account"


def test_identical_inputs_produce_identical_permit_id(engine):
    first = engine.evaluate(make_request(), now=NOW)
    second = engine.evaluate(make_request(), now=NOW)
    assert first.permit_id == second.permit_id
    changed = engine.evaluate(make_request(volume=0.03), now=NOW)
    assert changed.permit_id != first.permit_id
    assert changed.inputs_digest != first.inputs_digest


# ── spread / quote / session / account state ────────────────────────────────


def test_wide_spread_is_rejected(engine):
    permit = engine.evaluate(make_request(bid=1.08670, ask=1.08700), now=NOW)  # 30 points
    assert not permit.permitted
    assert permit.reason == REASON_SPREAD_WIDE
    assert permit.permitted_volume == 0.0


def test_stale_quote_is_rejected(engine):
    permit = engine.evaluate(make_request(quote_observed_at=NOW - 10), now=NOW)
    assert permit.reason == REASON_STALE_QUOTE


def test_outside_session_is_rejected(engine):
    limits = RiskLimits(session_start_hour_utc=8, session_end_hour_utc=17)
    permit = engine.evaluate(make_request(session_hour_utc=20, limits=limits), now=NOW)
    assert permit.reason == REASON_SESSION_CLOSED


def test_market_closed_is_rejected(engine):
    permit = engine.evaluate(make_request(trading_day_open=False), now=NOW)
    assert permit.reason == REASON_SESSION_CLOSED


def test_daily_loss_limit_reached_is_rejected(engine):
    # day loss 500 vs 3% of 10,500 = 315
    permit = engine.evaluate(make_request(day_start_equity=10_500.0, account_equity=10_000.0), now=NOW)
    assert permit.reason == REASON_DAILY_LOSS


def test_drawdown_limit_reached_is_rejected(engine):
    # (12000 - 10000) / 12000 = 16.7% > 10%
    permit = engine.evaluate(make_request(peak_equity=12_000.0), now=NOW)
    assert permit.reason == REASON_DRAWDOWN


def test_max_positions_is_rejected(engine):
    others = tuple(
        PositionExposure(symbol=f"GBP{index}m", side="long", volume=0.01, entry_price=1.2, quote_currency="USD")
        for index in range(HARD_MAX_POSITIONS)
    )
    limits = RiskLimits(max_positions=HARD_MAX_POSITIONS)
    permit = engine.evaluate(make_request(open_positions=others, limits=limits), now=NOW)
    assert permit.reason == REASON_MAX_POSITIONS


def test_second_position_in_same_instrument_is_rejected(engine):
    existing = (PositionExposure(symbol="EURUSDm", side="long", volume=0.01, entry_price=1.08,
                                 quote_currency="USD"),)
    limits = RiskLimits(max_positions_per_instrument=HARD_MAX_POSITIONS)
    permit = engine.evaluate(make_request(open_positions=existing, limits=limits), now=NOW)
    assert permit.reason == REASON_MAX_POSITIONS_INSTRUMENT


def test_instrument_volume_limit_is_rejected(engine):
    limits = RiskLimits(
        max_positions_per_instrument=HARD_MAX_POSITIONS + 1,
        max_instrument_volume=HARD_MAX_VOLUME,
    )
    existing = (PositionExposure(
        symbol="EURUSDm", side="long", volume=HARD_MAX_VOLUME - 0.01,
        entry_price=1.08, quote_currency="USD",
    ),)
    permit = engine.evaluate(make_request(volume=0.02, limits=limits, open_positions=existing), now=NOW)
    assert permit.reason == REASON_INSTRUMENT_VOLUME


def test_volume_above_configured_maximum_is_rejected(engine):
    permit = engine.evaluate(
        make_request(
            volume=HARD_MAX_VOLUME + 0.01,
            limits=RiskLimits(max_volume=HARD_MAX_VOLUME),
        ),
        now=NOW,
    )
    assert permit.reason == REASON_VOLUME_ABOVE_MAXIMUM


def test_risk_budget_beyond_one_percent_is_rejected(engine):
    # 0.02 lots, 1000-point stop => 200 loss = 2% of equity > 1%
    permit = engine.evaluate(make_request(stop_loss=0.98700), now=NOW)
    assert permit.reason == REASON_RISK_BUDGET


def test_gross_exposure_limit_is_rejected(engine):
    # notional 2174, but a pre-existing 3000-USD-equivalent position pushes past 50% of 10000
    existing = (PositionExposure(symbol="GBPUSDm", side="long", volume=0.03, entry_price=1.0,
                                 quote_currency="USD"),)
    permit = engine.evaluate(make_request(open_positions=existing), now=NOW)
    assert permit.reason in (REASON_EXPOSURE, "correlated_exposure_limit_exceeded")


def test_margin_beyond_equity_is_rejected(engine):
    limits = RiskLimits(
        max_gross_notional_fraction=2.0,
        max_correlated_notional_fraction=2.0,
        max_instrument_volume=HARD_MAX_VOLUME,
        max_volume=HARD_MAX_VOLUME,
        max_positions=HARD_MAX_POSITIONS,
        max_risk_per_trade_fraction=1.0,
    )
    permit = engine.evaluate(make_request(volume=HARD_MAX_VOLUME, limits=limits), now=NOW)
    # notional 10870 > equity 10000 at 1x leverage
    assert permit.reason == REASON_MARGIN


# ── conversion provenance ───────────────────────────────────────────────────


def test_missing_conversion_for_cross_pair_is_rejected(engine):
    spec = make_spec("GBPJPYm", "GBP", "JPY", point=0.001)
    permit = engine.evaluate(
        make_request(symbol="GBPJPYm", instrument=spec, entry_price=210.000, stop_loss=209.500,
                     bid=209.980, ask=210.000, point=0.001),
        now=NOW,
    )
    assert permit.reason == REASON_MISSING_CONVERSION
    assert permit.permitted_volume == 0.0


def test_stale_conversion_is_rejected(engine):
    spec = make_spec("GBPJPYm", "GBP", "JPY", point=0.001)
    stale = (ConversionInput(rate=1 / 159.23, source="test:usdjpy", observed_at=NOW - 120),)
    permit = engine.evaluate(
        make_request(symbol="GBPJPYm", instrument=spec, entry_price=210.000, stop_loss=209.500,
                     bid=209.980, ask=210.000, point=0.001, conversions=stale),
        now=NOW,
    )
    assert permit.reason == REASON_STALE_CONVERSION


def test_fresh_conversion_is_used(engine):
    spec = make_spec("GBPJPYm", "GBP", "JPY", point=0.001)
    fresh = (ConversionInput(rate=1 / 159.23, source="test:usdjpy", observed_at=NOW - 1),)
    permit = engine.issue(
        make_request(symbol="GBPJPYm", instrument=spec, entry_price=210.000, stop_loss=209.500,
                     bid=209.980, ask=210.000, point=0.001, conversions=fresh),
        now=NOW,
    )
    assert permit.conversion_source == "test:usdjpy"
    # 0.5 * 100000 * 0.02 / 159.23 = 0.6280...
    assert permit.max_loss_at_stop == pytest.approx(0.5 * 100000 * 0.02 / 159.23, rel=1e-9)


def test_contradictory_conversions_are_rejected(engine):
    spec = make_spec("GBPJPYm", "GBP", "JPY", point=0.001)
    conflicting = (
        ConversionInput(rate=1 / 159.23, source="feed_a", observed_at=NOW - 1),
        ConversionInput(rate=1 / 158.90, source="feed_b", observed_at=NOW - 1),
    )
    permit = engine.evaluate(
        make_request(symbol="GBPJPYm", instrument=spec, entry_price=210.0, stop_loss=209.5,
                     bid=209.98, ask=210.0, point=0.001, conversions=conflicting),
        now=NOW,
    )
    assert permit.reason == "ambiguous_conversion_rate"


# ── cost model honesty ──────────────────────────────────────────────────────


def test_unknown_commission_is_reported_not_zero(engine):
    permit = engine.evaluate(make_request(), now=NOW)
    assert permit.costs.commission_cost is None
    assert permit.costs.status == "incomplete"
    assert "commission_per_lot" in permit.costs.missing
    assert "financing_per_lot_per_day" in permit.costs.missing


def test_configured_costs_are_included(engine):
    costs = CostInputs(slippage_points=2.0, slippage_source="test:assumption",
                       commission_per_lot=3.5, commission_source="test:schedule",
                       financing_per_lot_per_day=0.25, financing_source="test:swap")
    permit = engine.evaluate(make_request(costs=costs), now=NOW)
    assert permit.costs.status == "complete"
    assert permit.costs.commission_cost == pytest.approx(0.07, abs=1e-9)
    assert permit.costs.financing_cost == pytest.approx(0.005, abs=1e-9)
    # slippage: 2 * 0.00001 * 100000 * 0.02 = 0.04
    assert permit.costs.slippage_cost == pytest.approx(0.04, abs=1e-9)
    assert permit.costs.total_known_cost == pytest.approx(0.16 + 0.04 + 0.07 + 0.005, abs=1e-9)


def test_requiring_complete_costs_blocks_unknown_commission(engine):
    permit = engine.evaluate(make_request(limits=RiskLimits(require_complete_costs=True)), now=NOW)
    assert not permit.permitted
    assert permit.reason == REASON_COST_UNAVAILABLE


# ── permit lifecycle: single use, expiry, scope ─────────────────────────────


def test_permit_is_single_use(engine):
    permit = engine.issue(make_request(), now=NOW)
    used = engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
    assert used.consumed_at == NOW
    with pytest.raises(PreTradeError) as exc:
        engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
    assert exc.value.code == "permit_already_consumed"


def test_permit_expires(engine):
    permit = engine.issue(make_request(limits=RiskLimits(permit_ttl_seconds=5)), now=NOW)
    with pytest.raises(PreTradeError) as exc:
        engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW + 6)
    assert exc.value.code == "permit_expired"


def test_permit_scope_and_volume_cannot_be_altered(engine):
    permit = engine.issue(make_request(), now=NOW)
    with pytest.raises(PreTradeError) as exc:
        engine.consume(permit.permit_id, symbol="EURUSDm", side="short", volume=0.02, now=NOW)
    assert exc.value.code == "permit_scope_mismatch"
    other = engine.issue(make_request(), now=NOW)
    with pytest.raises(PreTradeError) as exc:
        engine.consume(other.permit_id, symbol="EURUSDm", side="long", volume=0.05, now=NOW)
    assert exc.value.code == "permit_volume_mismatch"


def test_unissued_permit_is_refused(engine):
    with pytest.raises(PreTradeError) as exc:
        engine.consume("permit-000000000000000000000000", symbol="EURUSDm", side="long",
                       volume=0.02, now=NOW)
    assert exc.value.code == "permit_not_issued"


def test_rejected_evaluation_issues_no_permit(engine):
    permit = engine.evaluate(make_request(bid=1.0, ask=1.08700), now=NOW)
    assert not permit.permitted
    assert engine.lookup(permit.permit_id) is None


def test_limits_must_be_sane(engine):
    with pytest.raises(Exception):
        RiskLimits(max_volume=0.0).validate()
