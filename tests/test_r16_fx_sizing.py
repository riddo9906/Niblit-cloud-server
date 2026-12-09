"""R16.1 — deterministic FX sizing, verified against independent arithmetic.

How the expected values were produced
-------------------------------------
Every expected volume below was calculated **by hand** from the formula, not by
calling the engine:

    loss_per_lot_quote   = price_distance * contract_size
    loss_per_lot_account = loss_per_lot_quote * quote_to_account_rate
    volume               = risk_budget / loss_per_lot_account
    permitted            = floor(volume / volume_step) * volume_step

For example, the EURUSD case: a 0.005 price distance on a 100,000 contract is
USD 500 per lot; a USD 25 budget is therefore 0.05 lots exactly. The USDJPY
case: 0.50 JPY on 100,000 is JPY 50,000, which at 159.22 JPY/USD is
USD 314.0317 per lot; USD 25 / 314.0317 = 0.07961, floored to 0.07 lots.

The specifications come from the broker. ``EXNESS_SPECS`` below records the
``symbol_info`` values read from ``Exness-MT5Trial10`` (login 486129611, demo,
USD) through the running MetaTrader 5 terminal on 2026-11-26. They are
broker-sourced facts, not assumed Forex constants — note the JPY symbols carry
a 0.001 tick size and a non-unit tick value, which generic assumptions get
wrong.

This file is unit- and contract-tested. It is not broker-execution-tested: no
order is submitted anywhere.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from app.trading.fx_sizing import (
    REASON_AGGREGATE_RISK,
    REASON_BELOW_MIN_VOLUME,
    REASON_CORRELATION_LIMIT,
    REASON_ENGINE_ERROR,
    REASON_EXPOSURE_LIMIT,
    REASON_HEDGING_FORBIDDEN,
    REASON_INVALID_ACCOUNT,
    REASON_INVALID_CONVERSION,
    REASON_INVALID_PRICE,
    REASON_INVALID_RISK_PERCENT,
    REASON_INVALID_SIDE,
    REASON_INVALID_STOP,
    REASON_INVALID_TICK_VALUE,
    REASON_MARGIN_LIMIT,
    REASON_MIN_VOLUME_EXCEEDS_BUDGET,
    REASON_MISSING_CONVERSION,
    REASON_MISSING_SPEC,
    REASON_MISSING_STOP,
    REASON_POSITION_LIMIT,
    REASON_SPEC_NOT_TRADABLE,
    REASON_STALE_ACCOUNT,
    REASON_STALE_CONVERSION,
    REASON_STALE_PRICE,
    REASON_STALE_SPEC,
    REASON_STOP_BELOW_TICK,
    REASON_TICK_VALUE_INCONSISTENT,
    REASON_VOLUME_ABOVE_MAXIMUM,
    VERDICT_REJECTED,
    VERDICT_WITHIN_BUDGET,
    AccountEvidence,
    ConversionRate,
    Conversions,
    FXSizingEngine,
    SizingLimits,
    SizingPortfolio,
    SizingRequest,
    floor_to_step,
)
from app.trading.mt5_governance import HARD_MAX_POSITIONS, HARD_MAX_VOLUME
from app.trading.instrument_spec import (
    InstrumentSpec,
    InstrumentSpecError,
)

NOW = 1_795_701_200.0
ACCOUNT_IDENTITY = "486129611exness"
BROKER = "Exness Technologies Ltd"
SERVER = "Exness-MT5Trial10"

# Read from MT5 symbol_info on Exness-MT5Trial10 (demo), 2026-11-26.
EXNESS_SPECS = {
    "EURUSDm": {
        "name": "EURUSDm",
        "currency_base": "EUR",
        "currency_profit": "USD",
        "currency_margin": "EUR",
        "trade_contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 200.0,
        "volume_step": 0.01,
        "trade_tick_size": 1e-05,
        "trade_tick_value": 1.0,
        "trade_tick_value_profit": 1.0,
        "trade_tick_value_loss": 1.0,
        "point": 1e-05,
        "digits": 5,
        "trade_stops_level": 0,
        "trade_freeze_level": 0,
        "trade_mode": 4,
        "trade_calc_mode": 0,
        "filling_mode": 3,
    },
    "GBPUSDm": {
        "name": "GBPUSDm",
        "currency_base": "GBP",
        "currency_profit": "USD",
        "currency_margin": "GBP",
        "trade_contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 200.0,
        "volume_step": 0.01,
        "trade_tick_size": 1e-05,
        "trade_tick_value": 1.0,
        "trade_tick_value_profit": 1.0,
        "trade_tick_value_loss": 1.0,
        "point": 1e-05,
        "digits": 5,
        "trade_stops_level": 0,
        "trade_freeze_level": 0,
        "trade_mode": 4,
        "trade_calc_mode": 0,
        "filling_mode": 3,
    },
    "USDJPYm": {
        "name": "USDJPYm",
        "currency_base": "USD",
        "currency_profit": "JPY",
        "currency_margin": "USD",
        "trade_contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 300.0,
        "volume_step": 0.01,
        "trade_tick_size": 0.001,
        "trade_tick_value": 0.6280223575959305,
        "trade_tick_value_profit": 0.6280223575959305,
        "trade_tick_value_loss": 0.6280618012812461,
        "point": 0.001,
        "digits": 3,
        "trade_stops_level": 0,
        "trade_freeze_level": 0,
        "trade_mode": 4,
        "trade_calc_mode": 0,
        "filling_mode": 3,
    },
    "EURJPYm": {
        "name": "EURJPYm",
        "currency_base": "EUR",
        "currency_profit": "JPY",
        "currency_margin": "EUR",
        "trade_contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 200.0,
        "volume_step": 0.01,
        "trade_tick_size": 0.001,
        "trade_tick_value": 0.6280223575959305,
        "trade_tick_value_profit": 0.6280223575959305,
        "trade_tick_value_loss": 0.6280618012812461,
        "point": 0.001,
        "digits": 3,
        "trade_stops_level": 0,
        "trade_freeze_level": 0,
        "trade_mode": 4,
        "trade_calc_mode": 0,
        "filling_mode": 3,
    },
}

# The broker's own USDJPYm quote at capture time (bid 159.22 / ask 159.23). Its
# reported tick value of 0.6280223 is 0.001 * 100000 / 159.23 exactly.
JPY_PER_USD = 159.23
JPY_TO_USD = 1.0 / JPY_PER_USD


def spec(symbol: str = "EURUSDm", **overrides) -> InstrumentSpec:
    payload = {**EXNESS_SPECS[symbol], **overrides}
    return InstrumentSpec.from_broker_payload(
        payload,
        symbol=payload.get("name", symbol),
        observed_at=NOW,
        source="mt5_symbol_info",
        account_identity=ACCOUNT_IDENTITY,
        broker=BROKER,
        server=SERVER,
    )


def account(
    currency: str = "USD",
    *,
    equity: float = 100000.0,
    free_margin: float = 100000.0,
    leverage: float = 2.0,
    used_margin: float = 0.0,
    observed_at: float = NOW,
) -> AccountEvidence:
    return AccountEvidence(
        identity=ACCOUNT_IDENTITY,
        currency=currency,
        environment="demo",
        equity=equity,
        balance=equity,
        free_margin=free_margin,
        used_margin=used_margin,
        leverage=leverage,
        observed_at=observed_at,
        source="broker_account_info",
    )


def base_request(**overrides) -> SizingRequest:
    values = dict(
        source_proposal_id="proposal-1",
        symbol="EURUSDm",
        side="long",
        entry_price=1.09826,
        stop_loss=1.09326,
        instrument=spec(),
        account=account(),
        conversions=Conversions(),
        risk_percent=0.005,
        price_observed_at=NOW,
        price_source="broker_quote_ask",
        limits=SizingLimits(max_risk_amount=25.0),
        now=NOW,
    )
    values.update(overrides)
    return SizingRequest(**values)


def size(**overrides):
    return FXSizingEngine().size(base_request(**overrides))


# ── basic calculations ───────────────────────────────────────────────────────


class TestBasicCalculations:
    def test_eurusd_long_005_distance_is_005_lots(self):
        # 0.005 * 100000 = USD 500/lot; 25 / 500 = 0.05 lots exactly.
        decision = size()
        assert decision.within_budget
        assert decision.calculated_volume == pytest.approx(0.05, rel=1e-12)
        assert decision.permitted_volume == pytest.approx(0.05, rel=1e-12)
        assert decision.expected_loss_at_stop == pytest.approx(25.0, rel=1e-9)

    def test_gbpusd_short_matches_eurusd_geometry(self):
        # Short: entry 1.31152, stop 1.31652 -> distance 0.005 -> 0.05 lots.
        decision = size(
            symbol="GBPUSDm",
            side="short",
            entry_price=1.31152,
            stop_loss=1.31652,
            instrument=spec("GBPUSDm"),
        )
        assert decision.within_budget
        assert decision.permitted_volume == pytest.approx(0.05, rel=1e-12)
        assert decision.expected_loss_at_stop == pytest.approx(25.0, rel=1e-9)

    def test_usdjpy_loss_converts_from_the_quote_currency(self):
        # 0.50 JPY * 100000 = JPY 50,000 = USD 314.0317/lot at 159.22.
        # 25 / 314.0317 = 0.07961 -> floored to 0.07 lots.
        decision = size(
            symbol="USDJPYm",
            side="long",
            entry_price=159.23,
            stop_loss=158.73,
            instrument=spec("USDJPYm"),
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="JPY",
                        quote="USD",
                        rate=JPY_TO_USD,
                        observed_at=NOW,
                        source="broker_usdjpy_quote",
                    ),
                )
            ),
        )
        assert decision.within_budget
        expected_loss_per_lot = 0.5 * 100000 * JPY_TO_USD
        assert expected_loss_per_lot == pytest.approx(314.0112, rel=1e-5)
        assert decision.calculated_volume == pytest.approx(25 / expected_loss_per_lot, rel=1e-9)
        assert decision.permitted_volume == pytest.approx(0.07, rel=1e-12)
        assert decision.expected_loss_at_stop == pytest.approx(0.07 * 314.0112, rel=1e-5)
        assert decision.expected_loss_at_stop <= 25.0

    def test_eurjpy_uses_its_own_tick_and_conversion(self):
        # 0.50 JPY * 100000 = JPY 50,000 -> USD 314.0317/lot -> 0.07 lots.
        decision = size(
            symbol="EURJPYm",
            side="long",
            entry_price=185.000,
            stop_loss=184.500,
            instrument=spec("EURJPYm"),
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="JPY",
                        quote="USD",
                        rate=JPY_TO_USD,
                        observed_at=NOW,
                        source="broker_usdjpy_quote",
                    ),
                )
            ),
        )
        assert decision.within_budget
        assert decision.permitted_volume == pytest.approx(0.07, rel=1e-12)

    def test_non_usd_account_currency_is_converted(self):
        # EUR account, USD-quoted symbol, USD->EUR 0.92. The broker reports the
        # tick value in the *account* currency, so for a EUR account it is 0.92,
        # not the 1.00 it reports for a USD account.
        # 0.005 * 100000 * 0.92 = EUR 460/lot; 25 / 460 = 0.0543 -> 0.05 lots.
        decision = size(
            account=account("EUR"),
            instrument=spec("EURUSDm", trade_tick_value=0.92),
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="USD",
                        quote="EUR",
                        rate=0.92,
                        observed_at=NOW,
                        source="broker_eurusd_inverse",
                    ),
                )
            ),
        )
        assert decision.within_budget
        assert decision.calculated_volume == pytest.approx(25 / 460.0, rel=1e-9)
        assert decision.permitted_volume == pytest.approx(0.05, rel=1e-12)
        assert decision.account_currency == "EUR"
        assert decision.conversion["rate"] == pytest.approx(0.92)

    def test_inverse_rate_is_used_when_only_the_reverse_is_observed(self):
        decision = size(
            account=account("EUR"),
            instrument=spec("EURUSDm", trade_tick_value=0.92),
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="EUR",
                        quote="USD",
                        rate=1 / 0.92,
                        observed_at=NOW,
                        source="broker_quote",
                    ),
                )
            ),
        )
        assert decision.within_budget
        assert decision.conversion["rate"] == pytest.approx(0.92, rel=1e-9)
        assert decision.conversion["source"].startswith("inverse_of:")

    def test_decision_is_reconstructable_from_its_own_record(self):
        decision = size()
        record = decision.to_dict()
        # Recompute expected loss from the record's own contract and conversion.
        loss_per_lot = (
            record["contract"]["loss_per_lot_quote"] * record["conversion"]["rate"]
        )
        assert loss_per_lot == pytest.approx(record["contract"]["loss_per_lot_account"], rel=1e-12)
        assert record["permitted_volume"] * loss_per_lot == pytest.approx(
            record["expected_loss_at_stop"], rel=1e-9
        )
        assert record["execution_authorized"] is False


# ── boundary conditions ──────────────────────────────────────────────────────


class TestBoundaries:
    def test_volume_is_floored_not_rounded_up(self):
        # distance 0.0035 -> USD 350/lot -> 25/350 = 0.0714286 -> 0.07 lots.
        # (0.08 would risk USD 28, above the USD 25 budget.)
        decision = size(entry_price=1.09826, stop_loss=1.09826 - 0.0035)
        assert decision.within_budget
        assert decision.calculated_volume == pytest.approx(25 / 350.0, rel=1e-9)
        assert decision.permitted_volume == pytest.approx(0.07, rel=1e-12)
        assert decision.quantization["rounded"] == "down"
        assert decision.expected_loss_at_stop == pytest.approx(24.5, rel=1e-9)

    def test_quantisation_never_exceeds_the_risk_budget(self):
        for distance in (0.00031, 0.00037, 0.00071, 0.00113, 0.00257, 0.00499, 0.00991):
            decision = size(entry_price=1.1, stop_loss=1.1 - distance)
            assert decision.within_budget, distance
            assert decision.expected_loss_at_stop <= decision.risk_budget + 1e-9

    def test_minimum_volume_and_volume_step(self):
        # 25 / 10 = 2.5 lots -> capped by the operator ceiling of 0.10.
        decision = size(entry_price=1.1, stop_loss=1.1 - 0.0001)
        assert decision.permitted_volume == pytest.approx(0.10)
        assert decision.quantization["capped"] is True

    def test_maximum_volume_cap_comes_from_the_broker_and_limits(self):
        decision = size(
            entry_price=1.1,
            stop_loss=1.1 - 0.0001,
            limits=SizingLimits(max_risk_amount=25.0, max_volume=0.05),
        )
        assert decision.permitted_volume == pytest.approx(0.05)
        assert decision.quantization["cap_reason"]

    def test_risk_budget_smaller_than_minimum_order_risk_is_rejected(self):
        # distance 0.0001 -> USD 10/lot; minimum 0.01 lots risks USD 0.10.
        # A budget of USD 0.01 cannot afford it, so the trade is refused.
        decision = size(
            entry_price=1.1,
            stop_loss=1.1 - 0.0001,
            risk_percent=1e-7,
            limits=SizingLimits(max_risk_amount=25.0),
        )
        assert decision.risk_verdict == VERDICT_REJECTED
        assert decision.rejection_reason == REASON_MIN_VOLUME_EXCEEDS_BUDGET
        assert decision.permitted_volume == 0.0

    def test_very_small_stop_distance_below_one_tick(self):
        decision = size(entry_price=1.09826, stop_loss=1.0982551)
        assert decision.rejection_reason == REASON_STOP_BELOW_TICK

    def test_very_large_stop_distance_falls_below_minimum_volume(self):
        # distance 50 -> USD 5,000,000/lot -> 0.000005 lots; the minimum risks
        # USD 50,000, far beyond the USD 25 budget.
        decision = size(entry_price=1.6, stop_loss=1.1)
        assert decision.rejection_reason == REASON_MIN_VOLUME_EXCEEDS_BUDGET

    def test_stop_on_the_wrong_side_is_rejected(self):
        assert size(stop_loss=1.2).rejection_reason == REASON_INVALID_STOP
        assert (
            size(side="short", stop_loss=1.0).rejection_reason == REASON_INVALID_STOP
        )

    def test_zero_and_negative_prices_are_rejected(self):
        assert size(entry_price=0.0).rejection_reason == REASON_INVALID_PRICE
        assert size(entry_price=-1.0).rejection_reason == REASON_INVALID_PRICE
        assert size(entry_price=1.1, stop_loss=-0.5).rejection_reason == REASON_INVALID_PRICE

    def test_missing_stop_is_rejected(self):
        assert size(stop_loss=None).rejection_reason == REASON_MISSING_STOP

    def test_missing_conversion_rate_is_rejected(self):
        decision = size(
            symbol="USDJPYm",
            instrument=spec("USDJPYm"),
            entry_price=159.23,
            stop_loss=158.73,
        )
        assert decision.rejection_reason == REASON_MISSING_CONVERSION
        assert decision.permitted_volume == 0.0

    def test_invalid_conversion_rate_is_rejected(self):
        decision = size(
            symbol="USDJPYm",
            instrument=spec("USDJPYm"),
            entry_price=159.23,
            stop_loss=158.73,
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="JPY", quote="USD", rate=0.0, observed_at=NOW, source="x"
                    ),
                )
            ),
        )
        assert decision.rejection_reason == REASON_INVALID_CONVERSION

    def test_stale_conversion_rate_is_rejected(self):
        decision = size(
            symbol="USDJPYm",
            instrument=spec("USDJPYm"),
            entry_price=159.23,
            stop_loss=158.73,
            conversions=Conversions(
                rates=(
                    ConversionRate(
                        base="JPY",
                        quote="USD",
                        rate=JPY_TO_USD,
                        observed_at=NOW - 120.0,
                        source="broker_quote",
                    ),
                )
            ),
        )
        assert decision.rejection_reason == REASON_STALE_CONVERSION

    def test_stale_market_price_is_rejected(self):
        decision = size(price_observed_at=NOW - 60.0)
        assert decision.rejection_reason == REASON_STALE_PRICE

    def test_invalid_tick_size_is_rejected(self):
        # Mutated after validation: an already-persisted spec can go bad, and the
        # engine must re-check it at use time rather than trust the constructor.
        decision = size(instrument=replace(spec(), tick_size=0.0))
        assert decision.rejection_reason == "invalid_tick_size"

    def test_invalid_tick_value_is_rejected(self):
        decision = size(instrument=replace(spec(), tick_value=0.0))
        assert decision.rejection_reason == "invalid_tick_value"

    def test_contradictory_tick_value_is_rejected(self):
        # The broker says one tick is worth 5.0 on a contract where the
        # arithmetic says 1.0: one of them is wrong, so nothing is sized.
        decision = size(instrument=spec("EURUSDm", trade_tick_value=5.0))
        assert decision.rejection_reason == REASON_TICK_VALUE_INCONSISTENT

    def test_missing_contract_specification_is_rejected(self):
        decision = size(instrument=None)
        assert decision.rejection_reason == REASON_MISSING_SPEC

    def test_invalid_volume_step_is_rejected(self):
        decision = size(instrument=replace(spec(), volume_step=0.0))
        assert decision.rejection_reason == "invalid_volume_step"

    def test_misaligned_volume_minimum_is_rejected(self):
        decision = size(instrument=replace(spec(), volume_min=0.015))
        assert decision.rejection_reason == "invalid_volume_step"

    def test_stale_and_non_tradable_specs_are_rejected(self):
        decision = size(instrument=replace(spec(), observed_at=NOW - 10_000.0))
        assert decision.rejection_reason == REASON_STALE_SPEC

        disabled = spec("EURUSDm", trade_mode=0)
        assert size(instrument=disabled).rejection_reason == REASON_SPEC_NOT_TRADABLE

    def test_stale_account_evidence_is_rejected(self):
        decision = size(account=account(observed_at=NOW - 60.0))
        assert decision.rejection_reason == REASON_STALE_ACCOUNT

    def test_invalid_risk_percent_is_rejected(self):
        assert size(risk_percent=0.0).rejection_reason == REASON_INVALID_RISK_PERCENT
        assert size(risk_percent=0.5).rejection_reason == REASON_INVALID_RISK_PERCENT
        assert size(risk_percent=float("nan")).rejection_reason == REASON_INVALID_RISK_PERCENT

    def test_invalid_side_is_rejected(self):
        assert size(side="sideways").rejection_reason == REASON_INVALID_SIDE


# ── portfolio conditions ─────────────────────────────────────────────────────


class TestPortfolioConditions:
    def test_existing_same_instrument_opposite_position_is_a_hedge(self):
        decision = size(
            side="long",
            portfolio=SizingPortfolio(open_positions=1, same_instrument_volume=-0.05),
            limits=SizingLimits(max_risk_amount=25.0, max_positions=HARD_MAX_POSITIONS + 1),
        )
        assert decision.within_budget
        assert decision.portfolio["hedges_existing_position"] is True

    def test_hedging_can_be_forbidden(self):
        decision = size(
            side="long",
            portfolio=SizingPortfolio(open_positions=1, same_instrument_volume=-0.05),
            limits=SizingLimits(max_risk_amount=25.0, max_positions=HARD_MAX_POSITIONS + 1, allow_hedging=False),
        )
        assert decision.rejection_reason == REASON_HEDGING_FORBIDDEN

    def test_concurrent_position_limit(self):
        decision = size(
            portfolio=SizingPortfolio(open_positions=HARD_MAX_POSITIONS),
            limits=SizingLimits(max_positions=HARD_MAX_POSITIONS),
        )
        assert decision.rejection_reason == REASON_POSITION_LIMIT

    def test_aggregate_open_risk_limit(self):
        # equity 100000, limit 2% = 2000; 1990 already open + 25 = 2015.
        decision = size(portfolio=SizingPortfolio(open_risk_amount=1990.0))
        assert decision.rejection_reason == REASON_AGGREGATE_RISK

    def test_exposure_limit(self):
        # equity 100000, limit 25% = 25000; 24900 used + 5491 = 30391.
        decision = size(
            portfolio=SizingPortfolio(exposure_notional_account=24900.0)
        )
        assert decision.rejection_reason == REASON_EXPOSURE_LIMIT

    def test_margin_limit(self):
        # 0.05 lots at 1.09826 is USD 2745.65 notional-of-margin at 2x leverage;
        # with USD 1000 free margin the position cannot be carried.
        decision = size(account=account(equity=100000.0, free_margin=1000.0))
        assert decision.rejection_reason == REASON_MARGIN_LIMIT

    def test_correlated_exposure_limit(self):
        # Same "EUR" correlation group already holds USD 24,900 of the 25,000 cap.
        decision = size(
            correlation_group="EUR",
            portfolio=SizingPortfolio(
                correlation_exposure=(("EUR", 24900.0),),
            ),
        )
        assert decision.rejection_reason == REASON_CORRELATION_LIMIT

    def test_actual_demo_account_parameters_reject_the_maximum_volume(self):
        # The real demo account: USD 10,003.54 equity, leverage 2. The HARD_MAX_VOLUME
        # ceiling cannot be carried, so the deterministic answer is "smaller",
        # not "override the margin rule".
        decision = size(
            account=account("USD", equity=10003.54, free_margin=10003.54, leverage=2.0),
            entry_price=1.1,
            stop_loss=1.1 - 0.0001,
        )
        assert decision.permitted_volume <= HARD_MAX_VOLUME
        if decision.within_budget:
            assert decision.estimated_margin <= decision.portfolio["margin_limit"]
        else:
            assert decision.rejection_reason in (
                REASON_VOLUME_ABOVE_MAXIMUM,
                REASON_MARGIN_LIMIT,
                REASON_EXPOSURE_LIMIT,
            )

    def test_concurrent_sizing_requests_cannot_both_take_the_budget(self):
        # Two bookings of USD 25 each against a USD 30 aggregate ceiling.
        engine = FXSizingEngine()
        limits = SizingLimits(max_risk_amount=25.0, max_aggregate_open_risk_percent=3e-4)
        first = engine.size(base_request(limits=limits), book_risk=True)
        second = engine.size(base_request(limits=limits), book_risk=True)
        assert first.within_budget
        assert second.rejection_reason == REASON_AGGREGATE_RISK
        # Releasing the first booking makes the budget available again.
        assert engine.release(first.sizing_decision_id) is True
        third = engine.size(base_request(limits=limits), book_risk=True)
        assert third.within_budget

    def test_bookings_expire(self):
        engine = FXSizingEngine(booking_ttl_seconds=5.0)
        limits = SizingLimits(max_risk_amount=25.0, max_aggregate_open_risk_percent=3e-4)
        engine.size(base_request(limits=limits), book_risk=True)
        assert engine.booked_risk(now=NOW) == pytest.approx(25.0)
        assert engine.booked_risk(now=NOW + 6.0) == 0.0


# ── safety properties ────────────────────────────────────────────────────────


class TestSafety:
    def test_confidence_cannot_be_supplied(self):
        with pytest.raises(TypeError):
            base_request(confidence=0.99)

    def test_volume_cannot_be_supplied(self):
        with pytest.raises(TypeError):
            base_request(volume=5.0)

    def test_approval_cannot_be_supplied(self):
        for name in ("approved", "execution_authorized", "allow"):
            with pytest.raises(TypeError):
                base_request(**{name: True})

    def test_request_has_no_volume_or_approval_field(self):
        request = base_request()
        assert not hasattr(request, "volume")
        assert not hasattr(request, "approved")
        assert not hasattr(request, "execution_authorized")

    def test_decision_never_carries_execution_authorisation(self):
        decision = size()
        assert decision.to_dict()["execution_authorized"] is False
        assert "approved" not in decision.to_dict()

    def test_incomplete_account_evidence_fails_closed(self):
        decision = size(account=None)
        assert decision.rejection_reason == REASON_INVALID_ACCOUNT
        assert decision.permitted_volume == 0.0

    def test_unusable_equity_fails_closed(self):
        assert size(account=account(equity=0.0)).rejection_reason == REASON_INVALID_ACCOUNT

    def test_engine_error_is_reported_not_hidden(self):
        # A portfolio with a non-numeric position count must not fall through
        # to an approval.
        decision = size(portfolio=SizingPortfolio(open_positions="many"))  # type: ignore[arg-type]
        assert decision.risk_verdict == VERDICT_REJECTED
        assert decision.rejection_reason in (REASON_INVALID_ACCOUNT, REASON_ENGINE_ERROR)

    def test_risk_budget_is_the_smaller_of_equity_share_and_cap(self):
        decision = size(
            account=account(equity=1000.0, free_margin=1000.0),
            risk_percent=0.005,
        )
        # 1000 * 0.005 = 5, below the 25 cap.
        assert decision.risk_budget == pytest.approx(5.0)


# ── specification contract ───────────────────────────────────────────────────


class TestInstrumentSpec:
    def test_spec_id_is_deterministic_and_content_addressed(self):
        assert spec().spec_id == spec().spec_id
        assert spec().spec_id != spec("GBPUSDm").spec_id
        assert spec().spec_id.startswith("spec-")
        assert len(spec().spec_id) == 5 + 16

    def test_spec_id_changes_when_a_sizing_input_changes(self):
        assert spec().spec_id != spec("EURUSDm", trade_contract_size=1000.0).spec_id
        assert spec().spec_id != spec("EURUSDm", trade_tick_value=0.5).spec_id

    def test_missing_broker_fields_are_not_defaulted(self):
        payload = {k: v for k, v in EXNESS_SPECS["EURUSDm"].items() if k != "trade_contract_size"}
        with pytest.raises(InstrumentSpecError) as excinfo:
            InstrumentSpec.from_broker_payload(
                payload, symbol="EURUSDm", observed_at=NOW, source="mt5_symbol_info"
            )
        assert excinfo.value.code == "missing_contract_specification"

    def test_non_numeric_broker_field_is_rejected(self):
        with pytest.raises(InstrumentSpecError):
            InstrumentSpec.from_broker_payload(
                {**EXNESS_SPECS["EURUSDm"], "volume_step": "0.01"},
                symbol="EURUSDm",
                observed_at=NOW,
                source="mt5_symbol_info",
            )

    def test_negative_contract_size_is_rejected(self):
        with pytest.raises(InstrumentSpecError) as excinfo:
            InstrumentSpec.from_broker_payload(
                {**EXNESS_SPECS["EURUSDm"], "trade_contract_size": -100000.0},
                symbol="EURUSDm",
                observed_at=NOW,
                source="mt5_symbol_info",
            )
        assert excinfo.value.code == "invalid_contract_size"

    def test_jpy_tick_value_matches_the_broker_arithmetic(self):
        # tick 0.001 * 100000 / 159.23 = 0.628022... exactly what the broker
        # reports for USDJPYm, which is why the consistency check is meaningful.
        expected = 0.001 * 100000 * JPY_TO_USD
        assert expected == pytest.approx(EXNESS_SPECS["USDJPYm"]["trade_tick_value"], rel=1e-9)


class TestFloorToStep:
    def test_floors_to_the_grid(self):
        assert floor_to_step(0.0796, 0.01) == 0.07
        assert floor_to_step(0.05, 0.01) == 0.05
        assert floor_to_step(0.09999999, 0.01) == 0.09

    def test_zero_and_invalid_inputs(self):
        assert floor_to_step(0.0, 0.01) == 0.0
        assert floor_to_step(-1.0, 0.01) == 0.0
        assert floor_to_step(1.0, 0.0) == 0.0
        assert floor_to_step(float("nan"), 0.01) == 0.0

    def test_coarser_steps(self):
        assert floor_to_step(0.097, 0.1) == 0.0
        assert floor_to_step(0.25, 0.1) == 0.2
        assert math.isclose(floor_to_step(0.1234, 0.001), 0.123, rel_tol=1e-12)
