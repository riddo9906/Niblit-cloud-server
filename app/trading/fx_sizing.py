"""R16.1 — deterministic FX position sizing.

The defect this replaces
------------------------
``TradeIntentFactory`` derived an order quantity as
``risk.recommended_stake / proposal.entry_price``. For EURUSD that yields
``549.87 / 1.09817 = 548.39`` "lots": a number about 55,000 times the largest
volume the broker will accept, because a cash amount was divided by a price
instead of being converted into a price-distance loss.

What sizing is
--------------
Position size follows from the loss the account accepts **if the stop is hit**:

    risk_budget            = equity * risk_percent      (capped by max_risk_amount)
    price_distance         = |entry - stop|
    loss_per_lot_quote     = price_distance * contract_size
    loss_per_lot_account   = loss_per_lot_quote * quote_to_account_rate
    calculated_volume      = risk_budget / loss_per_lot_account
    permitted_volume       = floor_to_step(calculated_volume), capped, >= volume_min

Only then are portfolio conditions evaluated: concurrent positions, aggregate
open risk, gross exposure, margin and correlated exposure.

Guarantees enforced in code, not by convention
----------------------------------------------
* volume is **floored**, never rounded up, and re-checked so quantisation
  cannot push expected loss above the risk budget;
* a minimum volume that costs more than the budget is a rejection, not a
  reason to exceed the budget;
* a missing stop, a stop on the wrong side of entry, a stop inside the
  broker's minimum distance, a stale price, a stale account observation, an
  unusable conversion rate, a contradictory tick value or an unusable
  specification each fail closed with their own reason code;
* the request has no volume field and no approval field, so a caller cannot
  pass either in;
* the output carries no execution authorisation. Authorisation stays in
  :mod:`app.trading.authority` and is derived from independent stages.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from .instrument_spec import InstrumentSpec, InstrumentSpecError
from .mt5_governance import (  # single operator-cap source of truth
    HARD_MAX_POSITIONS, HARD_MAX_VOLUME, LONG_SIDES, SHORT_SIDES,
)

SIZING_SCHEMA = "niblit.fx-sizing/1"
ENGINE_VERSION = "fx-sizing/1.0.0"

VERDICT_WITHIN_BUDGET = "within_risk_budget"
VERDICT_REJECTED = "rejected"

REASON_SIZED = "sized_within_risk_budget"

# ── reason codes (stable: the operator UI and tests assert on them) ──────────
REASON_MISSING_STOP = "missing_stop_loss"
REASON_INVALID_STOP = "invalid_stop_placement"
REASON_INVALID_PRICE = "invalid_market_price"
REASON_STALE_PRICE = "stale_market_price"
REASON_INVALID_SIDE = "invalid_side"
REASON_STOP_BELOW_TICK = "stop_distance_below_tick"
REASON_STOP_BELOW_BROKER = "stop_distance_below_broker_minimum"
REASON_MISSING_SPEC = "missing_contract_specification"
REASON_INVALID_SPEC = "invalid_contract_specification"
REASON_STALE_SPEC = "stale_instrument_specification"
REASON_SPEC_NOT_TRADABLE = "instrument_not_tradable"
REASON_INVALID_TICK_SIZE = "invalid_tick_size"
REASON_INVALID_TICK_VALUE = "invalid_tick_value"
REASON_TICK_VALUE_INCONSISTENT = "tick_value_inconsistent_with_contract"
REASON_INVALID_ACCOUNT = "invalid_account_evidence"
REASON_STALE_ACCOUNT = "stale_account_evidence"
REASON_INVALID_RISK_PERCENT = "invalid_risk_percent"
REASON_RISK_BUDGET_INVALID = "risk_budget_unusable"
REASON_MISSING_CONVERSION = "missing_conversion_rate"
REASON_INVALID_CONVERSION = "invalid_conversion_rate"
REASON_STALE_CONVERSION = "stale_conversion_rate"
REASON_AMBIGUOUS_CONVERSION = "ambiguous_conversion_rate"
REASON_MIN_VOLUME_EXCEEDS_BUDGET = "minimum_volume_exceeds_risk_budget"
REASON_BELOW_MIN_VOLUME = "calculated_volume_below_minimum"
REASON_VOLUME_ABOVE_MAXIMUM = "calculated_volume_above_maximum"
REASON_POSITION_LIMIT = "max_concurrent_positions_reached"
REASON_AGGREGATE_RISK = "aggregate_open_risk_exceeded"
REASON_EXPOSURE_LIMIT = "exposure_limit_exceeded"
REASON_MARGIN_LIMIT = "margin_limit_exceeded"
REASON_CORRELATION_LIMIT = "correlated_exposure_exceeded"
REASON_HEDGING_FORBIDDEN = "hedging_not_permitted"
REASON_ENGINE_ERROR = "sizing_engine_error"

_EPS = 1e-9


class _Reject(Exception):
    """Internal control flow: a request that must not produce a volume."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _decimals_for(step: float) -> int:
    """Decimal places needed to represent one volume step exactly."""
    if not math.isfinite(step) or step <= 0:
        return 0
    text = f"{step:.10f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def floor_to_step(value: float, step: float) -> float:
    """Largest multiple of ``step`` that is not greater than ``value``."""
    if not (_finite(value) and _finite(step)) or step <= 0 or value <= 0:
        return 0.0
    places = _decimals_for(step)
    steps = math.floor(value / step + _EPS)
    candidate = round(steps * step, places + 2)
    # ``floor`` plus float error can still land a hair above the true value.
    while candidate > value + _EPS and steps > 0:
        steps -= 1
        candidate = round(steps * step, places + 2)
    return round(candidate, places + 2)


# ── evidence objects ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AccountEvidence:
    """The account facts sizing needs, read from the broker."""

    identity: str
    currency: str
    environment: str
    equity: float
    balance: float
    free_margin: float
    used_margin: float
    leverage: float
    observed_at: float
    source: str = "broker_account_info"

    @property
    def evidence_id(self) -> str:
        import hashlib
        import json

        facts = {
            "identity": self.identity,
            "currency": self.currency,
            "environment": self.environment,
            "equity": self.equity,
            "balance": self.balance,
            "free_margin": self.free_margin,
            "used_margin": self.used_margin,
            "leverage": self.leverage,
            "observed_at": self.observed_at,
            "source": self.source,
        }
        digest = hashlib.sha256(
            json.dumps(facts, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return "acct-" + digest

    def validate(self, *, now: float, max_age: float) -> None:
        if not str(self.identity or "").strip():
            raise _Reject(REASON_INVALID_ACCOUNT, "identity_missing")
        currency = str(self.currency or "").strip().upper()
        if len(currency) < 2 or not currency.isalpha():
            raise _Reject(REASON_INVALID_ACCOUNT, "currency_invalid")
        for name, value in (
            ("equity", self.equity),
            ("balance", self.balance),
            ("free_margin", self.free_margin),
        ):
            if not _finite(value):
                raise _Reject(REASON_INVALID_ACCOUNT, f"{name}_not_finite")
        for name, value in (("used_margin", self.used_margin), ("leverage", self.leverage)):
            if not _finite(value) or float(value) < 0:
                raise _Reject(REASON_INVALID_ACCOUNT, f"{name}_invalid")
        if self.equity <= 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "equity_not_positive")
        if self.leverage <= 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "leverage_not_positive")
        if not _finite(self.observed_at) or float(self.observed_at) <= 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "observation_time_missing")
        age = now - float(self.observed_at)
        if not 0 <= age <= max_age:
            raise _Reject(REASON_STALE_ACCOUNT, f"age={age:.3f}s")


@dataclass(frozen=True)
class ConversionRate:
    """One observed ``base -> quote`` rate, with provenance."""

    base: str
    quote: str
    rate: float
    observed_at: float
    source: str = "broker_quote"


@dataclass(frozen=True)
class Conversions:
    """The conversion evidence supplied to one sizing request.

    Only the *quote to account* rate is used, because FX loss accrues in the
    quote currency. The identity rate needs no market observation.
    """

    rates: tuple[ConversionRate, ...] = ()

    def resolve(
        self, base: str, quote: str, *, now: float, max_age: float
    ) -> tuple[float, str, float]:
        """Return ``(rate, source, observed_at)`` for ``base -> quote``."""
        base = str(base or "").strip().upper()
        quote = str(quote or "").strip().upper()
        if base == quote and base:
            return 1.0, "identity_same_currency", now

        direct = [
            item
            for item in self.rates
            if str(item.base).upper() == base and str(item.quote).upper() == quote
        ]
        if len(direct) > 1:
            raise _Reject(REASON_AMBIGUOUS_CONVERSION, f"{base}->{quote}:{len(direct)}")
        if direct:
            rate = direct[0]
            _check_rate(rate, now=now, max_age=max_age)
            return float(rate.rate), rate.source, float(rate.observed_at)

        inverse = [
            item
            for item in self.rates
            if str(item.base).upper() == quote and str(item.quote).upper() == base
        ]
        if len(inverse) > 1:
            raise _Reject(REASON_AMBIGUOUS_CONVERSION, f"{quote}->{base}:{len(inverse)}")
        if inverse:
            rate = inverse[0]
            _check_rate(rate, now=now, max_age=max_age)
            return (
                1.0 / float(rate.rate),
                f"inverse_of:{rate.source}",
                float(rate.observed_at),
            )

        raise _Reject(REASON_MISSING_CONVERSION, f"{base}->{quote}")


def _check_rate(rate: ConversionRate, *, now: float, max_age: float) -> None:
    if not _finite(rate.rate) or float(rate.rate) <= 0:
        raise _Reject(REASON_INVALID_CONVERSION, f"rate={rate.rate!r}")
    if not _finite(rate.observed_at) or float(rate.observed_at) <= 0:
        raise _Reject(REASON_INVALID_CONVERSION, "observation_time_missing")
    age = now - float(rate.observed_at)
    if not 0 <= age <= max_age:
        raise _Reject(REASON_STALE_CONVERSION, f"age={age:.3f}s")


@dataclass(frozen=True)
class SizingLimits:
    """Bounded parameters the operator may tighten, never widen past these."""

    max_risk_percent: float = 0.005
    max_risk_amount: float = 25.0
    max_volume: float = HARD_MAX_VOLUME
    max_positions: int = HARD_MAX_POSITIONS
    max_aggregate_open_risk_percent: float = 0.02
    max_exposure_fraction: float = 0.25
    max_margin_fraction: float = 0.10
    max_price_age_seconds: float = 15.0
    max_account_age_seconds: float = 15.0
    max_conversion_age_seconds: float = 30.0
    max_spec_age_seconds: float = 300.0
    tick_value_tolerance: float = 0.05
    allow_hedging: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_risk_percent": self.max_risk_percent,
            "max_risk_amount": self.max_risk_amount,
            "max_volume": self.max_volume,
            "max_positions": self.max_positions,
            "max_aggregate_open_risk_percent": self.max_aggregate_open_risk_percent,
            "max_exposure_fraction": self.max_exposure_fraction,
            "max_margin_fraction": self.max_margin_fraction,
            "max_price_age_seconds": self.max_price_age_seconds,
            "max_account_age_seconds": self.max_account_age_seconds,
            "max_conversion_age_seconds": self.max_conversion_age_seconds,
            "max_spec_age_seconds": self.max_spec_age_seconds,
            "tick_value_tolerance": self.tick_value_tolerance,
            "allow_hedging": self.allow_hedging,
        }


@dataclass(frozen=True)
class SizingPortfolio:
    """Existing exposure the new position would join."""

    open_positions: int = 0
    same_instrument_volume: float = 0.0
    open_risk_amount: float = 0.0
    exposure_notional_account: float = 0.0
    used_margin_account: float = 0.0
    correlation_exposure: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_positions": self.open_positions,
            "same_instrument_volume": self.same_instrument_volume,
            "open_risk_amount": self.open_risk_amount,
            "exposure_notional_account": self.exposure_notional_account,
            "used_margin_account": self.used_margin_account,
            "correlation_exposure": dict(self.correlation_exposure),
        }


@dataclass(frozen=True)
class SizingRequest:
    """Everything one sizing decision is allowed to depend on.

    There is deliberately **no** volume field and no approval field: a caller
    cannot supply the answer, only the conditions.
    """

    source_proposal_id: str
    symbol: str
    side: str
    entry_price: float
    stop_loss: float
    instrument: InstrumentSpec | None
    account: AccountEvidence | None
    conversions: Conversions
    risk_percent: float
    price_observed_at: float
    price_source: str = "broker_quote"
    take_profit: float | None = None
    portfolio: SizingPortfolio = field(default_factory=SizingPortfolio)
    limits: SizingLimits = field(default_factory=SizingLimits)
    correlation_group: str = ""
    now: float | None = None


@dataclass(frozen=True)
class SizingDecision:
    """A complete, reconstructable sizing record. It authorises nothing."""

    schema_version: str
    sizing_decision_id: str
    source_proposal_id: str
    instrument_spec_id: str
    account_evidence_id: str
    symbol: str
    side: str
    account_currency: str
    risk_budget: float
    risk_percent: float
    entry_price: float
    stop_loss: float
    take_profit: float | None
    price_distance: float
    conversion: dict[str, Any]
    contract: dict[str, Any]
    calculated_volume: float
    permitted_volume: float
    quantization: dict[str, Any]
    expected_loss_at_stop: float
    estimated_margin: float
    notional_account: float
    risk_verdict: str
    rejection_reason: str
    detail: tuple[str, ...]
    portfolio: dict[str, Any]
    limits: dict[str, Any]
    provenance: dict[str, Any]
    computed_at: float

    @property
    def within_budget(self) -> bool:
        return self.risk_verdict == VERDICT_WITHIN_BUDGET

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sizing_decision_id": self.sizing_decision_id,
            "source_proposal_id": self.source_proposal_id,
            "instrument_spec_id": self.instrument_spec_id,
            "account_evidence_id": self.account_evidence_id,
            "symbol": self.symbol,
            "side": self.side,
            "account_currency": self.account_currency,
            "risk_budget": round(self.risk_budget, 6),
            "risk_percent": self.risk_percent,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "price_distance": self.price_distance,
            "conversion": dict(self.conversion),
            "contract": dict(self.contract),
            "calculated_volume": round(self.calculated_volume, 10),
            "permitted_volume": round(self.permitted_volume, 10),
            "quantization": dict(self.quantization),
            "expected_loss_at_stop": round(self.expected_loss_at_stop, 6),
            "estimated_margin": round(self.estimated_margin, 6),
            "notional_account": round(self.notional_account, 6),
            "risk_verdict": self.risk_verdict,
            "rejection_reason": self.rejection_reason,
            "detail": list(self.detail),
            "portfolio": dict(self.portfolio),
            "limits": dict(self.limits),
            "provenance": dict(self.provenance),
            "computed_at": self.computed_at,
            "execution_authorized": False,
        }


class FXSizingEngine:
    """Deterministic sizing plus a bounded booking ledger for concurrency."""

    DEFAULT_BOOKING_TTL_SECONDS = 30.0
    MAX_HISTORY = 500

    def __init__(self, *, booking_ttl_seconds: float | None = None) -> None:
        self._lock = threading.Lock()
        self._history: list[SizingDecision] = []
        self._booked: dict[str, tuple[float, float]] = {}
        self._booking_ttl = (
            self.DEFAULT_BOOKING_TTL_SECONDS
            if booking_ttl_seconds is None
            else float(booking_ttl_seconds)
        )

    # ── public API ──────────────────────────────────────────────────────────

    def size(self, request: SizingRequest, *, book_risk: bool = False) -> SizingDecision:
        """Evaluate one request. Never raises for a bad request; never authorises."""
        clock = time.time() if request.now is None else float(request.now)
        decision_id = "size-" + uuid.uuid4().hex
        try:
            computed = self._evaluate(request, clock, decision_id)
            verdict, reason, detail = VERDICT_WITHIN_BUDGET, REASON_SIZED, computed.pop("detail")
        except _Reject as rejection:
            computed = self._rejected_shell(request, clock)
            verdict, reason, detail = VERDICT_REJECTED, rejection.code, (
                (rejection.detail,) if rejection.detail else ()
            )
        except InstrumentSpecError as exc:
            computed = self._rejected_shell(request, clock)
            verdict, reason, detail = VERDICT_REJECTED, exc.code, ((exc.detail,) if exc.detail else ())
        except Exception as exc:  # pragma: no cover - defensive, never silent
            computed = self._rejected_shell(request, clock)
            verdict, reason, detail = (
                VERDICT_REJECTED,
                REASON_ENGINE_ERROR,
                (type(exc).__name__,),
            )

        decision = SizingDecision(
            schema_version=SIZING_SCHEMA,
            sizing_decision_id=decision_id,
            source_proposal_id=str(request.source_proposal_id or ""),
            instrument_spec_id=computed["instrument_spec_id"],
            account_evidence_id=computed["account_evidence_id"],
            symbol=str(request.symbol or getattr(request.instrument, "symbol", "") or ""),
            side=str(request.side or "").strip().lower(),
            account_currency=computed["account_currency"],
            risk_budget=computed["risk_budget"],
            risk_percent=float(request.risk_percent) if _finite(request.risk_percent) else 0.0,
            entry_price=computed["entry_price"],
            stop_loss=computed["stop_loss"],
            take_profit=request.take_profit if _finite(request.take_profit) else None,
            price_distance=computed["price_distance"],
            conversion=computed["conversion"],
            contract=computed["contract"],
            calculated_volume=computed["calculated_volume"],
            permitted_volume=computed["permitted_volume"],
            quantization=computed["quantization"],
            expected_loss_at_stop=computed["expected_loss_at_stop"],
            estimated_margin=computed["estimated_margin"],
            notional_account=computed["notional_account"],
            risk_verdict=verdict,
            rejection_reason=reason,
            detail=tuple(str(item) for item in detail),
            portfolio=computed["portfolio"],
            limits=request.limits.to_dict(),
            provenance={
                **computed["provenance"],
                "engine_version": ENGINE_VERSION,
                "contract": SIZING_SCHEMA,
            },
            computed_at=clock,
        )
        self._record(decision, clock, book_risk)
        return decision

    def release(self, sizing_decision_id: str) -> bool:
        """Remove a booking that will not become a position."""
        with self._lock:
            return self._booked.pop(str(sizing_decision_id), None) is not None

    def booked_risk(self, *, now: float | None = None) -> float:
        clock = time.time() if now is None else float(now)
        with self._lock:
            self._prune(clock)
            return math.fsum(risk for risk, _ in self._booked.values())

    def history(self, limit: int = 50) -> list[SizingDecision]:
        with self._lock:
            return self._history[-limit:]

    def last(self) -> SizingDecision | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._prune(time.time())
            last = self._history[-1].to_dict() if self._history else None
            return {
                "engine_version": ENGINE_VERSION,
                "contract": SIZING_SCHEMA,
                "decision_count": len(self._history),
                "booked_risk": math.fsum(risk for risk, _ in self._booked.values()),
                "booked_decisions": len(self._booked),
                "last": last,
                "authorizes_execution": False,
            }

    # ── evaluation ──────────────────────────────────────────────────────────

    def _evaluate(
        self, request: SizingRequest, clock: float, decision_id: str
    ) -> dict[str, Any]:
        limits = request.limits

        # 1. Instrument specification --------------------------------------
        spec = request.instrument
        if spec is None:
            raise _Reject(REASON_MISSING_SPEC)
        try:
            spec.validate()
        except InstrumentSpecError as exc:
            code = (
                REASON_INVALID_SPEC
                if exc.code
                not in {
                    "invalid_tick_size",
                    "invalid_tick_value",
                    "invalid_volume_step",
                }
                else exc.code
            )
            raise _Reject(code, exc.detail or exc.code) from exc
        spec_age = clock - float(spec.observed_at)
        if not 0 <= spec_age <= limits.max_spec_age_seconds:
            raise _Reject(REASON_STALE_SPEC, f"age={spec_age:.3f}s")
        if not spec.tradable:
            raise _Reject(
                REASON_SPEC_NOT_TRADABLE,
                f"trade_mode={spec.trade_mode},calc_mode={spec.trade_calc_mode}",
            )

        # 2. Account evidence ----------------------------------------------
        account = request.account
        if account is None:
            raise _Reject(REASON_INVALID_ACCOUNT, "evidence_absent")
        account.validate(now=clock, max_age=limits.max_account_age_seconds)

        # 3. Prices and stop placement -------------------------------------
        entry = request.entry_price
        stop = request.stop_loss
        if stop is None or (isinstance(stop, bool)):
            raise _Reject(REASON_MISSING_STOP)
        if not _finite(entry) or float(entry) <= 0:
            raise _Reject(REASON_INVALID_PRICE, f"entry={entry!r}")
        if not _finite(stop) or float(stop) <= 0:
            raise _Reject(REASON_MISSING_STOP if stop in (None, 0) else REASON_INVALID_PRICE, f"stop={stop!r}")
        entry, stop = float(entry), float(stop)

        if not _finite(request.price_observed_at) or float(request.price_observed_at) <= 0:
            raise _Reject(REASON_STALE_PRICE, "observation_time_missing")
        price_age = clock - float(request.price_observed_at)
        if not 0 <= price_age <= limits.max_price_age_seconds:
            raise _Reject(REASON_STALE_PRICE, f"age={price_age:.3f}s")

        side = str(request.side or "").strip().lower()
        if side in LONG_SIDES:
            direction = 1
        elif side in SHORT_SIDES:
            direction = -1
        else:
            raise _Reject(REASON_INVALID_SIDE, side or "unset")

        if direction == 1 and stop >= entry:
            raise _Reject(REASON_INVALID_STOP, "long_stop_not_below_entry")
        if direction == -1 and stop <= entry:
            raise _Reject(REASON_INVALID_STOP, "short_stop_not_above_entry")
        price_distance = abs(entry - stop)

        if not _finite(spec.tick_size) or spec.tick_size <= 0:
            raise _Reject(REASON_INVALID_TICK_SIZE)
        if price_distance < spec.tick_size:
            raise _Reject(
                REASON_STOP_BELOW_TICK, f"distance={price_distance} tick={spec.tick_size}"
            )
        broker_minimum = max(0, int(spec.stops_level_points)) * float(spec.point)
        if broker_minimum > 0 and price_distance < broker_minimum:
            raise _Reject(
                REASON_STOP_BELOW_BROKER,
                f"distance={price_distance} broker_min={broker_minimum}",
            )

        # 4. Risk budget ----------------------------------------------------
        risk_percent = request.risk_percent
        if not _finite(risk_percent) or not 0 < float(risk_percent) <= limits.max_risk_percent:
            raise _Reject(
                REASON_INVALID_RISK_PERCENT,
                f"percent={risk_percent!r} limit={limits.max_risk_percent}",
            )
        risk_percent = float(risk_percent)
        risk_budget = min(
            float(account.equity) * risk_percent,
            float(limits.max_risk_amount),
        )
        if not _finite(risk_budget) or risk_budget <= 0:
            raise _Reject(REASON_RISK_BUDGET_INVALID, f"budget={risk_budget!r}")

        # 5. Quote -> account conversion ------------------------------------
        rate, rate_source, rate_observed_at = request.conversions.resolve(
            spec.quote_currency,
            account.currency,
            now=clock,
            max_age=limits.max_conversion_age_seconds,
        )
        if not _finite(rate) or rate <= 0:
            raise _Reject(REASON_INVALID_CONVERSION, f"rate={rate!r}")

        # 6. Broker tick value must agree with the contract it claims -------
        if not _finite(spec.tick_value) or spec.tick_value <= 0:
            raise _Reject(REASON_INVALID_TICK_VALUE)
        expected_tick_value = float(spec.tick_size) * float(spec.contract_size) * rate
        if expected_tick_value > 0:
            deviation = abs(float(spec.tick_value) - expected_tick_value) / expected_tick_value
            if deviation > limits.tick_value_tolerance:
                raise _Reject(
                    REASON_TICK_VALUE_INCONSISTENT,
                    f"broker={spec.tick_value} expected={expected_tick_value:.8f} dev={deviation:.4f}",
                )

        # 7. Loss per lot and raw volume ------------------------------------
        loss_per_lot_quote = price_distance * float(spec.contract_size)
        loss_per_lot_account = loss_per_lot_quote * rate
        if not _finite(loss_per_lot_account) or loss_per_lot_account <= 0:
            raise _Reject(REASON_INVALID_SPEC, "loss_per_lot_not_positive")
        calculated_volume = risk_budget / loss_per_lot_account

        # 8. Quantise down, cap, and never let rounding raise the risk ------
        permitted = floor_to_step(calculated_volume, float(spec.volume_step))
        cap_reason = ""
        volume_cap = min(float(spec.volume_max), float(limits.max_volume))
        if permitted > volume_cap:
            permitted = floor_to_step(volume_cap, float(spec.volume_step))
            cap_reason = "operator_or_broker_volume_cap"

        if permitted < float(spec.volume_min):
            minimum_risk = float(spec.volume_min) * loss_per_lot_account
            if minimum_risk > risk_budget + _EPS:
                raise _Reject(
                    REASON_MIN_VOLUME_EXCEEDS_BUDGET,
                    f"minimum_risk={minimum_risk:.4f} budget={risk_budget:.4f}",
                )
            raise _Reject(
                REASON_BELOW_MIN_VOLUME,
                f"calculated={calculated_volume:.8f} minimum={spec.volume_min}",
            )

        expected_loss = permitted * loss_per_lot_account
        guard = 0
        while expected_loss > risk_budget + _EPS and permitted > float(spec.volume_min) and guard < 3:
            permitted = floor_to_step(permitted - float(spec.volume_step), float(spec.volume_step))
            expected_loss = permitted * loss_per_lot_account
            guard += 1
        if expected_loss > risk_budget + _EPS:
            raise _Reject(
                REASON_MIN_VOLUME_EXCEEDS_BUDGET,
                f"quantised_loss={expected_loss:.4f} budget={risk_budget:.4f}",
            )
        if permitted > float(spec.volume_max):
            raise _Reject(REASON_VOLUME_ABOVE_MAXIMUM, f"volume={permitted}")

        # 9. Notional and margin -------------------------------------------
        notional = permitted * float(spec.contract_size) * entry * rate
        margin = notional / float(account.leverage)
        if not _finite(notional) or not _finite(margin) or margin < 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "margin_unusable")

        # 10. Portfolio conditions -----------------------------------------
        portfolio = request.portfolio
        if isinstance(portfolio.open_positions, bool) or portfolio.open_positions < 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "open_positions_invalid")
        if portfolio.open_positions + 1 > max(1, int(limits.max_positions)):
            raise _Reject(
                REASON_POSITION_LIMIT,
                f"open={portfolio.open_positions} limit={limits.max_positions}",
            )

        existing_risk = float(portfolio.open_risk_amount or 0.0)
        if not _finite(existing_risk) or existing_risk < 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "open_risk_invalid")
        booked = self._unbooked_risk(request.correlation_group, clock)
        aggregate_after = existing_risk + booked + expected_loss
        aggregate_limit = float(account.equity) * float(limits.max_aggregate_open_risk_percent)
        if aggregate_after > aggregate_limit + _EPS:
            raise _Reject(
                REASON_AGGREGATE_RISK,
                f"after={aggregate_after:.4f} limit={aggregate_limit:.4f}",
            )

        existing_exposure = float(portfolio.exposure_notional_account or 0.0)
        if not _finite(existing_exposure) or existing_exposure < 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "exposure_invalid")
        exposure_after = existing_exposure + notional
        exposure_limit = float(account.equity) * float(limits.max_exposure_fraction)
        if exposure_after > exposure_limit + _EPS:
            raise _Reject(
                REASON_EXPOSURE_LIMIT,
                f"after={exposure_after:.4f} limit={exposure_limit:.4f}",
            )

        used_margin = float(portfolio.used_margin_account or 0.0)
        if not _finite(used_margin) or used_margin < 0:
            raise _Reject(REASON_INVALID_ACCOUNT, "used_margin_invalid")
        margin_after = used_margin + margin
        margin_limit = min(
            float(account.free_margin) + used_margin,
            float(account.equity) * float(limits.max_margin_fraction),
        )
        if margin_after > margin_limit + _EPS:
            raise _Reject(
                REASON_MARGIN_LIMIT,
                f"after={margin_after:.4f} limit={margin_limit:.4f}",
            )
        if margin > float(account.free_margin) + _EPS:
            raise _Reject(
                REASON_MARGIN_LIMIT,
                f"margin={margin:.4f} free_margin={account.free_margin:.4f}",
            )

        group = str(request.correlation_group or "").strip().upper()
        if group:
            current_group = dict(portfolio.correlation_exposure).get(group, 0.0)
            if not _finite(current_group) or current_group < 0:
                raise _Reject(REASON_INVALID_ACCOUNT, "correlation_exposure_invalid")
            if current_group + notional > exposure_limit + _EPS:
                raise _Reject(
                    REASON_CORRELATION_LIMIT,
                    f"group={group} after={current_group + notional:.4f} limit={exposure_limit:.4f}",
                )

        same_volume = float(portfolio.same_instrument_volume or 0.0)
        hedging = False
        if _finite(same_volume) and abs(same_volume) > _EPS:
            if same_volume * direction < 0:
                hedging = True
                if not limits.allow_hedging:
                    raise _Reject(
                        REASON_HEDGING_FORBIDDEN,
                        f"existing={same_volume} new_side={side}",
                    )

        steps = int(round(permitted / float(spec.volume_step)))
        detail: list[str] = [
            f"loss_per_lot_account={loss_per_lot_account:.6f}",
            f"quote_to_account={rate:.8f}",
        ]
        if cap_reason:
            detail.append(cap_reason)
        if hedging:
            detail.append("hedge_against_existing_position")

        return {
            "instrument_spec_id": spec.spec_id,
            "account_evidence_id": account.evidence_id,
            "account_currency": str(account.currency).upper(),
            "risk_budget": risk_budget,
            "entry_price": entry,
            "stop_loss": stop,
            "price_distance": price_distance,
            "conversion": {
                "from_currency": spec.quote_currency,
                "to_currency": str(account.currency).upper(),
                "rate": rate,
                "source": rate_source,
                "observed_at": rate_observed_at,
            },
            "contract": {
                "contract_size": spec.contract_size,
                "volume_min": spec.volume_min,
                "volume_max": spec.volume_max,
                "volume_step": spec.volume_step,
                "tick_size": spec.tick_size,
                "tick_value": spec.tick_value,
                "tick_value_expected": expected_tick_value,
                "digits": spec.digits,
                "point": spec.point,
                "stops_level_points": spec.stops_level_points,
                "loss_per_lot_quote": loss_per_lot_quote,
                "loss_per_lot_account": loss_per_lot_account,
            },
            "calculated_volume": calculated_volume,
            "permitted_volume": permitted,
            "quantization": {
                "raw_volume": calculated_volume,
                "step": spec.volume_step,
                "steps": steps,
                "rounded": "down",
                "permitted_volume": permitted,
                "residual_volume": round(calculated_volume - permitted, 12),
                "capped": bool(cap_reason),
                "cap_reason": cap_reason,
            },
            "expected_loss_at_stop": expected_loss,
            "estimated_margin": margin,
            "notional_account": notional,
            "portfolio": {
                **portfolio.to_dict(),
                "booked_risk": booked,
                "aggregate_open_risk_after": aggregate_after,
                "aggregate_open_risk_limit": aggregate_limit,
                "exposure_after": exposure_after,
                "exposure_limit": exposure_limit,
                "margin_after": margin_after,
                "margin_limit": margin_limit,
                "correlation_group": group,
                "hedges_existing_position": hedging,
            },
            "provenance": {
                "spec_source": spec.source,
                "spec_observed_at": spec.observed_at,
                "account_source": account.source,
                "account_observed_at": account.observed_at,
                "account_environment": account.environment,
                "account_identity": account.identity,
                "broker": spec.broker,
                "server": spec.server,
                "price_source": str(request.price_source or ""),
                "price_observed_at": float(request.price_observed_at),
                "margin_basis": "notional_over_account_leverage",
                "commission_basis": "not_included",
            },
            "detail": detail,
        }

    def _rejected_shell(self, request: SizingRequest, clock: float) -> dict[str, Any]:
        """Zero-volume record preserving whatever evidence was supplied."""
        spec = request.instrument
        account = request.account
        entry = float(request.entry_price) if _finite(request.entry_price) else 0.0
        stop = float(request.stop_loss) if _finite(request.stop_loss) else 0.0
        return {
            "instrument_spec_id": spec.spec_id if spec is not None else "",
            "account_evidence_id": account.evidence_id if account is not None else "",
            "account_currency": str(getattr(account, "currency", "") or "").upper(),
            "risk_budget": (
                min(
                    float(account.equity) * float(request.risk_percent),
                    float(request.limits.max_risk_amount),
                )
                if account is not None and _finite(request.risk_percent)
                else 0.0
            ),
            "entry_price": entry,
            "stop_loss": stop,
            "price_distance": abs(entry - stop) if entry and stop else 0.0,
            "conversion": {},
            # The record's shape does not depend on the verdict: a rejection
            # still reports every contract field, with ``None`` where the
            # arithmetic could not be reached.
            "contract": {
                "contract_size": getattr(spec, "contract_size", None),
                "volume_min": getattr(spec, "volume_min", None),
                "volume_max": getattr(spec, "volume_max", None),
                "volume_step": getattr(spec, "volume_step", None),
                "tick_size": getattr(spec, "tick_size", None),
                "tick_value": getattr(spec, "tick_value", None),
                "tick_value_expected": None,
                "digits": getattr(spec, "digits", None),
                "point": getattr(spec, "point", None),
                "stops_level_points": getattr(spec, "stops_level_points", None),
                "loss_per_lot_quote": None,
                "loss_per_lot_account": None,
            },
            "calculated_volume": 0.0,
            "permitted_volume": 0.0,
            "quantization": {
                "raw_volume": 0.0,
                "step": getattr(spec, "volume_step", None),
                "steps": 0,
                "rounded": "not_computed",
                "permitted_volume": 0.0,
                "residual_volume": 0.0,
                "capped": False,
                "cap_reason": "",
            },
            "expected_loss_at_stop": 0.0,
            "estimated_margin": 0.0,
            "notional_account": 0.0,
            "portfolio": request.portfolio.to_dict(),
            "provenance": {
                "spec_source": getattr(spec, "source", ""),
                "account_source": getattr(account, "source", ""),
                "broker": getattr(spec, "broker", ""),
                "server": getattr(spec, "server", ""),
                "price_source": str(request.price_source or ""),
                "price_observed_at": float(request.price_observed_at)
                if _finite(request.price_observed_at)
                else 0.0,
            },
        }

    # ── booking ledger ─────────────────────────────────────────────────────

    def _record(self, decision: SizingDecision, clock: float, book_risk: bool) -> None:
        with self._lock:
            self._history.append(decision)
            if len(self._history) > self.MAX_HISTORY:
                self._history = self._history[-self.MAX_HISTORY:]
            if book_risk and decision.within_budget and decision.expected_loss_at_stop > 0:
                self._prune(clock)
                self._booked[decision.sizing_decision_id] = (
                    decision.expected_loss_at_stop,
                    clock + self._booking_ttl,
                )

    def _prune(self, clock: float) -> None:
        expired = [key for key, (_, expiry) in self._booked.items() if expiry <= clock]
        for key in expired:
            del self._booked[key]

    def _unbooked_risk(self, group: str, clock: float) -> float:
        with self._lock:
            self._prune(clock)
            return math.fsum(risk for risk, _ in self._booked.values())


# ── singleton ────────────────────────────────────────────────────────────────

_engine: FXSizingEngine | None = None
_engine_lock = threading.Lock()


def get_sizing_engine() -> FXSizingEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FXSizingEngine()
    return _engine
