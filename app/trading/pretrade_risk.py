"""R16.2 — deterministic pre-trade risk, cost and permit issuing.

Why this module exists
----------------------
R16.1 answered "how large may this position be?" (:mod:`app.trading.fx_sizing`).
That is necessary but not sufficient: a volume that fits the risk budget can
still be unacceptable because the spread is wide, the session is closed, the
instrument already carries exposure, the day's loss limit is spent, or the
account would breach its drawdown limit. Those are *independent* checks with
different inputs, so they live here rather than inside the sizing formula.

Design rules
------------
* Pure arithmetic. No model output, no confidence score, no broker calls.
* Every monetary figure is reproducible from the recorded inputs, and the
  permit carries a digest of those inputs so an auditor can re-run it.
* Anything unknown is **missing**, never zero. Commission and financing are
  only included when the deployment supplies them; otherwise the cost record
  says ``unavailable`` and names the missing input instead of pretending the
  trade is free.
* Portfolio-level limits reject rather than silently shrink, matching the
  R16.1 decision: a caller must not receive a smaller trade than it asked for.
* A permit is single-use and expires. Issuing is content-addressed, so the same
  request produces the same id, and consuming it twice is refused — an approval
  cannot be replayed.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

from .instrument_spec import InstrumentSpec, InstrumentSpecError
from .mt5_governance import LONG_SIDES, SHORT_SIDES  # single governance source

SCHEMA = "niblit.pretrade-risk/1"
ENGINE_VERSION = "pretrade-risk/1.0.0"

PERMIT_TTL_SECONDS = 30.0

# ── reason codes (stable: tests and the operating desk assert on them) ───────
REASON_PERMITTED = "within_pretrade_limits"
REASON_NOT_ISSUED = "permit_not_issued"
REASON_INVALID_VOLUME = "invalid_volume"
REASON_VOLUME_ABOVE_MAXIMUM = "volume_above_maximum"
REASON_VOLUME_NOT_ALIGNED = "volume_not_aligned_to_step"
REASON_INVALID_PRICE = "invalid_price"
REASON_INVALID_STOP = "invalid_stop_placement"
REASON_MISSING_SPEC = "missing_contract_specification"
REASON_INVALID_SPEC = "invalid_contract_specification"
REASON_MISSING_ACCOUNT = "missing_account_equity"
REASON_STALE_QUOTE = "stale_quote"
REASON_SPREAD_WIDE = "spread_too_wide"
REASON_SPREAD_MISSING = "spread_not_observable"
REASON_MISSING_CONVERSION = "missing_conversion_rate"
REASON_STALE_CONVERSION = "stale_conversion_rate"
REASON_SESSION_CLOSED = "outside_session"
REASON_MAX_POSITIONS = "max_positions_reached"
REASON_MAX_POSITIONS_INSTRUMENT = "max_positions_in_instrument_reached"
REASON_INSTRUMENT_VOLUME = "instrument_volume_limit_exceeded"
REASON_DAILY_LOSS = "daily_loss_limit_reached"
REASON_DRAWDOWN = "drawdown_limit_reached"
REASON_EXPOSURE = "aggregate_exposure_limit_exceeded"
REASON_CORRELATED = "correlated_exposure_limit_exceeded"
REASON_MARGIN = "margin_limit_exceeded"
REASON_RISK_BUDGET = "risk_budget_exceeded"
REASON_COST_UNAVAILABLE = "cost_input_unavailable"
REASON_VOLATILITY_MISSING = "volatility_not_observable"
REASON_VOLATILITY_STALE = "stale_volatility"
REASON_VOLATILITY_HIGH = "volatility_limit_exceeded"
REASON_ENGINE_ERROR = "pretrade_engine_error"

_EPS = 1e-9


class PreTradeError(ValueError):
    """A request that cannot be evaluated at all."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _digest(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


# ── inputs ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ConversionInput:
    """A quote->account conversion with provenance and freshness.

    ``rate`` is how many account-currency units one quote-currency unit buys.
    """

    rate: float | None
    source: str = ""
    observed_at: float = 0.0
    max_age_seconds: float = 60.0

    def usable(self, now: float) -> tuple[bool, str]:
        if self.rate is None:
            return False, REASON_MISSING_CONVERSION
        if not _finite(self.rate) or float(self.rate) <= 0:
            return False, REASON_MISSING_CONVERSION
        if not self.source:
            return False, REASON_MISSING_CONVERSION
        if not _finite(self.observed_at) or now - float(self.observed_at) > self.max_age_seconds:
            return False, REASON_STALE_CONVERSION
        return True, ""


@dataclass(frozen=True)
class VolatilityInput:
    """A market-volatility measurement with provenance and a freshness window.

    ``value_price`` is the measured average true range in quote-price units.
    The risk engine converts it to points with the instrument point and checks
    it against the configured cap.
    """

    value_price: float | None = None
    measure: str = "atr14_5m"
    source: str = ""
    observed_at: float = 0.0
    max_age_seconds: float = 1800.0


@dataclass(frozen=True)
class CostInputs:
    """Explicit cost configuration. Absence is meaningful, not zero.

    ``commission_per_lot`` and ``financing_per_lot_per_day`` default to ``None``
    because the desktop has no broker evidence for them. A deployment that
    knows them supplies both value and source.
    """

    slippage_points: float = 0.0
    slippage_source: str = "assumption:pretrade-risk/1.0.0"
    commission_per_lot: float | None = None
    commission_source: str = ""
    financing_per_lot_per_day: float | None = None
    financing_source: str = ""


@dataclass(frozen=True)
class PositionExposure:
    """One already-open position, as the risk engine must see it."""

    symbol: str
    side: str
    volume: float
    entry_price: float
    quote_currency: str = ""
    account_risk_amount: float = 0.0


@dataclass(frozen=True)
class RiskLimits:
    max_volume: float = 0.10
    max_spread_points: float = 20.0
    max_volatility_points: float | None = None
    max_positions: int = 3
    max_positions_per_instrument: int = 1
    max_instrument_volume: float = 0.10
    max_gross_notional_fraction: float = 0.50
    max_correlated_notional_fraction: float = 0.30
    max_daily_loss_fraction: float = 0.03
    max_drawdown_fraction: float = 0.10
    max_risk_per_trade_fraction: float = 0.01
    session_start_hour_utc: int = 0
    session_end_hour_utc: int = 24
    margin_leverage: float = 1.0
    permit_ttl_seconds: float = PERMIT_TTL_SECONDS
    # When True, an incomplete cost model blocks the trade. The desktop leaves
    # it False because commission/financing are genuinely unknown here; the
    # permit then carries the missing inputs instead of assuming zero.
    require_complete_costs: bool = False

    def validate(self) -> None:
        for name in (
            "max_volume",
            "max_spread_points",
            "max_instrument_volume",
            "max_gross_notional_fraction",
            "max_correlated_notional_fraction",
            "max_daily_loss_fraction",
            "max_drawdown_fraction",
            "max_risk_per_trade_fraction",
            "margin_leverage",
            "permit_ttl_seconds",
        ):
            value = getattr(self, name)
            if not _finite(value) or float(value) <= 0:
                raise PreTradeError("invalid_limits", f"{name}={value!r}")
        if not 0 <= self.session_start_hour_utc <= 24:
            raise PreTradeError("invalid_limits", "session_start_hour_utc")
        if not 0 <= self.session_end_hour_utc <= 24:
            raise PreTradeError("invalid_limits", "session_end_hour_utc")
        if self.max_volatility_points is not None:
            if not _finite(self.max_volatility_points) or float(self.max_volatility_points) <= 0:
                raise PreTradeError("invalid_limits",
                                    f"max_volatility_points={self.max_volatility_points!r}")
        if self.max_positions < 1 or self.max_positions_per_instrument < 1:
            raise PreTradeError("invalid_limits", "position limits")


@dataclass(frozen=True)
class PreTradeRequest:
    """Everything the decision depends on. No model output, no confidence."""

    symbol: str
    side: str
    volume: float
    entry_price: float
    stop_loss: float
    instrument: InstrumentSpec | None
    account_currency: str
    account_equity: float
    balance: float
    day_start_equity: float
    peak_equity: float
    bid: float
    ask: float
    point: float
    quote_observed_at: float
    quote_source: str
    max_quote_age_seconds: float = 5.0
    conversions: tuple[ConversionInput, ...] = ()
    open_positions: tuple[PositionExposure, ...] = ()
    volatility: VolatilityInput | None = None
    limits: RiskLimits = field(default_factory=RiskLimits)
    costs: CostInputs = field(default_factory=CostInputs)
    session_hour_utc: int = 0
    session_weekday: int = 0
    trading_day_open: bool = True


# ── outputs ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CostBreakdown:
    spread_cost: float
    slippage_cost: float
    commission_cost: float | None
    financing_cost: float | None
    total_known_cost: float
    status: str
    missing: tuple[str, ...]
    spread_points: float
    assumptions: tuple[str, ...] = ()
    slippage_points: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread_cost": round(self.spread_cost, 10),
            "slippage_cost": round(self.slippage_cost, 10),
            "commission_cost": None if self.commission_cost is None else round(self.commission_cost, 10),
            "financing_cost": None if self.financing_cost is None else round(self.financing_cost, 10),
            "total_known_cost": round(self.total_known_cost, 10),
            "status": self.status,
            "missing": list(self.missing),
            "spread_points": round(self.spread_points, 10),
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True)
class RiskCheck:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class RiskPermit:
    permit_id: str
    permitted: bool
    reason: str
    detail: str
    permits: tuple[RiskCheck, ...]
    symbol: str
    side: str
    permitted_volume: float
    entry_price: float
    stop_loss: float
    account_currency: str
    quote_currency: str
    quote_to_account_rate: float
    conversion_source: str
    contract_size: float
    notional_account: float
    margin_required: float
    max_loss_at_stop: float
    risk_fraction: float
    spread_points: float
    costs: CostBreakdown
    inputs_digest: str
    issued_at: float
    expires_at: float
    volatility_points: float | None = None
    volatility_measure: str = ""
    volatility_source: str = ""
    environment: str = "desktop-evaluation"
    consumed_at: float | None = None
    engine_version: str = ENGINE_VERSION
    execution_authorized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "permit_id": self.permit_id,
            "permitted": self.permitted,
            "reason": self.reason,
            "detail": self.detail,
            "permits": [c.to_dict() for c in self.permits],
            "symbol": self.symbol,
            "side": self.side,
            "permitted_volume": round(self.permitted_volume, 10),
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "account_currency": self.account_currency,
            "quote_currency": self.quote_currency,
            "quote_to_account_rate": self.quote_to_account_rate,
            "conversion_source": self.conversion_source,
            "contract_size": self.contract_size,
            "notional_account": round(self.notional_account, 6),
            "margin_required": round(self.margin_required, 6),
            "max_loss_at_stop": round(self.max_loss_at_stop, 6),
            "risk_fraction": round(self.risk_fraction, 10),
            "spread_points": round(self.spread_points, 6),
            "volatility_points": self.volatility_points,
            "volatility_measure": self.volatility_measure,
            "volatility_source": self.volatility_source,
            "costs": self.costs.to_dict(),
            "inputs_digest": self.inputs_digest,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "consumed_at": self.consumed_at,
            "environment": self.environment,
            "engine_version": self.engine_version,
            "execution_authorized": False,
        }


# ── engine ──────────────────────────────────────────────────────────────────


def _alignment(volume: float, step: float) -> bool:
    if step <= 0:
        return False
    return abs(round(volume / step) * step - volume) < 1e-9


class PreTradeRiskEngine:
    """Issue deterministic, single-use risk permits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._permits: dict[str, tuple[RiskPermit, dict[str, Any]]] = {}
        # Refusals are retained (bounded) so a later submit of a refused id
        # reports the risk reason instead of an unhelpful "never issued".
        self._refusals: dict[str, RiskPermit] = {}

    # ── evaluation ──────────────────────────────────────────────────────

    def evaluate(self, request: PreTradeRequest, *, now: float | None = None) -> RiskPermit:
        stamp = float(now if now is not None else time.time())
        checks: list[RiskCheck] = []
        reasons: list[str] = []

        def check(name: str, passed: bool, code: str, detail: str = "") -> None:
            checks.append(RiskCheck(name, passed, detail))
            if not passed:
                reasons.append(code)

        limits = request.limits
        try:
            limits.validate()
        except PreTradeError as exc:
            return self._rejected(request, stamp, [RiskCheck("limits", False, str(exc))], REASON_ENGINE_ERROR, str(exc))

        spec = request.instrument
        try:
            if spec is None:
                raise InstrumentSpecError(REASON_MISSING_SPEC)
            spec.validate()
            check("instrument_specification", True, "ok", spec.spec_id if hasattr(spec, "spec_id") else spec.symbol)
        except InstrumentSpecError as exc:
            code = REASON_INVALID_SPEC if exc.code != REASON_MISSING_SPEC else REASON_MISSING_SPEC
            check("instrument_specification", False, code, str(exc))
            return self._rejected(request, stamp, checks, code, str(exc))

        side = str(request.side).strip().lower()
        is_long = side in LONG_SIDES
        valid_side = is_long or side in SHORT_SIDES
        check("side", valid_side, "invalid_side", side)
        if not valid_side:
            return self._rejected(request, stamp, checks, "invalid_side", side)

        volume_ok = _finite(request.volume) and float(request.volume) > 0
        check("volume_positive", volume_ok, REASON_INVALID_VOLUME, repr(request.volume))
        if not volume_ok:
            return self._rejected(request, stamp, checks, REASON_INVALID_VOLUME, repr(request.volume))

        check("volume_step", _alignment(float(request.volume), spec.volume_step), REASON_VOLUME_NOT_ALIGNED,
              f"volume={request.volume} step={spec.volume_step}")
        check("volume_range",
              spec.volume_min - _EPS <= float(request.volume) <= spec.volume_max + _EPS,
              "volume_outside_broker_range", f"{spec.volume_min}..{spec.volume_max}")
        check("volume_limit", float(request.volume) <= limits.max_volume + _EPS, REASON_VOLUME_ABOVE_MAXIMUM,
              f"requested={request.volume} limit={limits.max_volume}")

        price_ok = _finite(request.entry_price) and request.entry_price > 0
        bid_ok = _finite(request.bid) and request.bid > 0
        ask_ok = _finite(request.ask) and request.ask > 0
        check("quote_present", price_ok and bid_ok and ask_ok, REASON_INVALID_PRICE,
              f"entry={request.entry_price} bid={request.bid} ask={request.ask}")
        quote_fresh = _finite(request.quote_observed_at) and (stamp - request.quote_observed_at) <= request.max_quote_age_seconds
        check("quote_fresh", quote_fresh, REASON_STALE_QUOTE,
              f"age={stamp - float(request.quote_observed_at or 0):.1f}s")

        stop_ok = _finite(request.stop_loss) and (
            request.stop_loss < request.entry_price if is_long else request.stop_loss > request.entry_price
        )
        check("stop_placement", stop_ok, REASON_INVALID_STOP,
              f"entry={request.entry_price} stop={request.stop_loss} side={side}")

        point = request.point if _finite(request.point) and request.point > 0 else spec.point
        spread_points = 0.0
        if bid_ok and ask_ok:
            spread_points = max(0.0, (float(request.ask) - float(request.bid)) / point) if point else 0.0
            check("spread_observable", float(request.ask) >= float(request.bid), REASON_SPREAD_MISSING,
                  f"bid={request.bid} ask={request.ask}")
            check("spread_limit", spread_points <= limits.max_spread_points + _EPS, REASON_SPREAD_WIDE,
                  f"spread={spread_points:.1f}pt limit={limits.max_spread_points}pt")
        else:
            check("spread_observable", False, REASON_SPREAD_MISSING, "bid/ask unavailable")

        volatility_points_value: float | None = None
        volatility_cap = limits.max_volatility_points
        if volatility_cap is not None:
            volatility = request.volatility
            observable = (
                volatility is not None
                and volatility.value_price is not None
                and _finite(volatility.value_price)
                and float(volatility.value_price) > 0
                and bool(volatility.source)
            )
            check("volatility_observable", observable, REASON_VOLATILITY_MISSING,
                  f"measure={getattr(volatility, 'measure', '') or 'none'} "
                  f"source={getattr(volatility, 'source', '') or 'none'}")
            if observable:
                volatility_points_value = float(volatility.value_price) / point if point else 0.0
                vol_observed = float(volatility.observed_at or 0.0)
                vol_fresh = _finite(vol_observed) and (stamp - vol_observed) <= float(volatility.max_age_seconds)
                check("volatility_fresh", vol_fresh, REASON_VOLATILITY_STALE,
                      f"age={stamp - vol_observed:.1f}s max={volatility.max_age_seconds}s "
                      f"measure={volatility.measure}")
                check("volatility_limit", volatility_points_value <= float(volatility_cap) + _EPS,
                      REASON_VOLATILITY_HIGH,
                      f"volatility={volatility_points_value:.1f}pt limit={volatility_cap}pt")

        equity_ok = _finite(request.account_equity) and request.account_equity > 0
        check("account_equity", equity_ok, REASON_MISSING_ACCOUNT, repr(request.account_equity))
        if not equity_ok:
            return self._rejected(request, stamp, checks, REASON_MISSING_ACCOUNT, repr(request.account_equity))

        # Conversion: same-currency is exact and needs no rate.
        quote_ccy = (spec.quote_currency or "").upper()
        account_ccy = (request.account_currency or "").upper()
        if quote_ccy and account_ccy and quote_ccy == account_ccy:
            rate, conv_ok, conv_code, conv_source = 1.0, True, "", "identity:quote_matches_account"
        else:
            rate, conv_ok, conv_code, conv_source = self._select_conversion(request, stamp)
        check("conversion", conv_ok, conv_code, f"{quote_ccy}->{account_ccy} source={conv_source or 'none'}")

        # Portfolio state.
        open_positions = tuple(request.open_positions)
        same_symbol = [p for p in open_positions if p.symbol == request.symbol]
        check("position_count", len(open_positions) < limits.max_positions, REASON_MAX_POSITIONS,
              f"open={len(open_positions)} limit={limits.max_positions}")
        check("instrument_position_count", len(same_symbol) < limits.max_positions_per_instrument,
              REASON_MAX_POSITIONS_INSTRUMENT,
              f"open={len(same_symbol)} limit={limits.max_positions_per_instrument}")
        instrument_volume = sum(p.volume for p in same_symbol) + float(request.volume)
        check("instrument_volume", instrument_volume <= limits.max_instrument_volume + _EPS,
              REASON_INSTRUMENT_VOLUME, f"after={instrument_volume:.2f} limit={limits.max_instrument_volume}")

        if conv_ok:
            notional = self._notional(request, spec, rate)
            gross = sum(self._position_notional(p, rate) for p in open_positions) + notional
            check("gross_exposure", gross <= limits.max_gross_notional_fraction * request.account_equity + _EPS,
                  REASON_EXPOSURE, f"gross={gross:.2f} limit={limits.max_gross_notional_fraction * request.account_equity:.2f}")
            correlated = self._correlated_notional(request, spec, notional, open_positions, rate)
            check("correlated_exposure",
                  correlated <= limits.max_correlated_notional_fraction * request.account_equity + _EPS,
                  REASON_CORRELATED, f"correlated={correlated:.2f} "
                  f"limit={limits.max_correlated_notional_fraction * request.account_equity:.2f}")
            margin = notional / max(1.0, limits.margin_leverage)
        else:
            notional = 0.0
            margin = 0.0

        day_loss = max(0.0, request.day_start_equity - request.account_equity)
        check("daily_loss", day_loss <= limits.max_daily_loss_fraction * max(request.day_start_equity, 1e-9) + _EPS,
              REASON_DAILY_LOSS, f"day_loss={day_loss:.2f}")
        peak = max(request.peak_equity, request.account_equity, 1e-9)
        drawdown = max(0.0, (peak - request.account_equity) / peak)
        check("drawdown", drawdown <= limits.max_drawdown_fraction + _EPS, REASON_DRAWDOWN, f"drawdown={drawdown:.4f}")

        in_session = self._in_session(request, limits)
        check("session", in_session, REASON_SESSION_CLOSED,
              f"hour={request.session_hour_utc} window={limits.session_start_hour_utc}-{limits.session_end_hour_utc}")

        # Cost and per-trade risk (only meaningful with a conversion rate).
        costs = self._costs(request, spec, rate if conv_ok else 0.0, spread_points)
        if limits.require_complete_costs and costs.status != "complete":
            check("cost_completeness", False, REASON_COST_UNAVAILABLE, ",".join(costs.missing))

        if stop_ok and conv_ok:
            loss_per_lot = abs(float(request.entry_price) - float(request.stop_loss)) * spec.contract_size * rate
            max_loss = loss_per_lot * float(request.volume)
            risk_fraction = max_loss / request.account_equity
        else:
            max_loss = 0.0
            risk_fraction = float("inf")
        check("risk_budget", risk_fraction <= limits.max_risk_per_trade_fraction + _EPS, REASON_RISK_BUDGET,
              f"risk={risk_fraction if math.isfinite(risk_fraction) else 'n/a'} limit={limits.max_risk_per_trade_fraction}")
        check("margin", margin <= request.account_equity + _EPS, REASON_MARGIN, f"margin={margin:.2f}")

        ordered = tuple(checks)
        passed = not reasons
        permit = RiskPermit(
            permit_id="",
            permitted=passed,
            reason=REASON_PERMITTED if passed else reasons[0],
            detail="" if passed else "; ".join(r for r in reasons),
            permits=ordered,
            symbol=request.symbol,
            side="long" if is_long else "short",
            permitted_volume=float(request.volume) if passed else 0.0,
            entry_price=float(request.entry_price),
            stop_loss=float(request.stop_loss),
            account_currency=account_ccy,
            quote_currency=quote_ccy,
            quote_to_account_rate=rate if conv_ok else 0.0,
            conversion_source=conv_source,
            contract_size=spec.contract_size,
            notional_account=notional,
            margin_required=margin,
            max_loss_at_stop=max_loss,
            risk_fraction=risk_fraction,
            spread_points=spread_points,
            costs=costs,
            volatility_points=volatility_points_value,
            volatility_measure=(request.volatility.measure if request.volatility else ""),
            volatility_source=(request.volatility.source if request.volatility else ""),
            inputs_digest=_digest(self._request_payload(request)),
            issued_at=stamp,
            expires_at=stamp + limits.permit_ttl_seconds,
        )
        return self._finalize(permit, request)

    # ── permit registry ─────────────────────────────────────────────────

    def issue(self, request: PreTradeRequest, *, now: float | None = None) -> RiskPermit:
        permit = self.evaluate(request, now=now)
        with self._lock:
            if permit.permitted:
                self._permits[permit.permit_id] = (permit, self._request_payload(request))
            else:
                # A refusal is diagnostic only: it can never be redeemed.
                self._refusals[permit.permit_id] = permit
                self._forget_old_refusals_locked()
            self._expire_locked(permit.issued_at)
        return permit

    def validate_redemption(self, permit_id: str, *, symbol: str, side: str, volume: float,
                            now: float | None = None) -> RiskPermit:
        """Check that a permit *could* be redeemed, without burning it.

        A caller uses this before its own (transport, quote, protection) checks so
        that a rejected submission does not destroy an otherwise valid permit. The
        authoritative burn is still :meth:`consume`, under the registry lock.
        """
        stamp = float(now if now is not None else time.time())
        with self._lock:
            permit, _payload = self._redemption_entry_locked(permit_id)
            self._check_redemption_locked(permit, symbol=symbol, side=side, volume=volume, stamp=stamp)
            return permit

    def consume(self, permit_id: str, *, symbol: str, side: str, volume: float,
                now: float | None = None) -> RiskPermit:
        """Validate and atomically burn a permit; raises :class:`PreTradeError`.

        Consumption is the moment the id becomes unredeemable. It happens exactly
        once, under the registry lock, after the caller has validated everything
        else it can validate.
        """
        stamp = float(now if now is not None else time.time())
        with self._lock:
            permit, payload = self._redemption_entry_locked(permit_id)
            self._check_redemption_locked(permit, symbol=symbol, side=side, volume=volume, stamp=stamp)
            consumed = replace(permit, consumed_at=stamp)
            self._permits[permit_id] = (consumed, payload)
            return consumed

    def _redemption_entry_locked(self, permit_id: str) -> tuple[RiskPermit, dict[str, Any]]:
        entry = self._permits.get(permit_id)
        if entry is None:
            refusal = self._refusals.get(permit_id)
            if refusal is not None:
                raise PreTradeError("permit_not_permitted", refusal.reason)
            raise PreTradeError(REASON_NOT_ISSUED, permit_id)
        return entry

    @staticmethod
    def _check_redemption_locked(permit: RiskPermit, *, symbol: str, side: str,
                                 volume: float, stamp: float) -> None:
        if permit.consumed_at is not None:
            raise PreTradeError("permit_already_consumed",
                                f"consumed_at={permit.consumed_at:.3f}")
        if stamp > permit.expires_at:
            raise PreTradeError("permit_expired", f"{stamp - permit.expires_at:.1f}s past expiry")
        if permit.symbol != symbol or permit.side != side:
            raise PreTradeError("permit_scope_mismatch", f"{permit.symbol}/{permit.side}")
        if abs(permit.permitted_volume - float(volume)) > 1e-9:
            raise PreTradeError("permit_volume_mismatch",
                                f"permit={permit.permitted_volume} requested={volume}")

    def lookup(self, permit_id: str) -> RiskPermit | None:
        with self._lock:
            entry = self._permits.get(permit_id)
            if entry is not None:
                return entry[0]
            return self._refusals.get(permit_id)

    def _forget_old_refusals_locked(self, keep: int = 256) -> None:
        while len(self._refusals) > keep:
            del self._refusals[next(iter(self._refusals))]

    def _expire_locked(self, now: float) -> None:
        for key in [k for k, (p, _) in self._permits.items() if now > p.expires_at + 300]:
            del self._permits[key]
        for key in [k for k, p in self._refusals.items() if now > p.issued_at + 300]:
            del self._refusals[key]

    # ── helpers ─────────────────────────────────────────────────────────

    def _select_conversion(self, request: PreTradeRequest, now: float) -> tuple[float, bool, str, str]:
        usable = []
        for conv in request.conversions:
            ok, code = conv.usable(now)
            if ok:
                usable.append(conv)
            elif code == REASON_STALE_CONVERSION:
                return 0.0, False, code, conv.source
        if not usable:
            return 0.0, False, REASON_MISSING_CONVERSION, ""
        rates = {round(float(c.rate), 10) for c in usable}
        if len(rates) > 1:
            return 0.0, False, "ambiguous_conversion_rate", ",".join(c.source for c in usable)
        conv = usable[0]
        return float(conv.rate), True, "", conv.source

    def _notional(self, request: PreTradeRequest, spec: InstrumentSpec, rate: float) -> float:
        return float(request.volume) * spec.contract_size * float(request.entry_price) * rate

    def _position_notional(self, position: PositionExposure, rate: float) -> float:
        if position.entry_price <= 0:
            return 0.0
        return position.volume * position.entry_price * (100000.0 if position.quote_currency else 1.0) * rate

    def _correlated_notional(self, request: PreTradeRequest, spec: InstrumentSpec, notional: float,
                             open_positions: Sequence[PositionExposure], rate: float) -> float:
        base = (spec.base_currency or "").upper()
        total = notional
        for position in open_positions:
            if not base:
                continue
            if position.symbol.upper().startswith(base):
                total += self._position_notional(position, rate)
        return total

    def _in_session(self, request: PreTradeRequest, limits: RiskLimits) -> bool:
        if not request.trading_day_open:
            return False
        start, end = limits.session_start_hour_utc, limits.session_end_hour_utc
        hour = int(request.session_hour_utc) % 24
        if start == end:
            return False
        if start < end:
            return start <= hour < end
        # Window crosses midnight (e.g. 22 -> 06).
        return hour >= start or hour < end

    def _costs(self, request: PreTradeRequest, spec: InstrumentSpec, rate: float, spread_points: float) -> CostBreakdown:
        cfg = request.costs
        missing: list[str] = []
        assumptions: list[str] = [cfg.slippage_source] if cfg.slippage_source else []
        if rate <= 0:
            missing.append("quote_to_account_rate")
        value_per_price_unit = spec.contract_size * rate
        spread_cost = spread_points * (request.point if request.point > 0 else spec.point) * value_per_price_unit * float(request.volume)
        slippage_points = float(cfg.slippage_points or 0.0)
        slippage_cost = slippage_points * (request.point if request.point > 0 else spec.point) * value_per_price_unit * float(request.volume)
        if cfg.commission_per_lot is None:
            commission = None
            missing.append("commission_per_lot")
        else:
            commission = float(cfg.commission_per_lot) * float(request.volume)
        if cfg.financing_per_lot_per_day is None:
            financing = None
            missing.append("financing_per_lot_per_day")
        else:
            financing = float(cfg.financing_per_lot_per_day) * float(request.volume)
        total = spread_cost + slippage_cost + (commission or 0.0) + (financing or 0.0)
        status = "incomplete" if missing else "complete"
        return CostBreakdown(
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            commission_cost=commission,
            financing_cost=financing,
            total_known_cost=total,
            status=status,
            missing=tuple(missing),
            spread_points=spread_points,
            assumptions=tuple(assumptions),
            slippage_points=slippage_points,
        )

    def _request_payload(self, request: PreTradeRequest) -> dict[str, Any]:
        spec = request.instrument
        return {
            "schema": SCHEMA,
            "symbol": request.symbol,
            "side": request.side,
            "volume": request.volume,
            "entry_price": request.entry_price,
            "stop_loss": request.stop_loss,
            "account_currency": request.account_currency,
            "account_equity": request.account_equity,
            "balance": request.balance,
            "day_start_equity": request.day_start_equity,
            "peak_equity": request.peak_equity,
            "bid": request.bid,
            "ask": request.ask,
            "point": request.point,
            "quote_observed_at": request.quote_observed_at,
            "quote_source": request.quote_source,
            "session_hour_utc": request.session_hour_utc,
            "session_weekday": request.session_weekday,
            "trading_day_open": request.trading_day_open,
            "instrument": (
                {
                    "symbol": spec.symbol,
                    "contract_size": spec.contract_size,
                    "volume_min": spec.volume_min,
                    "volume_max": spec.volume_max,
                    "volume_step": spec.volume_step,
                    "point": spec.point,
                    "tick_size": spec.tick_size,
                    "base_currency": spec.base_currency,
                    "quote_currency": spec.quote_currency,
                    "observed_at": spec.observed_at,
                    "source": spec.source,
                }
                if spec is not None
                else None
            ),
            "conversions": [{"rate": c.rate, "source": c.source, "observed_at": c.observed_at} for c in request.conversions],
            "open_positions": [
                {"symbol": p.symbol, "side": p.side, "volume": p.volume, "entry_price": p.entry_price}
                for p in request.open_positions
            ],
            "volatility": (
                {
                    "value_price": request.volatility.value_price,
                    "measure": request.volatility.measure,
                    "source": request.volatility.source,
                    "observed_at": request.volatility.observed_at,
                    "max_age_seconds": request.volatility.max_age_seconds,
                }
                if request.volatility is not None
                else None
            ),
            "limits": {
                "max_volume": request.limits.max_volume,
                "max_spread_points": request.limits.max_spread_points,
                "max_volatility_points": request.limits.max_volatility_points,
                "max_positions": request.limits.max_positions,
                "max_instrument_volume": request.limits.max_instrument_volume,
                "max_gross_notional_fraction": request.limits.max_gross_notional_fraction,
                "max_correlated_notional_fraction": request.limits.max_correlated_notional_fraction,
                "max_daily_loss_fraction": request.limits.max_daily_loss_fraction,
                "max_drawdown_fraction": request.limits.max_drawdown_fraction,
                "max_risk_per_trade_fraction": request.limits.max_risk_per_trade_fraction,
                "session_start_hour_utc": request.limits.session_start_hour_utc,
                "session_end_hour_utc": request.limits.session_end_hour_utc,
                "margin_leverage": request.limits.margin_leverage,
            },
            "costs": {
                "slippage_points": request.costs.slippage_points,
                "commission_per_lot": request.costs.commission_per_lot,
                "financing_per_lot_per_day": request.costs.financing_per_lot_per_day,
            },
        }

    def _rejected(self, request: PreTradeRequest, stamp: float, checks: Sequence[RiskCheck],
                  code: str, detail: str) -> RiskPermit:
        costs = CostBreakdown(0.0, 0.0, None, None, 0.0, "incomplete",
                              ("commission_per_lot", "financing_per_lot_per_day"), 0.0, ())
        permit = RiskPermit(
            permit_id="",
            permitted=False,
            reason=code,
            detail=detail,
            permits=tuple(checks),
            symbol=request.symbol,
            side=str(request.side).lower(),
            permitted_volume=0.0,
            entry_price=float(request.entry_price or 0.0),
            stop_loss=float(request.stop_loss or 0.0),
            account_currency=(request.account_currency or "").upper(),
            quote_currency=((request.instrument.quote_currency if request.instrument else "") or "").upper(),
            quote_to_account_rate=0.0,
            conversion_source="",
            contract_size=float(request.instrument.contract_size) if request.instrument else 0.0,
            notional_account=0.0,
            margin_required=0.0,
            max_loss_at_stop=0.0,
            risk_fraction=float("inf"),
            spread_points=0.0,
            costs=costs,
            inputs_digest=_digest(self._request_payload(request)),
            issued_at=stamp,
            expires_at=stamp,
        )
        return self._finalize(permit, request)

    def _finalize(self, permit: RiskPermit, request: PreTradeRequest) -> RiskPermit:
        payload = {
            "schema": SCHEMA,
            "engine": ENGINE_VERSION,
            "inputs_digest": permit.inputs_digest,
            "permitted": permit.permitted,
            "reason": permit.reason,
            "symbol": permit.symbol,
            "side": permit.side,
            "volume": permit.permitted_volume,
            "issued_at": permit.issued_at,
            "expires_at": permit.expires_at,
        }
        return replace(permit, permit_id="permit-" + _digest(payload)[:24])


_ENGINE: PreTradeRiskEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_pretrade_risk_engine() -> PreTradeRiskEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = PreTradeRiskEngine()
    return _ENGINE


def reset_pretrade_risk_engine() -> None:
    """Test helper: discard issued permits only (never production state)."""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None
