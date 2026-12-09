"""R16.2 — API surface for the local execution simulator.

Every route here is authenticated by the same operator bearer token as the rest
of ``/trading``. The browser never receives a permit it can construct: permits
are issued by the server-side pre-trade engine and burned when an order is
submitted.

The ``/cycle`` route exists so the acceptance scenario is reproducible from one
documented call. It is *not* a shortcut around the architecture: it executes the
same observe -> permit -> submit -> tick -> close -> reconcile sequence the
individual routes expose, and returns every intermediate record.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..execution.local_simulator import (
    ENVIRONMENT,
    SimOrderRequest,
    SimQuote,
    SimulatorError,
    get_local_simulator,
)
from ..execution.sim_instruments import instrument_table, known_symbols, simulate_spec
from .auth import require_trading_auth
from .pretrade_risk import (
    PERMIT_TTL_SECONDS,
    ConversionInput,
    CostInputs,
    PreTradeError,
    PreTradeRequest,
    RiskLimits,
    get_pretrade_risk_engine,
)

from .mt5_governance import (  # single governance source
    HARD_MAX_POSITIONS,
    HARD_MAX_VOLUME,
)

router = APIRouter(
    prefix="/trading/sim",
    tags=["simulation"],
    dependencies=[Depends(require_trading_auth)],
)

# Permits live for PERMIT_TTL_SECONDS (30 s). This is the documented TTL and the
# only one the simulation surface configures; it is not a session length.

# Costs are only ever taken from an explicitly labelled operator schedule. With
# no schedule the cost record stays incomplete and names the missing inputs; it
# is never silently zero.
COST_SOURCE_ENV = "NIBLIT_SIM_COST_SOURCE"
COMMISSION_ENV = "NIBLIT_SIM_COMMISSION_PER_LOT"
FINANCING_ENV = "NIBLIT_SIM_FINANCING_PER_LOT_PER_DAY"
REQUIRE_COMPLETE_COSTS_ENV = "NIBLIT_SIM_REQUIRE_COMPLETE_COSTS"


def _env_cost(name: str) -> float | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        parsed = float(raw)
    except ValueError:
        return None
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def simulation_costs() -> CostInputs:
    """Operator-supplied cost schedule, or an explicitly incomplete record."""
    source = (os.getenv(COST_SOURCE_ENV) or "").strip()
    if not source:
        return CostInputs()
    commission = _env_cost(COMMISSION_ENV)
    financing = _env_cost(FINANCING_ENV)
    return CostInputs(
        commission_per_lot=commission,
        commission_source=source if commission is not None else "",
        financing_per_lot_per_day=financing,
        financing_source=source if financing is not None else "",
    )


class QuoteBody(BaseModel):
    model_config = {"extra": "forbid"}
    symbol: str = Field(min_length=3, max_length=24)
    bid: float = Field(gt=0, allow_inf_nan=False)
    ask: float = Field(gt=0, allow_inf_nan=False)
    source: str = Field(default="operator_supplied", max_length=80)


class PretradeBody(BaseModel):
    model_config = {"extra": "forbid"}
    symbol: str = Field(min_length=3, max_length=24)
    side: Literal["long", "short"]
    volume: float = Field(gt=0, le=HARD_MAX_VOLUME, allow_inf_nan=False)
    stop_loss: float = Field(gt=0, allow_inf_nan=False)
    quote_to_account_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_positions: int = Field(default=1, ge=1, le=HARD_MAX_POSITIONS)
    max_spread_points: float = Field(default=20.0, gt=0, le=200)


class OrderBody(BaseModel):
    model_config = {"extra": "forbid"}
    permit_id: str = Field(min_length=10, max_length=64)
    idempotency_key: str = Field(min_length=8, max_length=120)
    symbol: str = Field(min_length=3, max_length=24)
    side: Literal["long", "short"]
    volume: float = Field(gt=0, le=HARD_MAX_VOLUME, allow_inf_nan=False)
    stop_loss: float = Field(gt=0, allow_inf_nan=False)
    take_profit: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    note: str = Field(default="", max_length=200)


class CloseBody(BaseModel):
    model_config = {"extra": "forbid"}
    position_id: str = Field(min_length=4, max_length=64)


class CycleBody(BaseModel):
    model_config = {"extra": "forbid"}
    symbol: str = Field(default="EURUSDm", min_length=3, max_length=24)
    side: Literal["long", "short"] = "long"
    volume: float = Field(default=0.02, gt=0, le=HARD_MAX_VOLUME, allow_inf_nan=False)
    stop_loss: float = Field(gt=0, allow_inf_nan=False)
    take_profit: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    entry_bid: float = Field(gt=0, allow_inf_nan=False)
    entry_ask: float = Field(gt=0, allow_inf_nan=False)
    exit_bid: float = Field(gt=0, allow_inf_nan=False)
    exit_ask: float = Field(gt=0, allow_inf_nan=False)
    outcome: Literal["target", "stop", "manual", "hold"] = "target"
    idempotency_key: str = Field(min_length=8, max_length=120)
    quote_to_account_rate: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def _spec(symbol: str):
    try:
        return simulate_spec(symbol)
    except KeyError:
        raise HTTPException(400, f"unknown_simulation_symbol:{symbol}") from None


def _pretrade_body(body: PretradeBody, *, bid: float, ask: float,
                   observed_at: float | None = None) -> PreTradeRequest:
    sim = get_local_simulator()
    spec = _spec(body.symbol)
    account = sim.account()
    equity = float(account["equity"])
    conversions: tuple[ConversionInput, ...] = ()
    if body.quote_to_account_rate is not None:
        conversions = (
            ConversionInput(
                rate=body.quote_to_account_rate,
                source="operator_declared_simulation_rate",
                observed_at=time.time(),
                max_age_seconds=300.0,
            ),
        )
    return PreTradeRequest(
        symbol=body.symbol,
        side=body.side,
        volume=body.volume,
        entry_price=ask if body.side == "long" else bid,
        stop_loss=body.stop_loss,
        instrument=spec,
        account_currency=account["currency"],
        account_equity=equity,
        balance=float(account["balance"]),
        day_start_equity=float(account["starting_balance"]),
        peak_equity=max(float(account["starting_balance"]), equity),
        bid=bid,
        ask=ask,
        point=spec.point,
        quote_observed_at=float(observed_at if observed_at is not None else time.time()),
        quote_source="simulation_quote",
        max_quote_age_seconds=30.0,
        conversions=conversions,
        limits=RiskLimits(
            max_volume=HARD_MAX_VOLUME,
            max_instrument_volume=HARD_MAX_VOLUME,
            max_positions=body.max_positions,
            max_spread_points=body.max_spread_points,
            permit_ttl_seconds=PERMIT_TTL_SECONDS,
            require_complete_costs=(os.getenv(REQUIRE_COMPLETE_COSTS_ENV) or "").strip() == "1",
        ),
        costs=simulation_costs(),
        session_hour_utc=int((time.time() // 3600) % 24),
        trading_day_open=True,
    )


def _quote(symbol: str) -> SimQuote | None:
    for quote in get_local_simulator().snapshot()["quotes"]:
        if quote["symbol"] == symbol:
            return SimQuote(quote["symbol"], quote["bid"], quote["ask"], quote["at"], quote["source"])
    return None


@router.get("/status")
def sim_status() -> dict[str, Any]:
    sim = get_local_simulator()
    snapshot = sim.snapshot()
    return {
        **sim.identity(),
        "state": sim.state_health(),
        "account": snapshot["account"],
        "orders": len(snapshot["orders"]),
        "positions": snapshot["positions"],
        "quotes": snapshot["quotes"],
        "events": snapshot["events"],
        "symbols": list(known_symbols()),
        "execution_authorized": False,
    }


@router.get("/instruments")
def sim_instruments() -> dict[str, Any]:
    return {
        "environment": ENVIRONMENT,
        "source": "r16.1 metatrader5 demo capture (recorded facts)",
        "instruments": instrument_table(),
    }


@router.post("/quote")
def sim_quote(body: QuoteBody) -> dict[str, Any]:
    _spec(body.symbol)
    sim = get_local_simulator()
    closed = sim.on_quote(SimQuote(body.symbol, body.bid, body.ask, time.time(), body.source))
    return {
        "environment": ENVIRONMENT,
        "quote": {"symbol": body.symbol, "bid": body.bid, "ask": body.ask},
        "closed": [position.to_dict() for position in closed],
        "account": sim.account(),
    }


@router.post("/pretrade")
def sim_pretrade(body: PretradeBody) -> dict[str, Any]:
    quote = _quote(body.symbol)
    if quote is None:
        raise HTTPException(409, "no_simulation_quote_for_symbol")
    request = _pretrade_body(body, bid=quote.bid, ask=quote.ask, observed_at=quote.at)
    permit = get_pretrade_risk_engine().issue(request)
    return {
        "environment": ENVIRONMENT,
        "permit": permit.to_dict(),
        "execution_authorized": False,
        "note": "A permit authorises a simulated order only. It is not execution authority.",
    }


@router.post("/order")
def sim_order(body: OrderBody) -> dict[str, Any]:
    _spec(body.symbol)
    sim = get_local_simulator()
    try:
        order, duplicate = sim.submit(
            SimOrderRequest(
                symbol=body.symbol,
                side=body.side,
                volume=body.volume,
                stop_loss=body.stop_loss,
                take_profit=body.take_profit,
                idempotency_key=body.idempotency_key,
                permit_id=body.permit_id,
                submitted_by="operator",
                note=body.note,
            )
        )
    except PreTradeError as exc:
        raise HTTPException(409, f"permit_refused:{exc.code}") from None
    except SimulatorError as exc:
        raise HTTPException(409, f"{exc.code}:{exc.detail}") from None
    return {
        "environment": ENVIRONMENT,
        "duplicate": duplicate,
        "order": order.to_dict(),
        "account": sim.account(),
    }


@router.post("/close")
def sim_close(body: CloseBody) -> dict[str, Any]:
    sim = get_local_simulator()
    try:
        position = sim.close_position(body.position_id)
    except SimulatorError as exc:
        raise HTTPException(409, f"{exc.code}:{exc.detail}") from None
    return {"environment": ENVIRONMENT, "position": position.to_dict(), "account": sim.account()}


@router.get("/events")
def sim_events(limit: int = 100) -> dict[str, Any]:
    limit = max(1, min(500, limit))
    sim = get_local_simulator()
    return {"environment": ENVIRONMENT, "events": sim.events(limit)}


@router.post("/reconcile")
def sim_reconcile() -> dict[str, Any]:
    return get_local_simulator().reconcile()


@router.post("/cycle")
def sim_cycle(body: CycleBody) -> dict[str, Any]:
    """Run the documented acceptance sequence once and return every record."""
    _spec(body.symbol)
    sim = get_local_simulator()
    engine = get_pretrade_risk_engine()
    steps: list[str] = []

    sim.on_quote(SimQuote(body.symbol, body.entry_bid, body.entry_ask, time.time(), "cycle_entry"))
    steps.append("observation")

    request = _pretrade_body(
        PretradeBody(
            symbol=body.symbol, side=body.side, volume=body.volume,
            stop_loss=body.stop_loss, quote_to_account_rate=body.quote_to_account_rate,
            max_positions=HARD_MAX_POSITIONS,
        ),
        bid=body.entry_bid, ask=body.entry_ask,
    )
    permit = engine.issue(request)
    steps.append("risk_permitted" if permit.permitted else "risk_rejected")
    if not permit.permitted:
        return {
            "environment": ENVIRONMENT,
            "simulated": True,
            "steps": steps,
            "permit": permit.to_dict(),
            "order": None,
            "closed": None,
            "reconcile": sim.reconcile(),
            "account": sim.account(),
            "detail": "Pre-trade risk refused the scenario; no simulated order was created.",
        }

    steps.append("authorization_consumed_on_submission")
    try:
        order, duplicate = sim.submit(
            SimOrderRequest(
                symbol=body.symbol, side=body.side, volume=body.volume,
                stop_loss=body.stop_loss, take_profit=body.take_profit,
                idempotency_key=body.idempotency_key, permit_id=permit.permit_id,
                submitted_by="acceptance-cycle", note="documented local acceptance scenario",
            )
        )
    except (SimulatorError, PreTradeError) as exc:
        code = getattr(exc, "code", "simulation_error")
        raise HTTPException(409, f"{code}:{exc}") from None
    steps.append("simulated_acknowledgement")

    sim.on_quote(SimQuote(body.symbol, body.exit_bid, body.exit_ask, time.time(), "cycle_exit"))
    steps.append("market_update")
    closed = [p for p in sim.snapshot()["positions"]
              if p["order_id"] == order.order_id and p["status"] == "closed"]

    if body.outcome == "hold":
        steps.append("position_held_open")
    elif body.outcome == "manual" and not closed:
        position = sim.close_position(order.position_id or "")
        closed = [position.to_dict()]
        steps.append("closed_by_operator")
    elif closed:
        steps.append("closed_by_" + str(closed[0]["close_reason"]).replace("simulated_", ""))
    else:
        steps.append("position_still_open_levels_not_reached")

    reconcile = sim.reconcile()
    steps.append("reconciled" if reconcile["matched"] else "reconciliation_mismatch")
    # Re-read the order: a close mutates simulator state, and the submitted
    # record is a frozen snapshot from before the market update.
    current = next((item for item in sim.snapshot()["orders"]
                    if item["order_id"] == order.order_id), order.to_dict())
    return {
        "environment": ENVIRONMENT,
        "simulated": True,
        "steps": steps,
        "permit": permit.to_dict(),
        "duplicate": duplicate,
        "order": current,
        "closed": closed,
        "reconcile": reconcile,
        "account": sim.account(),
    }
