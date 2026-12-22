"""R16.2 — local execution simulator (never a broker).

What this is
------------
A *separate* implementation of downstream execution, used to prove that
observation -> proposal -> governance -> risk -> authorisation -> submission ->
acknowledgement -> position -> market updates -> exit -> reconciliation ->
audit works end to end on the desktop, without an Exness gateway and without
sending anything.

What this is not
----------------
It does not impersonate MT5 or Exness. It cannot reach the broker adapter:
this module imports nothing from :mod:`app.trading.market_adapter`,
:mod:`app.trading.freqtrade_adapter`, ``MetaTrader5`` or any transport that can
send an order. Every event, order, position and snapshot states
``environment = "niblit-local-simulation"`` and ``simulated = true``, so a
record from here can never be mistaken for broker evidence.

Authorisation
-------------
Submission requires a *server-issued* :class:`~app.trading.pretrade_risk.RiskPermit`
that the caller cannot construct: the simulator consumes the permit through the
risk engine's registry, which burns it. A browser or a model cannot forge one,
and a permit cannot be replayed.

Determinism
-----------
Identifiers derive from ``environment + idempotency_key`` (uuid5), timestamps
come from an injectable clock, and every monetary value is recomputed from
recorded inputs, so a run is reproducible from its audit journal.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..trading.instrument_spec import InstrumentSpec
from ..trading.pretrade_risk import (
    PreTradeError,
    PreTradeRiskEngine,
    RiskPermit,
    get_pretrade_risk_engine,
)

ENVIRONMENT = "niblit-local-simulation"
SIM_VERSION = "1.1.0"
SCHEMA = "niblit.local-simulation/1"
STATE_SCHEMA = "niblit.local-simulation-state/1"
STATE_VERSION = 1

STATUS_ACKNOWLEDGED = "acknowledged"
STATUS_PARTIALLY_FILLED = "partially_filled"
STATUS_FILLED = "filled"
STATUS_REJECTED = "rejected"
STATUS_CLOSED = "closed"

POSITION_OPEN = "open"
POSITION_CLOSED = "closed"

REASON_FILLED = "simulated_fill"
REASON_REJECTED_PERMIT = "permit_refused"
REASON_DUPLICATE = "duplicate_submission"
REASON_IDEMPOTENCY_CONFLICT = "idempotency_conflict"
REASON_INVALID_REQUEST = "invalid_request"
REASON_NO_QUOTE = "no_market_quote"
REASON_STALE_QUOTE = "stale_market_quote"
REASON_INVALID_PROTECTION = "invalid_protection_levels"
REASON_STOP_HIT = "simulated_stop_loss"
REASON_TARGET_HIT = "simulated_take_profit"
REASON_MANUAL_CLOSE = "operator_close"
REASON_PARTIAL_FILL = "simulated_partial_fill"
REASON_STATE_UNAVAILABLE = "simulation_state_unavailable"

MAX_QUOTE_AGE_SECONDS = 15.0
_EPS = 1e-9


class SimulatorError(ValueError):
    """A refusal with a stable reason code."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


# ── records ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SimQuote:
    symbol: str
    bid: float
    ask: float
    at: float
    source: str = "operator_supplied"

    def validate(self) -> None:
        if not (self.symbol and _finite(self.bid) and _finite(self.ask)):
            raise SimulatorError(REASON_INVALID_REQUEST, "quote fields")
        if self.bid <= 0 or self.ask <= 0 or self.ask < self.bid:
            raise SimulatorError("invalid_quote", f"bid={self.bid} ask={self.ask}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "bid": self.bid,
            "ask": self.ask,
            "mid": (self.bid + self.ask) / 2.0,
            "spread": self.ask - self.bid,
            "at": self.at,
            "source": self.source,
            "environment": ENVIRONMENT,
            "simulated": True,
        }


@dataclass(frozen=True)
class SimOrderRequest:
    symbol: str
    side: str
    volume: float
    stop_loss: float
    take_profit: float | None
    idempotency_key: str
    permit_id: str
    submitted_by: str = "operator"
    fill_ratio: float = 1.0
    note: str = ""


@dataclass(frozen=True)
class SimFill:
    fill_id: str
    price: float
    volume: float
    at: float
    slippage_points: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fill_id": self.fill_id,
            "price": self.price,
            "volume": self.volume,
            "at": self.at,
            "slippage_points": self.slippage_points,
            "environment": ENVIRONMENT,
            "simulated": True,
        }


@dataclass(frozen=True)
class SimOrder:
    order_id: str
    client_order_id: str
    idempotency_key: str
    symbol: str
    side: str
    volume: float
    filled_volume: float
    remaining_volume: float
    status: str
    limit_price: float | None
    stop_loss: float
    take_profit: float | None
    permit_id: str
    sizing_decision_id: str
    authority_record_id: str
    submitted_at: float
    updated_at: float
    fills: tuple[SimFill, ...] = ()
    rejections: tuple[str, ...] = ()
    position_id: str | None = None
    submitted_by: str = "operator"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "idempotency_key": self.idempotency_key,
            "symbol": self.symbol,
            "side": self.side,
            "volume": self.volume,
            "filled_volume": self.filled_volume,
            "remaining_volume": self.remaining_volume,
            "status": self.status,
            "limit_price": self.limit_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "permit_id": self.permit_id,
            "sizing_decision_id": self.sizing_decision_id,
            "authority_record_id": self.authority_record_id,
            "submitted_at": self.submitted_at,
            "updated_at": self.updated_at,
            "fills": [f.to_dict() for f in self.fills],
            "rejections": list(self.rejections),
            "position_id": self.position_id,
            "submitted_by": self.submitted_by,
            "note": self.note,
            "environment": ENVIRONMENT,
            "simulated": True,
            "broker_order_submitted": False,
        }


@dataclass(frozen=True)
class SimPosition:
    position_id: str
    order_id: str
    symbol: str
    side: str
    volume: float
    entry_price: float
    stop_loss: float
    take_profit: float | None
    contract_size: float
    quote_to_account_rate: float
    opened_at: float
    status: str = POSITION_OPEN
    exit_price: float | None = None
    closed_at: float | None = None
    close_reason: str = ""
    realized_pnl: float | None = None
    unrealized_pnl: float = 0.0
    last_mark: float | None = None
    marks: int = 0
    commission_cost: float = 0.0
    financing_per_day: float = 0.0
    financing_cost: float = 0.0
    gross_pnl: float | None = None
    costs_status: str = "unknown"
    costs_missing: tuple[str, ...] = ()

    def unrealized_at(self, price: float) -> float:
        direction = 1.0 if self.side == "long" else -1.0
        return (price - self.entry_price) * direction * self.volume * self.contract_size * self.quote_to_account_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "volume": self.volume,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "contract_size": self.contract_size,
            "quote_to_account_rate": self.quote_to_account_rate,
            "opened_at": self.opened_at,
            "status": self.status,
            "exit_price": self.exit_price,
            "closed_at": self.closed_at,
            "close_reason": self.close_reason,
            "realized_pnl": self.realized_pnl,
            "gross_pnl": self.gross_pnl,
            "commission_cost": self.commission_cost,
            "financing_per_day": self.financing_per_day,
            "financing_cost": self.financing_cost,
            "costs_status": self.costs_status,
            "costs_missing": list(self.costs_missing),
            "unrealized_pnl": self.unrealized_pnl,
            "last_mark": self.last_mark,
            "marks": self.marks,
            "environment": ENVIRONMENT,
            "simulated": True,
        }


@dataclass(frozen=True)
class SimEvent:
    seq: int
    at: float
    kind: str
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
            "environment": ENVIRONMENT,
            "simulated": True,
        }


# ── simulator ───────────────────────────────────────────────────────────────


class LocalExecutionSimulator:
    """Deterministic paper execution isolated from every broker transport."""

    def __init__(
        self,
        *,
        starting_balance: float = 10_000.0,
        account_currency: str = "USD",
        journal_path: str | os.PathLike[str] | None = None,
        state_path: str | os.PathLike[str] | None = None,
        risk_engine: PreTradeRiskEngine | None = None,
        clock: Any = None,
    ) -> None:
        if not _finite(starting_balance) or starting_balance <= 0:
            raise SimulatorError(REASON_INVALID_REQUEST, f"starting_balance={starting_balance!r}")
        self.environment = ENVIRONMENT
        self.account_currency = account_currency.upper()
        self._starting_balance = float(starting_balance)
        self._balance = float(starting_balance)
        self._risk = risk_engine or get_pretrade_risk_engine()
        self._clock = clock or time.time
        self._risk_day = time.strftime("%Y-%m-%d", time.gmtime(float(self._clock())))
        self._day_start_equity = float(starting_balance)
        self._peak_equity = float(starting_balance)
        self._lock = threading.RLock()
        self._quotes: dict[str, SimQuote] = {}
        self._orders: dict[str, SimOrder] = {}
        self._positions: dict[str, SimPosition] = {}
        self._idempotency: dict[str, str] = {}
        self._events: list[SimEvent] = []
        self._revision = 0
        self._state_path = Path(state_path) if state_path else None
        self._state_health: dict[str, Any] = {
            "status": "memory_only" if self._state_path is None else "missing",
            "path": str(self._state_path) if self._state_path else None,
            "detail": "no durable state configured" if self._state_path is None else "",
            "loaded_events": 0,
            "deduplicated_events": 0,
            "revision": 0,
        }
        self._journal = Path(journal_path) if journal_path else None
        if self._journal is not None:
            self._journal.parent.mkdir(parents=True, exist_ok=True)
            if not self._journal.exists():
                self._journal.write_text("", encoding="utf-8")
        if self._state_path is not None:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            if self._state_path.exists():
                self._load_state_locked()
        if self._state_health["status"] != "corrupt" and not self._events:
            self._record("simulator.initialised", {
                "starting_balance": self._starting_balance,
                "account_currency": self.account_currency,
                "schema": SCHEMA,
                "sim_version": SIM_VERSION,
            })
            self._persist_locked()
        elif self._events and self._state_health["status"] == "recovered":
            # An audit mark, not a state change: the recovered facts are the ones
            # read from disk, and the mark says how they were recovered.
            self._record("simulator.recovered", {
                "revision": self._revision,
                "loaded_events": self._state_health["loaded_events"],
                "deduplicated_events": self._state_health["deduplicated_events"],
                "hash_chain": self._state_health["detail"],
            })
            self._persist_locked()

    # ── identity ────────────────────────────────────────────────────────

    def identity(self) -> dict[str, Any]:
        return {
            "environment": ENVIRONMENT,
            "schema": SCHEMA,
            "sim_version": SIM_VERSION,
            "simulated": True,
            "broker_connected": False,
            "broker_order_submitted": False,
            "live_trading": False,
            "durable_state": self._state_path is not None,
            "statement": "Local simulation. No broker, no Exness/MT5 connection, no real money.",
        }

    def state_health(self) -> dict[str, Any]:
        """Report how the durable state was opened; never repairs silently."""
        with self._lock:
            return dict(self._state_health)

    def _require_writable_state(self) -> None:
        if self._state_health["status"] == "corrupt":
            raise SimulatorError(REASON_STATE_UNAVAILABLE, str(self._state_health["detail"]))

    # ── orders ──────────────────────────────────────────────────────────

    def submit(self, request: SimOrderRequest, *, now: float | None = None) -> tuple[SimOrder, bool]:
        """Submit a simulated order. Returns ``(order, duplicate)``."""
        stamp = float(now if now is not None else self._clock())
        with self._lock:
            self._require_writable_state()
            self._validate_request(request)
            existing = self._idempotency.get(request.idempotency_key)
            if existing is not None:
                order = self._orders[existing]
                if (order.symbol, order.side) != (request.symbol, request.side) or \
                        abs(order.volume - float(request.volume)) > _EPS:
                    raise SimulatorError(REASON_IDEMPOTENCY_CONFLICT, request.idempotency_key)
                self._record("order.duplicate_suppressed", {
                    "order_id": order.order_id, "idempotency_key": request.idempotency_key,
                })
                return order, True

            # Check the permit without burning it: a submission that fails its
            # own validation (quote, protection, stop mismatch) must not destroy
            # an otherwise valid permit. The burn happens once, atomically, just
            # before the order is committed to state.
            try:
                permit = self._risk.validate_redemption(
                    request.permit_id,
                    symbol=request.symbol,
                    side=request.side,
                    volume=float(request.volume),
                    now=stamp,
                )
            except PreTradeError as exc:
                raise SimulatorError(REASON_REJECTED_PERMIT, f"{exc.code}: {exc.detail}") from exc

            # The permit authorises a specific stop; a different stop is a
            # different risk and must be re-evaluated, never accepted silently.
            if abs(float(permit.stop_loss) - float(request.stop_loss)) > _EPS:
                raise SimulatorError(REASON_REJECTED_PERMIT,
                                     f"permit stop={permit.stop_loss} request stop={request.stop_loss}")

            instrument = self._instrument_from_permit(permit)
            quote = self._quotes.get(request.symbol)
            if quote is None:
                raise SimulatorError(REASON_NO_QUOTE, request.symbol)
            if stamp - quote.at > MAX_QUOTE_AGE_SECONDS:
                raise SimulatorError(REASON_STALE_QUOTE, f"age={stamp - quote.at:.1f}s")

            point = instrument.point
            slip_points = float(permit.costs.slippage_points or 0.0)
            entry = quote.ask if request.side == "long" else quote.bid
            if request.side == "long":
                entry = quote.ask + slip_points * point
            else:
                entry = quote.bid - slip_points * point
            if not _finite(entry) or entry <= 0:
                raise SimulatorError(REASON_INVALID_REQUEST, "entry price")

            if request.side == "long":
                if request.stop_loss >= entry:
                    raise SimulatorError(REASON_INVALID_PROTECTION, "long stop must be below entry")
                if request.take_profit is not None and request.take_profit <= entry:
                    raise SimulatorError(REASON_INVALID_PROTECTION, "long target must be above entry")
            else:
                if request.stop_loss <= entry:
                    raise SimulatorError(REASON_INVALID_PROTECTION, "short stop must be above entry")
                if request.take_profit is not None and request.take_profit >= entry:
                    raise SimulatorError(REASON_INVALID_PROTECTION, "short target must be below entry")

            ratio = float(request.fill_ratio)
            if not 0 < ratio <= 1:
                raise SimulatorError(REASON_INVALID_REQUEST, f"fill_ratio={ratio!r}")
            filled = float(request.volume) * ratio
            step = instrument.volume_step
            filled = math.floor(filled / step + 1e-9) * step
            if filled <= 0:
                raise SimulatorError(REASON_INVALID_REQUEST, "filled volume below step")

            order_id = self._order_id(request)
            fill = SimFill(
                fill_id=f"fill-{order_id[-12:]}-1",
                price=entry,
                volume=round(filled, 10),
                at=stamp,
                slippage_points=slip_points,
            )
            status = STATUS_FILLED if abs(filled - float(request.volume)) <= _EPS else STATUS_PARTIALLY_FILLED
            position = SimPosition(
                position_id=f"pos-{order_id[-12:]}",
                order_id=order_id,
                symbol=request.symbol,
                side=request.side,
                volume=fill.volume,
                entry_price=fill.price,
                stop_loss=float(request.stop_loss),
                take_profit=None if request.take_profit is None else float(request.take_profit),
                contract_size=instrument.contract_size,
                quote_to_account_rate=permit.quote_to_account_rate,
                opened_at=stamp,
                last_mark=fill.price,
                commission_cost=float(permit.costs.commission_cost or 0.0),
                financing_per_day=float(permit.costs.financing_cost or 0.0),
                costs_status=str(permit.costs.status),
                costs_missing=tuple(permit.costs.missing),
            )
            # Atomic redemption: this is the only place a permit is consumed, and
            # nothing after it can refuse, so a burned permit always has an order.
            try:
                permit = self._risk.consume(
                    request.permit_id,
                    symbol=request.symbol,
                    side=request.side,
                    volume=float(request.volume),
                    now=stamp,
                )
            except PreTradeError as exc:
                raise SimulatorError(REASON_REJECTED_PERMIT, f"{exc.code}: {exc.detail}") from exc

            order = SimOrder(
                order_id=order_id,
                client_order_id=request.idempotency_key,
                idempotency_key=request.idempotency_key,
                symbol=request.symbol,
                side=request.side,
                volume=round(float(request.volume), 10),
                filled_volume=fill.volume,
                remaining_volume=round(float(request.volume) - fill.volume, 10),
                status=status,
                limit_price=None,
                stop_loss=float(request.stop_loss),
                take_profit=None if request.take_profit is None else float(request.take_profit),
                permit_id=permit.permit_id,
                sizing_decision_id=str(permit.inputs_digest),
                authority_record_id=str(permit.permit_id),
                submitted_at=stamp,
                updated_at=stamp,
                fills=(fill,),
                position_id=position.position_id,
                submitted_by=request.submitted_by,
                note=request.note,
            )
            self._orders[order_id] = order
            self._positions[position.position_id] = position
            self._idempotency[request.idempotency_key] = order_id
            self._record("order.acknowledged", order.to_dict())
            self._record("fill.received", {
                "order_id": order_id, "fill": fill.to_dict(), "status": status,
            })
            if status == STATUS_PARTIALLY_FILLED:
                self._record("order.partially_filled", {
                    "order_id": order_id, "filled": fill.volume, "remaining": order.remaining_volume,
                    "reason": REASON_PARTIAL_FILL,
                })
            self._record("position.opened", position.to_dict())
            self._persist_locked()
            return order, False

    def on_quote(self, quote: SimQuote, *, now: float | None = None) -> list[SimPosition]:
        """Apply a simulated market update; close positions whose levels hit."""
        stamp = float(now if now is not None else self._clock())
        quote.validate()
        closed: list[SimPosition] = []
        with self._lock:
            self._require_writable_state()
            self._quotes[quote.symbol] = replace(quote, at=stamp if now is not None else quote.at)
            self._record("market.quote", quote.to_dict())
            for position in list(self._positions.values()):
                if position.status != POSITION_OPEN or position.symbol != quote.symbol:
                    continue
                exit_price = quote.bid if position.side == "long" else quote.ask
                marked = replace(
                    position,
                    last_mark=exit_price,
                    unrealized_pnl=position.unrealized_at(exit_price),
                    marks=position.marks + 1,
                )
                self._positions[position.position_id] = marked
                if position.side == "long":
                    hit_stop = exit_price <= position.stop_loss
                    hit_target = position.take_profit is not None and exit_price >= position.take_profit
                else:
                    hit_stop = exit_price >= position.stop_loss
                    hit_target = position.take_profit is not None and exit_price <= position.take_profit
                if hit_stop:
                    closed.append(self._close_locked(marked, position.stop_loss, REASON_STOP_HIT, stamp))
                elif hit_target:
                    closed.append(self._close_locked(marked, float(position.take_profit), REASON_TARGET_HIT, stamp))
            self._record("account.marked", self._account_locked())
            self._persist_locked()
        return closed

    def close_position(self, position_id: str, *, reason: str = REASON_MANUAL_CLOSE,
                       now: float | None = None) -> SimPosition:
        stamp = float(now if now is not None else self._clock())
        with self._lock:
            self._require_writable_state()
            position = self._positions.get(position_id)
            if position is None:
                raise SimulatorError("unknown_position", position_id)
            if position.status != POSITION_OPEN:
                raise SimulatorError("position_not_open", position_id)
            quote = self._quotes.get(position.symbol)
            if quote is None:
                raise SimulatorError(REASON_NO_QUOTE, position.symbol)
            price = quote.bid if position.side == "long" else quote.ask
            closed = self._close_locked(position, price, reason, stamp)
            self._persist_locked()
            return closed

    def _close_locked(self, position: SimPosition, price: float, reason: str, stamp: float) -> SimPosition:
        direction = 1.0 if position.side == "long" else -1.0
        gross_pnl = (price - position.entry_price) * direction * position.volume * position.contract_size * position.quote_to_account_rate
        held_seconds = max(0.0, stamp - position.opened_at)
        financing = position.financing_per_day * held_seconds / 86400.0
        commission = position.commission_cost
        pnl = gross_pnl - commission - financing
        closed = replace(
            position,
            status=POSITION_CLOSED,
            exit_price=price,
            closed_at=stamp,
            close_reason=reason,
            realized_pnl=pnl,
            gross_pnl=gross_pnl,
            financing_cost=financing,
            unrealized_pnl=0.0,
            last_mark=price,
        )
        self._positions[position.position_id] = closed
        self._balance += pnl
        order = self._orders.get(position.order_id)
        if order is not None:
            self._orders[order.order_id] = replace(order, status=STATUS_CLOSED, updated_at=stamp)
        self._record("position.closed", {
            **closed.to_dict(), "realized_pnl": pnl, "cost_total": commission + financing,
            "account_balance": self._balance,
        })
        self._record("order.closed", {
            "order_id": position.order_id, "position_id": position.position_id,
            "reason": reason, "closed_at": stamp,
        })
        return closed

    # ── reporting ───────────────────────────────────────────────────────

    def _account_locked(self) -> dict[str, Any]:
        unrealized = sum(p.unrealized_pnl for p in self._positions.values() if p.status == POSITION_OPEN)
        realized = sum(p.realized_pnl or 0.0 for p in self._positions.values() if p.status == POSITION_CLOSED)
        costs_paid = sum(p.commission_cost + p.financing_cost for p in self._positions.values() if p.status == POSITION_CLOSED)
        equity = self._balance + unrealized
        day = time.strftime("%Y-%m-%d", time.gmtime(float(self._clock())))
        if day != self._risk_day:
            self._risk_day = day
            self._day_start_equity = equity
            self._peak_equity = equity
        if equity > self._peak_equity:
            self._peak_equity = equity
        return {
            "currency": self.account_currency,
            "starting_balance": round(self._starting_balance, 6),
            "balance": round(self._balance, 6),
            "equity": round(equity, 6),
            "realized_pnl": round(realized, 6),
            "unrealized_pnl": round(unrealized, 6),
            "costs_paid": round(costs_paid, 6),
            "risk_day": self._risk_day,
            "day_start_equity": round(self._day_start_equity, 6),
            "peak_equity": round(self._peak_equity, 6),
            "open_positions": sum(1 for p in self._positions.values() if p.status == POSITION_OPEN),
            "environment": ENVIRONMENT,
            "simulated": True,
        }

    def account(self) -> dict[str, Any]:
        with self._lock:
            return self._account_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.identity(),
                "account": self._account_locked(),
                "quotes": [q.to_dict() for q in self._quotes.values()],
                "orders": [o.to_dict() for o in self._orders.values()],
                "positions": [p.to_dict() for p in self._positions.values()],
                "events": len(self._events),
                "last_event_hash": self._events[-1].event_hash if self._events else "",
                "journal": str(self._journal) if self._journal else None,
                "state": dict(self._state_health),
            }

    def events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self._events[-max(1, limit):]]

    def reconcile(self) -> dict[str, Any]:
        """Rebuild balances from events and verify the audit hash chain."""
        with self._lock:
            balances = self._starting_balance
            for event in self._events:
                if event.kind == "position.closed":
                    balances += float(event.payload.get("realized_pnl", 0.0))
            account = self._account_locked()
            discrepancies: list[str] = []
            if abs(balances - account["balance"]) > 1e-6:
                discrepancies.append(f"balance: events={balances:.6f} state={account['balance']:.6f}")
            for order in self._orders.values():
                if order.status in (STATUS_FILLED, STATUS_PARTIALLY_FILLED, STATUS_CLOSED):
                    if abs(order.filled_volume - sum(f.volume for f in order.fills)) > 1e-9:
                        discrepancies.append(f"fill_sum:{order.order_id}")
                    if order.status == STATUS_CLOSED:
                        position = self._positions.get(order.position_id or "")
                        if position is None or position.status != POSITION_CLOSED:
                            discrepancies.append(f"closed_without_position:{order.order_id}")
                if order.status == STATUS_REJECTED and order.fills:
                    discrepancies.append(f"rejected_with_fills:{order.order_id}")
            chain_ok, chain_detail = self._verify_chain()
            return {
                "matched": not discrepancies and chain_ok,
                "discrepancies": discrepancies,
                "hash_chain_valid": chain_ok,
                "hash_chain_detail": chain_detail,
                "account": account,
                "environment": ENVIRONMENT,
                "simulated": True,
                "events": len(self._events),
            }

    # ── durable state ───────────────────────────────────────────────────

    def _state_payload_locked(self) -> dict[str, Any]:
        return {
            "schema": STATE_SCHEMA,
            "state_version": STATE_VERSION,
            "sim_version": SIM_VERSION,
            "environment": ENVIRONMENT,
            "account_currency": self.account_currency,
            "starting_balance": self._starting_balance,
            "balance": self._balance,
            "risk_day": self._risk_day,
            "day_start_equity": self._day_start_equity,
            "peak_equity": self._peak_equity,
            "revision": self._revision,
            "events": [e.to_dict() for e in self._events],
            "quotes": [q.to_dict() for q in self._quotes.values()],
            "orders": [o.to_dict() for o in self._orders.values()],
            "positions": [p.to_dict() for p in self._positions.values()],
            "idempotency": dict(self._idempotency),
        }

    def _persist_locked(self) -> None:
        """Atomically replace the state file. Never leaves a partial document."""
        if self._state_path is None or self._state_health["status"] == "corrupt":
            return
        self._revision += 1
        payload = self._state_payload_locked()
        temporary = self._state_path.with_name(self._state_path.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._state_path)
        except OSError as exc:
            # The mutation is in memory and reported as durable-state failure; it
            # is never silently presented as a successful durable write.
            self._state_health["status"] = "write_failed"
            self._state_health["detail"] = f"state_write_failed:{type(exc).__name__}"
            return
        if self._state_health["status"] == "missing":
            self._state_health["status"] = "ok"
        self._state_health["revision"] = self._revision
        self._state_health["loaded_events"] = len(self._events)

    def _mark_corrupt_locked(self, code: str, detail: str = "") -> None:
        """Quarantine the document and refuse mutations; never reset silently."""
        self._state_health = {
            "status": "corrupt",
            "path": str(self._state_path) if self._state_path else None,
            "detail": (code + (":" + detail if detail else ""))[:200],
            "loaded_events": 0,
            "deduplicated_events": 0,
            "revision": 0,
        }
        if self._state_path is not None and self._state_path.exists():
            quarantine = self._state_path.with_name(
                self._state_path.name + f".corrupt-{int(time.time())}"
            )
            try:
                os.replace(self._state_path, quarantine)
                self._state_health["quarantined"] = str(quarantine)
            except OSError:
                pass

    def _load_state_locked(self) -> None:
        try:
            raw = self._state_path.read_text(encoding="utf-8")
        except OSError as exc:
            self._mark_corrupt_locked("state_unreadable", type(exc).__name__)
            return
        try:
            data = json.loads(raw)
        except ValueError:
            self._mark_corrupt_locked("state_incomplete", "invalid_json")
            return
        if not isinstance(data, dict):
            self._mark_corrupt_locked("state_incomplete", "not_an_object")
            return
        if data.get("schema") != STATE_SCHEMA or data.get("state_version") != STATE_VERSION:
            self._mark_corrupt_locked("unsupported_state_schema", str(data.get("schema")))
            return
        if data.get("environment") != ENVIRONMENT:
            self._mark_corrupt_locked("environment_mismatch", str(data.get("environment")))
            return
        if str(data.get("account_currency")) != self.account_currency:
            self._mark_corrupt_locked("account_currency_mismatch", str(data.get("account_currency")))
            return
        if not self._same_float(data.get("starting_balance"), self._starting_balance):
            self._mark_corrupt_locked("starting_balance_mismatch", str(data.get("starting_balance")))
            return
        try:
            duplicates = self._restore_locked(data)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            self._mark_corrupt_locked("state_invalid", type(exc).__name__)
            return

        chain_ok, chain_detail = self._verify_chain()
        if not chain_ok:
            self._clear_locked()
            self._mark_corrupt_locked("state_hash_chain_invalid", chain_detail)
            return
        expected = self._starting_balance + sum(
            p.realized_pnl or 0.0 for p in self._positions.values() if p.status == POSITION_CLOSED
        )
        if not self._same_float(expected, self._balance):
            self._clear_locked()
            self._mark_corrupt_locked(
                "state_balance_discrepancy", f"derived={expected:.6f} stored={self._balance:.6f}"
            )
            return
        self._state_health = {
            "status": "recovered" if duplicates else "ok",
            "path": str(self._state_path),
            "detail": "hash_chain_valid",
            "loaded_events": len(self._events),
            "deduplicated_events": duplicates,
            "revision": self._revision,
        }

    def _restore_locked(self, data: dict[str, Any]) -> int:
        self._revision = int(data.get("revision") or 0)
        self._balance = float(data["balance"])
        if not _finite(self._balance):
            raise ValueError("balance")
        self._risk_day = str(data.get("risk_day") or self._risk_day)
        self._day_start_equity = float(data.get("day_start_equity", self._starting_balance))
        self._peak_equity = float(data.get("peak_equity", max(self._starting_balance, self._balance)))
        if not _finite(self._day_start_equity) or self._day_start_equity <= 0:
            raise ValueError("day_start_equity")
        if not _finite(self._peak_equity) or self._peak_equity <= 0:
            raise ValueError("peak_equity")

        # Duplicate-event protection: a repeated sequence number with an identical
        # hash is a duplicate write and is dropped; a conflicting one is damage.
        events: list[SimEvent] = []
        duplicates = 0
        seen: dict[int, str] = {}
        for raw in data["events"]:
            event = SimEvent(
                seq=int(raw["seq"]),
                at=float(raw["at"]),
                kind=str(raw["kind"]),
                payload=dict(raw["payload"]),
                prev_hash=str(raw["prev_hash"]),
                event_hash=str(raw["event_hash"]),
            )
            if event.seq in seen:
                # A duplicate must be byte-identical, including its own digest:
                # a repeated sequence number with changed content is damage.
                recomputed = self._event_digest(
                    event.seq, event.at, event.kind, event.payload, event.prev_hash
                )
                if seen[event.seq] != event.event_hash or recomputed != event.event_hash:
                    raise ValueError("conflicting_duplicate_event")
                duplicates += 1
                continue
            seen[event.seq] = event.event_hash
            events.append(event)
        if not events:
            raise ValueError("no_events")
        self._events = events

        self._quotes = {
            raw["symbol"]: SimQuote(
                symbol=str(raw["symbol"]), bid=float(raw["bid"]), ask=float(raw["ask"]),
                at=float(raw["at"]), source=str(raw.get("source") or "operator_supplied"),
            )
            for raw in data["quotes"]
        }
        self._positions = {}
        for raw in data["positions"]:
            position = SimPosition(
                position_id=str(raw["position_id"]), order_id=str(raw["order_id"]),
                symbol=str(raw["symbol"]), side=str(raw["side"]), volume=float(raw["volume"]),
                entry_price=float(raw["entry_price"]), stop_loss=float(raw["stop_loss"]),
                take_profit=None if raw.get("take_profit") is None else float(raw["take_profit"]),
                contract_size=float(raw["contract_size"]),
                quote_to_account_rate=float(raw["quote_to_account_rate"]),
                opened_at=float(raw["opened_at"]), status=str(raw["status"]),
                exit_price=None if raw.get("exit_price") is None else float(raw["exit_price"]),
                closed_at=None if raw.get("closed_at") is None else float(raw["closed_at"]),
                close_reason=str(raw.get("close_reason") or ""),
                realized_pnl=None if raw.get("realized_pnl") is None else float(raw["realized_pnl"]),
                unrealized_pnl=float(raw.get("unrealized_pnl") or 0.0),
                last_mark=None if raw.get("last_mark") is None else float(raw["last_mark"]),
                marks=int(raw.get("marks") or 0),
                commission_cost=float(raw.get("commission_cost") or 0.0),
                financing_per_day=float(raw.get("financing_per_day") or 0.0),
                financing_cost=float(raw.get("financing_cost") or 0.0),
                gross_pnl=None if raw.get("gross_pnl") is None else float(raw["gross_pnl"]),
                costs_status=str(raw.get("costs_status") or "unknown"),
                costs_missing=tuple(str(item) for item in raw.get("costs_missing") or ()),
            )
            self._positions[position.position_id] = position

        self._orders = {}
        for raw in data["orders"]:
            fills = tuple(
                SimFill(
                    fill_id=str(f["fill_id"]), price=float(f["price"]), volume=float(f["volume"]),
                    at=float(f["at"]), slippage_points=float(f.get("slippage_points") or 0.0),
                )
                for f in raw["fills"]
            )
            order = SimOrder(
                order_id=str(raw["order_id"]), client_order_id=str(raw["client_order_id"]),
                idempotency_key=str(raw["idempotency_key"]), symbol=str(raw["symbol"]),
                side=str(raw["side"]), volume=float(raw["volume"]),
                filled_volume=float(raw["filled_volume"]),
                remaining_volume=float(raw["remaining_volume"]), status=str(raw["status"]),
                limit_price=None if raw.get("limit_price") is None else float(raw["limit_price"]),
                stop_loss=float(raw["stop_loss"]),
                take_profit=None if raw.get("take_profit") is None else float(raw["take_profit"]),
                permit_id=str(raw["permit_id"]),
                sizing_decision_id=str(raw["sizing_decision_id"]),
                authority_record_id=str(raw["authority_record_id"]),
                submitted_at=float(raw["submitted_at"]), updated_at=float(raw["updated_at"]),
                fills=fills, rejections=tuple(str(r) for r in raw.get("rejections") or ()),
                position_id=None if raw.get("position_id") is None else str(raw["position_id"]),
                submitted_by=str(raw.get("submitted_by") or "operator"),
                note=str(raw.get("note") or ""),
            )
            # Deterministic identity: the id must be the uuid5 of its own key, and
            # the fill sum must equal the recorded filled volume.
            if order.order_id != self._order_id_from_key(order.idempotency_key):
                raise ValueError("order_identity_mismatch")
            if abs(order.filled_volume - sum(f.volume for f in order.fills)) > 1e-9:
                raise ValueError("order_fill_sum_mismatch")
            if order.position_id is not None and order.position_id not in self._positions:
                raise ValueError("order_position_missing")
            self._orders[order.order_id] = order

        self._idempotency = {str(k): str(v) for k, v in data["idempotency"].items()}
        for key, order_id in self._idempotency.items():
            if order_id not in self._orders or self._orders[order_id].idempotency_key != key:
                raise ValueError("idempotency_index_mismatch")
        for order in self._orders.values():
            if self._idempotency.get(order.idempotency_key) != order.order_id:
                raise ValueError("idempotency_index_missing")
        return duplicates

    def _clear_locked(self) -> None:
        self._quotes.clear()
        self._orders.clear()
        self._positions.clear()
        self._idempotency.clear()
        self._events.clear()

    @staticmethod
    def _same_float(left: Any, right: Any) -> bool:
        if not _finite(left) or not _finite(right):
            return False
        return abs(float(left) - float(right)) <= 1e-6

    # ── internals ───────────────────────────────────────────────────────

    def _validate_request(self, request: SimOrderRequest) -> None:
        if not request.idempotency_key or len(request.idempotency_key) < 8:
            raise SimulatorError(REASON_INVALID_REQUEST, "idempotency_key must be >= 8 characters")
        if not request.symbol:
            raise SimulatorError(REASON_INVALID_REQUEST, "symbol")
        if request.side not in ("long", "short"):
            raise SimulatorError(REASON_INVALID_REQUEST, f"side={request.side!r}")
        if not _finite(request.volume) or request.volume <= 0:
            raise SimulatorError(REASON_INVALID_REQUEST, f"volume={request.volume!r}")
        if not _finite(request.stop_loss) or request.stop_loss <= 0:
            raise SimulatorError(REASON_INVALID_REQUEST, f"stop_loss={request.stop_loss!r}")
        if not request.permit_id or not request.permit_id.startswith("permit-"):
            raise SimulatorError(REASON_REJECTED_PERMIT, "server-issued permit required")

    def _order_id(self, request: SimOrderRequest) -> str:
        return self._order_id_from_key(request.idempotency_key)

    @staticmethod
    def _order_id_from_key(idempotency_key: str) -> str:
        key = f"{ENVIRONMENT}|{idempotency_key}"
        return "sim-" + uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:20]

    def _instrument_from_permit(self, permit: RiskPermit) -> InstrumentSpec:
        """Rebuild the minimal spec needed for fills from the permit record."""
        if permit.contract_size <= 0:
            raise SimulatorError(REASON_REJECTED_PERMIT, "permit has no contract size")
        return InstrumentSpec(
            symbol=permit.symbol,
            base_currency=permit.symbol[:3].upper(),
            quote_currency=permit.quote_currency or permit.account_currency,
            margin_currency=permit.account_currency,
            contract_size=permit.contract_size,
            volume_min=0.01,
            volume_max=max(permit.permitted_volume, 0.01),
            volume_step=0.01,
            tick_size=0.00001,
            tick_value=1.0,
            digits=5,
            point=0.00001,
            trade_mode=0,
            trade_calc_mode=0,
            stops_level_points=0,
            observed_at=permit.issued_at,
            source="permit",
            account_identity="simulation",
            broker="",
            server="",
        )

    @staticmethod
    def _event_digest(seq: int, at: float, kind: str, payload: dict[str, Any],
                      prev_hash: str) -> str:
        body = {"seq": seq, "at": float(at), "kind": kind, "payload": payload,
                "environment": ENVIRONMENT, "prev_hash": prev_hash}
        return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()

    def _record(self, kind: str, payload: dict[str, Any]) -> SimEvent:
        previous = self._events[-1].event_hash if self._events else "genesis"
        seq = len(self._events) + 1
        at = float(self._clock())
        digest = self._event_digest(seq, at, kind, payload, previous)
        event = SimEvent(seq=seq, at=at, kind=kind, payload=payload,
                         prev_hash=previous, event_hash=digest)
        self._events.append(event)
        if self._journal is not None:
            with self._journal.open("a", encoding="utf-8") as handle:
                handle.write(_canonical(event.to_dict()) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return event

    def _verify_chain(self) -> tuple[bool, str]:
        previous = "genesis"
        for index, event in enumerate(self._events, start=1):
            if event.seq != index:
                return False, f"sequence gap at {index}"
            if event.prev_hash != previous:
                return False, f"broken link at {index}"
            body = {"seq": event.seq, "at": event.at, "kind": event.kind,
                    "payload": event.payload, "environment": ENVIRONMENT, "prev_hash": event.prev_hash}
            expected = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
            if event.event_hash != expected:
                return False, f"tampered event at {index}"
            previous = event.event_hash
        return True, "ok"


_SIMULATOR: LocalExecutionSimulator | None = None
_SIM_LOCK = threading.Lock()


def get_local_simulator() -> LocalExecutionSimulator:
    global _SIMULATOR
    with _SIM_LOCK:
        if _SIMULATOR is None:
            journal = os.getenv("NIBLIT_SIM_JOURNAL", "").strip()
            # Durability is explicit: NIBLIT_SIM_STATE names the transactional
            # state document. Without it the simulator reports memory_only.
            state = os.getenv("NIBLIT_SIM_STATE", "").strip()
            _SIMULATOR = LocalExecutionSimulator(
                journal_path=journal or None,
                state_path=state or None,
                starting_balance=float(os.getenv("NIBLIT_SIM_BALANCE", "10000")),
            )
    return _SIMULATOR


def reset_local_simulator() -> None:
    """Test helper: the singleton is disposable simulation state, never evidence."""
    global _SIMULATOR
    with _SIM_LOCK:
        _SIMULATOR = None
