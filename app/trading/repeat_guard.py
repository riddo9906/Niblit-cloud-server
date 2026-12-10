"""Repeat-order guard for the Cloud demo executor.

One operator click can become many orders. This module counts the orders this
executor itself already had accepted for the same broker symbol inside a short
window and refuses a repeat before the terminal is touched.

Counting source: the durable governed audit ledger. A dispatch row is written
only after the broker accepts the order, it carries the result ``dispatched``
and the scope ``demo:<order symbol>``, and the ledger is reloaded when Cloud
starts. So the count survives a Cloud restart and never counts requests,
refusals or the close leg (which is a different action).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

MAX_ORDERS_ENV = "NIBLIT_MAX_ORDERS_PER_SYMBOL"
REPEAT_WINDOW_ENV = "NIBLIT_REPEAT_WINDOW_SECONDS"
DEFAULT_MAX_ORDERS = 1
DEFAULT_WINDOW_SECONDS = 900.0
#: The tightest window and limit a setting may use. A setting can only make
#: the guard tighter, never looser, so a value below these is refused.
MIN_WINDOW_SECONDS = 900.0
MIN_MAX_ORDERS = 1

DISPATCH_ACTION = "trading.demo.dispatch"
DISPATCH_RESULT = "dispatched"


class RepeatGuardConfigError(RuntimeError):
    """A setting that would loosen the guard is an invalid configuration.

    The dispatch path refuses with this code before the terminal is touched, so
    a bad setting can never turn into an order.
    """

    code = "executor_repeat_guard_misconfigured"

    def __init__(self, variable: str, value: str, reason: str) -> None:
        super().__init__(f"{self.code}: {variable}={value!r} {reason}")
        self.variable = variable
        self.value = value
        self.reason = reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "variable": self.variable,
            "value": self.value,
            "reason": self.reason,
            "detail": f"{self.variable}={self.value!r} {self.reason}",
        }


class RepeatGuardRefused(RuntimeError):
    """A stable refusal code with the evidence behind the count."""

    code = "executor_repeat_refused"

    def __init__(
        self,
        *,
        symbol: str,
        window_seconds: float,
        count: int,
        max_orders: int,
        earliest_order_ticket: Any,
    ) -> None:
        super().__init__(self.code)
        self.symbol = symbol
        self.window_seconds = window_seconds
        self.count = count
        self.max_orders = max_orders
        self.earliest_order_ticket = earliest_order_ticket

    @property
    def detail(self) -> str:
        return (
            f"{self.count} accepted order(s) for {self.symbol} inside "
            f"{self.window_seconds:.0f}s; maximum is {self.max_orders}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "detail": self.detail,
            "symbol": self.symbol,
            "window_seconds": self.window_seconds,
            "count": self.count,
            "max_orders": self.max_orders,
            "earliest_order_ticket": self.earliest_order_ticket,
        }


def max_orders_per_symbol() -> int:
    """The limit for one symbol. A setting may only make it tighter."""
    raw = (os.getenv(MAX_ORDERS_ENV) or "").strip()
    if not raw:
        return DEFAULT_MAX_ORDERS
    try:
        value = int(raw)
    except ValueError as exc:
        raise RepeatGuardConfigError(
            MAX_ORDERS_ENV, raw, "is not a whole number"
        ) from exc
    if value < MIN_MAX_ORDERS:
        raise RepeatGuardConfigError(
            MAX_ORDERS_ENV, raw, f"is below the minimum of {MIN_MAX_ORDERS}"
        )
    return value


def repeat_window_seconds() -> float:
    """The repeat window. A setting may only make it tighter."""
    raw = (os.getenv(REPEAT_WINDOW_ENV) or "").strip()
    if not raw:
        return DEFAULT_WINDOW_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise RepeatGuardConfigError(
            REPEAT_WINDOW_ENV, raw, "is not a number of seconds"
        ) from exc
    if value < MIN_WINDOW_SECONDS:
        raise RepeatGuardConfigError(
            REPEAT_WINDOW_ENV, raw, f"is below the minimum of {MIN_WINDOW_SECONDS:.0f}s"
        )
    return value


def _audit_rows() -> list[dict[str, Any]]:
    """Rows from the durable ledger, reloaded when Cloud starts."""
    from .governed_workflows import get_governed_workflow_engine

    return list(get_governed_workflow_engine().audit_log)


def _timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _order_ticket(detail: Any) -> Any:
    try:
        parsed = json.loads(str(detail))
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    broker = parsed.get("broker_response")
    if not isinstance(broker, dict):
        return None
    return broker.get("order")


def accepted_orders(
    symbol: str, *, now: datetime | None = None
) -> list[dict[str, Any]]:
    """This executor's accepted dispatch rows for ``symbol`` inside the window."""
    scope = f"demo:{str(symbol or '')[:32]}"
    moment = now or datetime.now(timezone.utc)
    cutoff = moment - timedelta(seconds=repeat_window_seconds())
    accepted: list[dict[str, Any]] = []
    for row in _audit_rows():
        if row.get("action") != DISPATCH_ACTION or row.get("result") != DISPATCH_RESULT:
            continue
        if row.get("scope") != scope:
            continue
        when = _timestamp(row.get("timestamp"))
        if when is None or when < cutoff:
            continue
        accepted.append(
            {
                "timestamp": when,
                "order_ticket": _order_ticket(row.get("detail")),
                "correlation_id": row.get("correlation_id"),
            }
        )
    accepted.sort(key=lambda item: item["timestamp"])
    return accepted


def check_repeat(symbol: str, *, now: datetime | None = None) -> None:
    """Refuse when this symbol already reached the limit inside the window."""
    limit = max_orders_per_symbol()
    orders = accepted_orders(symbol, now=now)
    if len(orders) >= limit:
        raise RepeatGuardRefused(
            symbol=str(symbol or ""),
            window_seconds=repeat_window_seconds(),
            count=len(orders),
            max_orders=limit,
            earliest_order_ticket=orders[0]["order_ticket"],
        )
