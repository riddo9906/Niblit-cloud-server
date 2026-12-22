"""Hardened MT5 order construction, precheck and send.

The gateway never trusts a caller-supplied dictionary as a broker request. Every
field is rebuilt from the terminal's own symbol metadata, the volume is aligned
to the broker's step and bounds, the price comes from the current tick, and the
result is accepted only for an explicit retcode allowlist. The protected ticket
is refused before the terminal is touched.

The ``mt5`` module is injected so the refusal paths are testable without a
terminal installed.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from app.trading.mt5_governance import (  # single operator-cap source of truth
    HARD_MAX_POSITIONS,
    HARD_MAX_VOLUME,
    PROTECTED_POSITION_ID,
    SYMBOL_TRADE_MODE_FULL,
)

#: 10008 PLACED, 10009 DONE, 10010 DONE_PARTIAL. Everything else is a refusal.
ALLOWED_RETCODES = frozenset({10008, 10009, 10010})

TRADE_ACTION_DEAL = 1
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
ORDER_TIME_GTC = 0

MAX_DEVIATION_POINTS = 200


class DispatchRefused(Exception):
    """A stable, non-secret refusal code plus a short operator detail."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail or self.code}


def _require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise DispatchRefused(code, detail)


def _as_float(value: Any, code: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DispatchRefused(code, "a numeric value is required") from exc
    _require(math.isfinite(number), code, "a finite value is required")
    return number


def _normalize_volume(volume: float, info: Any) -> float:
    step = float(getattr(info, "volume_step", 0.0) or 0.0)
    minimum = float(getattr(info, "volume_min", 0.0) or 0.0)
    maximum = float(getattr(info, "volume_max", 0.0) or math.inf)
    _require(volume > 0, "volume_invalid", "volume must be positive")
    _require(volume >= minimum, "volume_below_minimum", f"minimum is {minimum}")
    _require(volume <= maximum, "volume_above_maximum", f"maximum is {maximum}")
    if step > 0:
        steps = round(volume / step)
        aligned = round(steps * step, 8)
        _require(abs(aligned - volume) < step / 1000.0, "volume_not_on_step", f"step is {step}")
        return aligned
    return volume


def _filling_mode(mt5: Any, symbol: str) -> int:
    """Choose a filling mode the symbol actually advertises."""
    flags = 0
    try:
        flags = int(getattr(mt5.symbol_info(symbol), "filling_mode", 0) or 0)
    except Exception:  # noqa: BLE001 - a missing mask falls back to FOK below
        flags = 0
    # ORDER_FILLING_FOK = 0, IOC = 1. Prefer FOK when advertised.
    if flags & 1:
        return 1
    return 0


def build_order_request(mt5: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild a broker request from verified terminal state."""
    _require(isinstance(request, Mapping), "order_request_invalid", "an object is required")
    _require(
        str(request.get("position_id", "")) != PROTECTED_POSITION_ID,
        "protected_position",
        f"position {PROTECTED_POSITION_ID} is excluded",
    )

    symbol = str(request.get("symbol") or "").strip()
    _require(bool(symbol), "symbol_missing", "a symbol is required")

    info = mt5.symbol_info(symbol)
    _require(info is not None, "symbol_unknown", "the terminal does not know this symbol")
    if not bool(getattr(info, "visible", True)):
        # Selecting is a terminal-side subscription, not an order.
        mt5.symbol_select(symbol, True)
        info = mt5.symbol_info(symbol)
        _require(info is not None, "symbol_unavailable", "the symbol could not be selected")

    trade_mode = getattr(info, "trade_mode", SYMBOL_TRADE_MODE_FULL)
    _require(
        int(trade_mode) == SYMBOL_TRADE_MODE_FULL,
        "symbol_not_fully_tradable",
        f"trade_mode={trade_mode}",
    )

    tick = mt5.symbol_info_tick(symbol)
    _require(tick is not None, "tick_unavailable", "no current price")
    _require(
        float(getattr(tick, "ask", 0.0)) > 0 and float(getattr(tick, "bid", 0.0)) > 0,
        "tick_invalid",
        "bid/ask is not usable",
    )

    side = str(request.get("side") or request.get("type") or "").strip().lower()
    _require(side in {"buy", "sell"}, "side_invalid", "side must be buy or sell")
    order_type = ORDER_TYPE_BUY if side == "buy" else ORDER_TYPE_SELL
    price = float(tick.ask) if side == "buy" else float(tick.bid)

    volume = _normalize_volume(_as_float(request.get("volume"), "volume_invalid"), info)

    point = float(getattr(info, "point", 0.0) or 0.0)
    digits = int(getattr(info, "digits", 5) or 5)
    stops_level = float(getattr(info, "trade_stops_level", 0) or 0) * point
    spread = max(0.0, float(tick.ask) - float(tick.bid))

    deviation = request.get("deviation")
    deviation = int(_as_float(deviation, "deviation_invalid")) if deviation not in (None, "") else 20
    _require(0 < deviation <= MAX_DEVIATION_POINTS, "deviation_out_of_range", f"0 < deviation <= {MAX_DEVIATION_POINTS}")

    # An operator may pin the exact price the approval binds. It is accepted
    # only inside the order's own deviation of the live tick; the broker still
    # applies that deviation, so a stale price cannot slip through.
    pinned_price = request.get("price")
    if pinned_price not in (None, ""):
        pinned = _as_float(pinned_price, "order_price_invalid")
        _require(pinned > 0, "order_price_invalid", "price must be positive")
        _require(
            abs(pinned - price) <= deviation * point,
            "order_price_out_of_range",
            f"the pinned price is more than {deviation} points from the tick",
        )
        price = pinned

    stop_loss = request.get("stop_loss")
    take_profit = request.get("take_profit")
    _require(stop_loss not in (None, ""), "stop_loss_required",
             "every order must carry a stop loss")
    _require(take_profit not in (None, ""), "take_profit_required",
             "every order must carry a take profit")
    stop_loss = _as_float(stop_loss, "stop_loss_invalid")
    take_profit = _as_float(take_profit, "take_profit_invalid")
    _require(stop_loss > 0, "stop_loss_invalid", "stop loss must be a positive price")
    _require(take_profit > 0, "take_profit_invalid", "take profit must be a positive price")

    minimum_distance = max(stops_level, spread * 1.5)
    if stop_loss:
        distance = (price - stop_loss) if side == "buy" else (stop_loss - price)
        _require(distance > 0, "stop_loss_wrong_side", "a stop must be on the losing side")
        _require(distance >= minimum_distance, "stop_loss_too_close", f"minimum distance is {minimum_distance}")
    if take_profit:
        distance = (take_profit - price) if side == "buy" else (price - take_profit)
        _require(distance > 0, "take_profit_wrong_side", "a target must be on the winning side")
        _require(distance >= minimum_distance, "take_profit_too_close", f"minimum distance is {minimum_distance}")

    return {
        "action": TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": round(price, digits),
        "sl": round(stop_loss, digits) if stop_loss else 0.0,
        "tp": round(take_profit, digits) if take_profit else 0.0,
        "deviation": deviation,
        "magic": int(request.get("magic") or 20261203),
        "comment": "niblit-governed",
        "type_time": ORDER_TIME_GTC,
        "type_filling": _filling_mode(mt5, symbol),
    }


def enforce_operator_caps(mt5: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce the canonical operator caps against this live broker snapshot."""
    requested = _as_float(request.get("volume"), "volume_invalid")
    _require(requested <= HARD_MAX_VOLUME, "operator_cap_max_volume",
             f"operator cap max_volume={HARD_MAX_VOLUME:.2f}; requested={requested:.2f}")
    try:
        positions = mt5.positions_get()
    except Exception as exc:  # noqa: BLE001 - broker state must be readable
        raise DispatchRefused(
            "operator_cap_max_positions_unverifiable",
            f"operator cap max_positions={HARD_MAX_POSITIONS}; broker positions_get failed",
        ) from exc
    _require(positions is not None, "operator_cap_max_positions_unverifiable",
             f"operator cap max_positions={HARD_MAX_POSITIONS}; broker open-position state unavailable")
    open_count = len(positions)
    _require(open_count + 1 <= HARD_MAX_POSITIONS, "operator_cap_max_positions",
             f"operator cap max_positions={HARD_MAX_POSITIONS}; current_open_positions={open_count}")
    return {"max_volume": HARD_MAX_VOLUME, "max_positions": HARD_MAX_POSITIONS,
            "current_open_positions": open_count, "requested_volume": requested}


def precheck(mt5: Any, request: Mapping[str, Any], *,
             built_request: Mapping[str, Any] | None = None) -> bool:
    """Build and broker-validate the request without sending it."""
    enforce_operator_caps(mt5, request)
    built = dict(built_request) if built_request is not None else build_order_request(mt5, request)
    result = mt5.order_check(built)
    if result is None:
        raise DispatchRefused("order_check_unavailable", "the terminal returned no check result")
    retcode = int(getattr(result, "retcode", -1))
    _require(retcode == 0, f"order_check_refused:{retcode}", "the broker rejected the request at check time")
    return True


def dispatch(mt5: Any, request: Mapping[str, Any], *, core_grant: Any = None,
             built_request: Mapping[str, Any] | None = None,
             mutation: str = "demo.order.submit") -> dict[str, Any]:
    """Send only with a valid, non-expired Core grant for this exact mutation and trace."""
    from app.trading.executor_core_client import core_execution_grant_error

    mutation_value = str(mutation or "demo.order.submit")
    if mutation_value not in {"demo.order.submit", "live.order.submit"}:
        raise DispatchRefused("mutation_not_allowlisted", "this dispatch mutation is not allowed")
    trace_id = str(getattr(core_grant, "trace_id", "") or "")
    grant_error = core_execution_grant_error(
        core_grant, trace_id=trace_id, mutation=mutation_value,
    )
    _require(not grant_error, grant_error or "core_execution_grant_required",
             "order_send requires a verified Core-consumed approval and active Core lease")
    trace_id = core_grant.trace_id
    precheck(mt5, request, built_request=built_request)
    built = dict(built_request) if built_request is not None else build_order_request(mt5, request)
    built["comment"] = "nbl:" + str(trace_id)[:24]
    result = mt5.order_send(built)
    if result is None:
        raise DispatchRefused("order_send_unavailable", "the terminal returned no send result")
    retcode = int(getattr(result, "retcode", -1))
    payload: dict[str, Any] = {
        "trace_id": str(trace_id),
        "core_approval_id": core_grant.approval_id,
        "core_lease_id": core_grant.lease_id,
        "broker_request": dict(built),
        "retcode": retcode,
        "order": getattr(result, "order", None),
        "deal": getattr(result, "deal", None),
        "volume": getattr(result, "volume", None),
        "price": getattr(result, "price", None),
        "comment": str(getattr(result, "comment", "") or "")[:120],
        "request_comment": built["comment"],
        "ok": retcode in ALLOWED_RETCODES,
    }
    if retcode not in ALLOWED_RETCODES:
        raise DispatchRefused(
            f"order_send_refused:{retcode}",
            str(getattr(result, "comment", "") or "the broker refused the order")[:160],
        )
    return payload
