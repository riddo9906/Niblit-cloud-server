"""Governed flatten of exactly one demo MT5 position.

A flatten is not "a sell": it closes a named ticket that an earlier governed
open created, and it must stay joinable to that open. The opening dispatch
stamped its trace into the broker comment (``nbl:<trace>``). This module builds
the opposite-side close with that same trace, sends it only under a Core
execution grant whose trace matches, and reports the broker response plus the
resulting position state so the caller can record an audit receipt against the
single trace.

The mutation is Core-side ``demo.position.close`` — a lease for
``demo.order.submit`` cannot close a position.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.trading.mt5_dispatch import ALLOWED_RETCODES, DispatchRefused
from app.trading.mt5_official_order_control import build_mt5_close_position_request

#: Core allowlists this separately from demo.order.submit.
CLOSE_MUTATION = "demo.position.close"


def _require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise DispatchRefused(code, detail)


def build_flatten_ticket(
    mt5: Any,
    *,
    symbol: str,
    position_ticket: int,
    position_type: int,
    volume: float,
    executing_identity: str,
) -> dict[str, Any]:
    """The exact-position ticket Core compares against the approved digest.

    ``side`` is the closing side, not the position's side: closing a long is a
    sell. Price comes from the terminal tick, never from the caller.
    """
    built = build_mt5_close_position_request(
        mt5,
        symbol=symbol,
        position_ticket=position_ticket,
        position_type=position_type,
        volume=volume,
    )
    is_long = int(position_type) == int(getattr(mt5, "ORDER_TYPE_BUY", 0))
    return {
        "symbol": str(built["symbol"]).strip().upper(),
        "side": "sell" if is_long else "buy",
        "volume": float(built["volume"]),
        "price": float(built["price"]),
        "sl": None,
        "tp": None,
        "executing_identity": str(executing_identity),
    }


def validate_flatten_ticket(
    mt5: Any,
    *,
    ticket: Any,
    symbol: str,
    position_ticket: int,
    position_type: int,
    volume: float,
    executing_identity: str,
) -> dict[str, Any]:
    """Check a Core-approved close ticket against the live demo position.

    Core owns the exact ticket and its single-use approval. Cloud only proves
    the ticket still names this open position and a price that is close to the
    live tick before consuming the approval and sending it.
    """
    required = {"symbol", "side", "volume", "price", "sl", "tp", "executing_identity"}
    if not isinstance(ticket, Mapping) or set(ticket) != required:
        raise DispatchRefused("flatten_ticket_invalid", "approved close ticket shape is invalid")
    t_symbol = str(ticket.get("symbol") or "").strip().upper()
    t_side = str(ticket.get("side") or "").strip().lower()
    t_identity = str(ticket.get("executing_identity") or "").strip()
    try:
        t_volume = float(ticket.get("volume"))
        t_price = float(ticket.get("price"))
    except (TypeError, ValueError) as exc:
        raise DispatchRefused("flatten_ticket_invalid", "approved close ticket numbers are invalid") from exc
    if not t_symbol or t_side not in {"buy", "sell"} or not t_identity:
        raise DispatchRefused("flatten_ticket_invalid", "approved close ticket is incomplete")
    if ticket.get("sl") is not None or ticket.get("tp") is not None:
        raise DispatchRefused("flatten_ticket_invalid", "a close ticket has no stop loss or take profit")
    if not (t_volume > 0 and t_price > 0) or t_volume != t_volume or t_price != t_price:
        raise DispatchRefused("flatten_ticket_invalid", "approved close ticket numbers must be positive")
    is_long = int(position_type) == int(getattr(mt5, "ORDER_TYPE_BUY", 0))
    expected_side = "sell" if is_long else "buy"
    if t_symbol != str(symbol or "").strip().upper():
        raise DispatchRefused("flatten_symbol_mismatch", "approved close ticket symbol does not match")
    if t_side != expected_side:
        raise DispatchRefused("flatten_side_mismatch", "approved close ticket side does not close this position")
    if t_identity != str(executing_identity or ""):
        raise DispatchRefused("flatten_identity_mismatch", "approved close ticket executor does not match")
    if abs(t_volume - float(volume)) > 1e-8:
        raise DispatchRefused("flatten_volume_mismatch", "approved close ticket volume does not match")
    try:
        positions = mt5.positions_get(symbol=symbol)
    except Exception as exc:  # noqa: BLE001 - an unreadable snapshot is reported, not guessed
        raise DispatchRefused("positions_unreadable", "broker positions could not be read") from exc
    if positions is None:
        raise DispatchRefused("positions_unreadable", "broker positions could not be read")
    match = next(
        (item for item in positions if int(getattr(item, "ticket", -1)) == int(position_ticket)),
        None,
    )
    if match is None:
        raise DispatchRefused("position_not_open", "the named demo position is not open")
    if int(getattr(match, "type", -1)) != int(position_type):
        raise DispatchRefused("flatten_position_mismatch", "position type changed since the close started")
    if abs(float(getattr(match, "volume", 0.0) or 0.0) - float(volume)) > 1e-8:
        raise DispatchRefused("flatten_volume_mismatch", "position volume changed since the close started")
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise DispatchRefused("tick_unavailable", "the terminal returned no tick for the close price check")
    live_price = float(tick.bid if is_long else tick.ask)
    info = mt5.symbol_info(symbol)
    digits = int(getattr(info, "digits", 5) or 5)
    default_point = 10 ** -digits
    point = float(getattr(info, "point", default_point) or default_point)
    tolerance = max(point * 50.0, 1e-9)
    if abs(t_price - live_price) > tolerance:
        raise DispatchRefused(
            "flatten_price_stale",
            "approved close price is no longer near the live tick; create a fresh close",
        )
    return {
        "symbol": t_symbol,
        "side": t_side,
        "volume": t_volume,
        "price": t_price,
        "sl": None,
        "tp": None,
        "executing_identity": t_identity,
    }


def _broker_request(built: Mapping[str, Any]) -> dict[str, Any]:
    """Drop provenance keys the broker request does not have."""
    return {key: value for key, value in dict(built).items() if key != "trace_id"}


def _positions_after(mt5: Any, symbol: str) -> list[dict[str, Any]] | None:
    try:
        raw = mt5.positions_get(symbol=symbol)
    except Exception:  # noqa: BLE001 - an unreadable snapshot is reported, not guessed
        return None
    if raw is None:
        return None
    return [
        {
            "ticket": getattr(item, "ticket", None),
            "symbol": getattr(item, "symbol", None),
            "volume": getattr(item, "volume", None),
            "price_open": getattr(item, "price_open", None),
            "comment": getattr(item, "comment", None),
        }
        for item in raw
    ]


def dispatch_flatten(
    mt5: Any,
    *,
    symbol: str,
    position_ticket: int,
    position_type: int,
    volume: float,
    trace_id: str,
    core_grant: Any,
    built_request: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check and send one close under the opening position's trace.

    The trace is attached to the request before ``order_check`` and before
    ``order_send``, so there is no window in which the position is closed
    without the trace that governs it.
    """
    from app.trading.executor_core_client import core_execution_grant_error

    trace = str(trace_id or "").strip()
    _require(bool(trace), "trace_id_required", "a flatten must carry its opening trace")
    grant_error = core_execution_grant_error(
        core_grant, trace_id=trace, mutation=CLOSE_MUTATION,
    )
    if grant_error == "lease_trace_mismatch":
        grant_error = "flatten_trace_mismatch"
    _require(
        not grant_error,
        grant_error or "core_execution_grant_required",
        "a flatten requires a verified Core-consumed approval and active Core lease for this trace and mutation",
    )

    if built_request is not None:
        request = _broker_request(built_request)
    else:
        request = {
            key: value
            for key, value in build_mt5_close_position_request(
                mt5,
                symbol=symbol,
                position_ticket=position_ticket,
                position_type=position_type,
                volume=volume,
                trace_id=trace,
            ).items()
            if key != "trace_id"
        }
    # The open path stamps `nbl:<trace>`; the close carries the identical
    # comment, so the broker's two history rows join on one trace.
    request["comment"] = "nbl:" + trace[:24]

    check = mt5.order_check(request)
    _require(check is not None, "order_check_unavailable", "the terminal returned no check result")
    check_retcode = int(getattr(check, "retcode", -1))
    _require(
        check_retcode == 0,
        f"order_check_refused:{check_retcode}",
        "the broker rejected the close at check time",
    )

    result = mt5.order_send(request)
    _require(result is not None, "order_send_unavailable", "the terminal returned no send result")
    retcode = int(getattr(result, "retcode", -1))
    payload: dict[str, Any] = {
        "trace_id": trace,
        "core_approval_id": core_grant.approval_id,
        "core_lease_id": core_grant.lease_id,
        "position_ticket": int(position_ticket),
        "broker_request": {"trace_id": trace, "request": request},
        "retcode": retcode,
        "order": getattr(result, "order", None),
        "deal": getattr(result, "deal", None),
        "volume": getattr(result, "volume", None),
        "price": getattr(result, "price", None),
        "comment": str(getattr(result, "comment", "") or "")[:120],
        "request_comment": request["comment"],
        "ok": retcode in ALLOWED_RETCODES,
    }
    _require(
        retcode in ALLOWED_RETCODES,
        f"order_send_refused:{retcode}",
        str(getattr(result, "comment", "") or "the broker refused the close")[:160],
    )

    after = _positions_after(mt5, symbol)
    still_open = None if after is None else any(
        str(item.get("ticket")) == str(int(position_ticket)) for item in after
    )
    payload["positions_after_flatten"] = after
    payload["position_state"] = (
        "unverifiable" if still_open is None else ("open" if still_open else "flat")
    )
    payload["closed"] = still_open is False
    return payload
