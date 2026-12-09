"""Official MetaTrader5 preflight & Core-gated order control wrapper."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)
MQL5_COMMENT_MAX = 25

#: A read-only preflight may not hang the caller on an unresponsive terminal.
PREFLIGHT_TIMEOUT_SECONDS = 5.0


def _bounded_comment(comment: str, max_len: int = MQL5_COMMENT_MAX) -> str:
    """Bound MQL5 comment to maximum length."""
    if len(comment) > max_len:
        return comment[: max_len - 1] + "..."
    return comment


def resolve_mt5_filling_mode(module, filling_mode=None):
    """Resolve MT5 filling mode with falsy 0 coercion guard.

    Mappings:
      1 -> ORDER_FILLING_FOK (0)
      2 -> ORDER_FILLING_IOC (1)
      3 -> ORDER_FILLING_IOC (1)
      explicit 0 -> ORDER_FILLING_RETURN (2)
      missing/default -> ORDER_FILLING_IOC (1) only
    """
    if filling_mode is not None:
        # Explicit filling_mode provided
        fm = getattr(module, "ORDER_FILLING_FOK", 0)
        ioc = getattr(module, "ORDER_FILLING_IOC", 1)
        ret = getattr(module, "ORDER_FILLING_RETURN", 2)
        if filling_mode == 0:
            return ret
        elif filling_mode == 1:
            return fm
        elif filling_mode == 2 or filling_mode == 3:
            return ioc
        else:
            return ioc  # default fallback
    else:
        # No filling_mode attr on module - defaults to IOC(1) only
        return getattr(module, "ORDER_FILLING_IOC", 1)


def build_mt5_market_request(
    mt5_module: Any,
    symbol: str,
    side: str,
    volume: float = 0.01,
    magic: int = 879101,
    deviation: int = 15,
    sl_points: Optional[int] = None,
    tp_points: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct an official MqlTradeRequest dict after symbol & tick inspection."""
    tick = mt5_module.symbol_info_tick(symbol)
    info = mt5_module.symbol_info(symbol)
    if tick is None or info is None:
        raise ValueError(f"Symbol or tick unavailable for {symbol}")

    point = float(getattr(info, "point", 0.00001) or 0.00001)
    is_buy = side.lower() == "buy"
    order_type = mt5_module.ORDER_TYPE_BUY if is_buy else mt5_module.ORDER_TYPE_SELL
    price = float(tick.ask if is_buy else tick.bid)

    sl = 0.0
    tp = 0.0
    if sl_points is not None:
        sl = price - sl_points * point if is_buy else price + sl_points * point
    if tp_points is not None:
        tp = price + tp_points * point if is_buy else price - tp_points * point

    return {
        "action": mt5_module.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(volume),
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": int(deviation),
        "magic": int(magic),
        "comment": _bounded_comment("niblit_adaptive_sltp"),
        "type_time": mt5_module.ORDER_TIME_GTC,
        "type_filling": mt5_module.ORDER_FILLING_IOC,
    }


def _to_result_dict(obj: Any) -> Dict[str, Any]:
    if hasattr(obj, "_asdict"):
        data = obj._asdict()
    elif isinstance(obj, dict):
        data = dict(obj)
    elif hasattr(obj, "__dict__"):
        data = dict(vars(obj))
    else:
        data = {"raw": str(obj)}
    if "request" in data:
        req = data["request"]
        if hasattr(req, "_asdict"):
            data["request"] = req._asdict()
        elif hasattr(req, "__dict__"):
            data["request"] = dict(vars(req))
    return data


def gated_order_check_and_send(
    mt5_module: Any,
    request: Dict[str, Any],
    core_approved: bool = False,
    execute_send: bool = False,
    core_grant: Any = None,
) -> Dict[str, Any]:
    """Send only when this invocation carries the verified Core execution grant."""
    from app.trading.executor_core_client import is_core_execution_grant

    if not (core_approved and execute_send and is_core_execution_grant(core_grant)):
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "core_approved": bool(core_approved),
            "blocked_reason": "core_approval_and_lease_required",
        }
    trace_id = core_grant.trace_id
    from app.trading.mt5_dispatch import DispatchRefused, enforce_operator_caps
    try:
        enforce_operator_caps(mt5_module, request)
    except DispatchRefused as exc:
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "core_approved": bool(core_approved),
            "blocked_reason": exc.code,
            "detail": exc.detail,
            "trace_id": trace_id,
        }
    check_dict = _to_result_dict(mt5_module.order_check(request))
    retcode = int(check_dict.get("retcode", -1))

    if retcode != 0:
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "core_approved": bool(core_approved),
            "blocked_reason": "order_check_failed",
            "order_check": check_dict,
            "trace_id": trace_id,
        }

    # This legacy helper is precheck-only. Broker submission is centralized
    # in mt5_dispatch.dispatch so no second Cloud path can reach order_send.
    return {
        "dispatched": False,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "core_approved": True,
        "core_approval_id": core_grant.approval_id,
        "core_lease_id": core_grant.lease_id,
        "trace_id": trace_id,
        "order_check": check_dict,
        "blocked_reason": "centralized_cloud_dispatch_required",
    }


def _record_preflight_audit(
    *, actor: str, trace: str, target: str, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Write one audit line that names the trace and says this was a preflight."""
    import json

    from app.trading.governed_workflows import ActionScope, get_governed_workflow_engine

    try:
        entry = get_governed_workflow_engine()._record_audit(
            actor=actor,
            action=ActionScope.TRADING_DEMO_PREFLIGHT,
            scope=f"demo:{target[:32]}",
            approval_reference=None,
            result=str(payload.get("reason") or "preflight_refused"),
            correlation_id=trace,
            detail=json.dumps(
                {
                    "preflight": True,
                    "order_sent": False,
                    "order_check_retcode": (payload.get("order_check") or {}).get("retcode"),
                },
                sort_keys=True,
            ),
        )
        return {"recorded": True, "entry_hash": entry.get("entry_hash"), "trace_id": trace}
    except Exception as exc:  # best effort: a preflight must not fail on audit I/O
        return {"recorded": False, "error": str(exc), "trace_id": trace}


def preflight_order_check(
    mt5_module: Any,
    request: Dict[str, Any],
    *,
    trace_id: str = "",
    symbol: Optional[str] = None,
    timeout_seconds: float = PREFLIGHT_TIMEOUT_SECONDS,
    actor: str = "cloud-preflight",
) -> Dict[str, Any]:
    """Read broker margin and symbol rules without a Core grant or an order.

    ``order_check`` is not a mutation: it reads the account's margin and the
    symbol's trade rules and changes nothing. This path therefore requires no
    Core execution grant. It never calls ``order_send``, it is bounded by
    ``timeout_seconds``, and it writes an audit line that says ``preflight`` and
    carries the trace id.
    """
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout

    trace = str(trace_id or "").strip() or "preflight-" + uuid.uuid4().hex
    target = str(symbol or request.get("symbol") or "")
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(mt5_module.order_check, dict(request)).result(
            timeout=max(0.1, float(timeout_seconds))
        )
    except FutureTimeout:
        payload: Dict[str, Any] = {
            "preflight": True, "read_only": True, "trace_id": trace, "symbol": target,
            "dispatched": False, "ok": False, "reason": "preflight_timeout",
            "order_check": None,
        }
    except Exception as exc:
        payload = {
            "preflight": True, "read_only": True, "trace_id": trace, "symbol": target,
            "dispatched": False, "ok": False, "reason": "preflight_unavailable",
            "order_check": None, "detail": str(exc),
        }
    else:
        check = _to_result_dict(result)
        retcode = int(check.get("retcode", -1))
        payload = {
            "preflight": True, "read_only": True, "trace_id": trace, "symbol": target,
            "dispatched": False, "ok": retcode == 0,
            "reason": "preflight_ok" if retcode == 0 else "preflight_refused",
            "order_check": check,
        }
    finally:
        pool.shutdown(wait=False)
    payload["elapsed_seconds"] = round(time.monotonic() - started, 3)
    payload["audit"] = _record_preflight_audit(
        actor=actor, trace=trace, target=target, payload=payload
    )
    return payload


def validate_symbol_volume_and_margin(
    mt5_module: Any,
    symbol: str,
    side: str = "buy",
    volume: float = 0.01,
) -> Dict[str, Any]:
    """Validate broker volume bounds and free-margin affordability via order_check before dispatch."""
    info = mt5_module.symbol_info(symbol)
    tick = mt5_module.symbol_info_tick(symbol)
    acct = mt5_module.account_info() if hasattr(mt5_module, "account_info") else None
    if info is None or tick is None:
        return {
            "ok": False,
            "symbol": symbol,
            "reason": "SYMBOL_OR_TICK_UNAVAILABLE",
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
        }

    vol_min = float(getattr(info, "volume_min", 0.01) or 0.01)
    vol_max = float(getattr(info, "volume_max", 100.0) or 100.0)
    vol_step = float(getattr(info, "volume_step", 0.01) or 0.01)
    req_vol = float(volume)

    if req_vol < vol_min:
        return {
            "ok": False,
            "symbol": symbol,
            "requested_volume": req_vol,
            "volume_min": vol_min,
            "reason": "INVALID_VOLUME_BELOW_MIN",
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
        }
    if req_vol > vol_max:
        return {
            "ok": False,
            "symbol": symbol,
            "requested_volume": req_vol,
            "volume_max": vol_max,
            "reason": "INVALID_VOLUME_ABOVE_MAX",
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
        }
    steps = round((req_vol - vol_min) / vol_step) if vol_step > 0 else 0
    if vol_step > 0 and abs((vol_min + steps * vol_step) - req_vol) > 1e-9:
        return {
            "ok": False,
            "symbol": symbol,
            "requested_volume": req_vol,
            "volume_step": vol_step,
            "reason": "INVALID_VOLUME_STEP",
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
        }

    req = build_mt5_market_request(mt5_module, symbol=symbol, side=side, volume=req_vol)
    check_dict = _to_result_dict(mt5_module.order_check(req))
    retcode = int(check_dict.get("retcode", -1))
    req_margin = float(check_dict.get("margin", 0.0) or 0.0)
    acct_free = float(getattr(acct, "margin_free", check_dict.get("margin_free", 0.0)) or 0.0)

    if retcode != 0 or (req_margin > 0.0 and req_margin > acct_free):
        return {
            "ok": False,
            "symbol": symbol,
            "requested_volume": req_vol,
            "volume_min": vol_min,
            "required_margin": req_margin,
            "margin_free": acct_free,
            "retcode": retcode,
            "reason": "INSUFFICIENT_FREE_MARGIN" if retcode == 10019 or req_margin > acct_free else "ORDER_CHECK_REJECTED",
            "order_check": check_dict,
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
        }

    return {
        "ok": True,
        "symbol": symbol,
        "requested_volume": req_vol,
        "volume_min": vol_min,
        "required_margin": req_margin,
        "margin_free": acct_free,
        "retcode": retcode,
        "order_check": check_dict,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
    }


def screen_affordable_symbols(
    mt5_module: Any,
    symbols: list[str],
    side: str = "buy",
    requested_volume: float = 0.01,
) -> Dict[str, Any]:
    """Screen candidate symbols against broker min-lot and free-margin constraints without dispatching."""
    affordable = []
    rejected = []
    for sym in symbols:
        res = validate_symbol_volume_and_margin(
            mt5_module, symbol=sym, side=side, volume=requested_volume
        )
        if res.get("ok"):
            affordable.append(res)
        else:
            rejected.append(res)
    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "affordable_symbols": affordable,
        "rejected_symbols": rejected,
    }


def build_mt5_sltp_modify_request(
    mt5_module: Any,
    symbol: str,
    position_ticket: int | str,
    sl: float,
    tp: float = 0.0,
    magic: int = 879101,
) -> Dict[str, Any]:
    """Build official TRADE_ACTION_SLTP request to tighten stop-loss/take-profit, excluding 622748453."""
    if str(position_ticket) == PROTECTED_POSITION_ID:
        raise ValueError(f"Protected position {PROTECTED_POSITION_ID} cannot be modified")
    return {
        "action": getattr(mt5_module, "TRADE_ACTION_SLTP", 6),
        "symbol": symbol,
        "position": int(position_ticket),
        "sl": float(sl),
        "tp": float(tp),
        "magic": int(magic),
        "comment": _bounded_comment("niblit_adaptive_sltp"),
    }


def build_mt5_close_position_request(
    mt5_module: Any,
    symbol: str,
    position_ticket: int | str,
    position_type: int,
    volume: float,
    deviation: int = 20,
    magic: int = 879101,
    comment: str = "niblit_early_loss_cut",
    trace_id: str = "",
) -> Dict[str, Any]:
    """Build official TRADE_ACTION_DEAL opposite-side close request, excluding 622748453.

    The comment is bounded to MQL5_COMMENT_MAX (25 chars) to prevent
    MQL5 error: comment too long. A trace_id, when given, replaces the static
    comment with the same `nbl:` prefix the opening order carried, and is
    echoed on the returned request so the close can be joined to its open.
    """
    if str(position_ticket) == PROTECTED_POSITION_ID:
        raise ValueError(f"Protected position {PROTECTED_POSITION_ID} cannot be closed")
    trace = str(trace_id or "").strip()
    if trace:
        comment = "nbl:" + trace[:24]
    comment = _bounded_comment(comment)
    tick = mt5_module.symbol_info_tick(symbol)
    if tick is None:
        raise ValueError(f"Tick unavailable for {symbol}")
    is_long_pos = int(position_type) == int(getattr(mt5_module, "ORDER_TYPE_BUY", 0))
    close_type = (
        getattr(mt5_module, "ORDER_TYPE_SELL", 1)
        if is_long_pos
        else getattr(mt5_module, "ORDER_TYPE_BUY", 0)
    )
    price = float(tick.bid if is_long_pos else tick.ask)
    request = {
        "action": getattr(mt5_module, "TRADE_ACTION_DEAL", 1),
        "symbol": symbol,
        "volume": float(volume),
        "type": close_type,
        "position": int(position_ticket),
        "price": price,
        "deviation": int(deviation),
        "magic": int(magic),
        "comment": comment,
        "type_time": getattr(mt5_module, "ORDER_TIME_GTC", 0),
        "type_filling": getattr(mt5_module, "ORDER_FILLING_IOC", 1),
    }
    if trace:
        # Provenance for the caller; stripped before the broker request is sent
        # because MqlTradeRequest has no trace field.
        request["trace_id"] = trace
    return request
