"""Official MetaTrader5 preflight & Core-gated order control wrapper."""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)
MQL5_COMMENT_MAX = 25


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
    core_approval_id: str | None = None,
    core_lease_id: str | None = None,
    trace_id: str | None = None,
) -> Dict[str, Any]:
    """Send only when this invocation carries both Core authority receipts."""
    if not (core_approved and execute_send and core_approval_id and core_lease_id and trace_id):
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "core_approved": bool(core_approved),
            "blocked_reason": "core_approval_and_lease_required",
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

    send_dict = _to_result_dict(mt5_module.order_send(request))
    return {
        "dispatched": True,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "core_approved": True,
        "order_check": check_dict,
        "order_send": send_dict,
    }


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
) -> Dict[str, Any]:
    """Build official TRADE_ACTION_DEAL opposite-side close request, excluding 622748453.

    The comment is bounded to MQL5_COMMENT_MAX (25 chars) to prevent
    MQL5 error: comment too long.
    """
    if str(position_ticket) == PROTECTED_POSITION_ID:
        raise ValueError(f"Protected position {PROTECTED_POSITION_ID} cannot be closed")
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
    return {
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
