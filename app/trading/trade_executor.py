"""Cloud side of the one thin trade path.

Cloud is only the broker adapter. It sends a broker order only after:
  * the environment is allowed (live requires the explicit shared switch),
  * the portable executor terminal matches the expected account/server,
  * fixed caps hold on the live broker snapshot,
  * Core consumed the argument-bound approval and issued a single-use lease.
The fill is read back from the broker's own deal history and open positions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from app.trading.governed_workflows import ActionScope, get_governed_workflow_engine
from app.trading.mt5_dispatch import (
    DispatchRefused,
    ORDER_TYPE_BUY,
    build_order_request,
    dispatch as mt5_send,
    enforce_operator_caps,
    precheck as mt5_precheck,
)
from app.trading.mt5_governance import (
    DEFAULT_MAX_VOLUME,
    HARD_MAX_POSITIONS,
    HARD_MAX_VOLUME,
)

logger = logging.getLogger(__name__)

LIVE_SWITCH_ENV = "NIBLIT_TRADE_LIVE_SWITCH_FILE"
DEMO_MUTATION = "demo.order.submit"
LIVE_MUTATION = "live.order.submit"

_DEMO_ENV = (
    "NIBLIT_EXECUTOR_MT5_TERMINAL_PATH",
    "NIBLIT_EXECUTOR_MT5_DATA_PATH",
    "NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN",
    "NIBLIT_EXECUTOR_MT5_EXPECTED_SERVER",
)
_LIVE_ENV = (
    "NIBLIT_LIVE_EXECUTOR_MT5_TERMINAL_PATH",
    "NIBLIT_LIVE_EXECUTOR_MT5_DATA_PATH",
    "NIBLIT_LIVE_MT5_EXPECTED_LOGIN",
    "NIBLIT_LIVE_MT5_EXPECTED_SERVER",
)


class TradeExecutorError(Exception):
    def __init__(self, code: str, detail: str = "", status: int = 409) -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail or code
        self.status = status


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _is_default_install(path: str) -> bool:
    target = _norm(path)
    install = _norm(r"C:\Program Files\MetaTrader 5")
    return target == install or target.startswith(install + os.sep)


def _descriptor_switch_value() -> str:
    """Read the switch path from the shared Niblit runtime descriptor."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = []
    override = (os.getenv("NIBLIT_RUNTIME_CONFIG") or "").strip()
    if override:
        candidates.append(Path(override))
    for sibling in ("Niblit", "niblit"):
        candidates.append(repo_root.parent / sibling / "config" / "runtime.r23.json")
    candidates.append(repo_root / "config" / "runtime.r23.json")
    for candidate in candidates:
        try:
            data = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for section in ("cloud", "core"):
            block = data.get(section)
            env = block.get("env") if isinstance(block, dict) else None
            if isinstance(env, dict):
                raw = str(env.get(LIVE_SWITCH_ENV) or "").strip()
                if raw:
                    return raw
    return ""


def live_switch_path() -> Path | None:
    """One switch file: env override, then the runtime descriptor declaration."""
    raw = (os.getenv(LIVE_SWITCH_ENV) or "").strip() or _descriptor_switch_value()
    return Path(raw) if raw else None


def live_switch_enabled() -> bool:
    path = live_switch_path()
    if path is None:
        return False
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("enabled") is True


def initialize_trade_terminal(environment: str, mt5: Any) -> dict[str, str]:
    names = _DEMO_ENV if environment == "demo" else _LIVE_ENV
    if environment not in {"demo", "live"}:
        raise TradeExecutorError("environment_invalid", "environment must be demo or live", 422)
    values = {name: (os.getenv(name) or "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise TradeExecutorError(
            "executor_terminal_not_configured",
            "Missing terminal configuration: " + ", ".join(missing),
            503,
        )
    terminal_exe = values[names[0]]
    expected_data = values[names[1]]
    expected_login = values[names[2]]
    expected_server = values[names[3]]
    if _is_default_install(terminal_exe) or not Path(terminal_exe).is_file():
        raise TradeExecutorError("executor_terminal_refused", "Executor terminal path is missing or is the stock installation.", 503)
    if _is_default_install(expected_data):
        raise TradeExecutorError("executor_terminal_refused", "Executor data path may not be the stock installation.", 503)
    if not mt5.initialize(path=terminal_exe, portable=True):
        raise TradeExecutorError("executor_mt5_initialize_failed", "Portable executor terminal did not initialize.", 503)
    try:
        terminal = mt5.terminal_info()
        account = mt5.account_info()
        if terminal is None or account is None:
            raise TradeExecutorError("executor_terminal_unavailable", "Terminal or account information is unavailable.", 503)
        actual_path = str(getattr(terminal, "path", "") or "")
        actual_data = str(getattr(terminal, "data_path", "") or "")
        if _is_default_install(actual_path) or _is_default_install(actual_data):
            raise TradeExecutorError("executor_terminal_refused", "Terminal attached to the stock installation.", 503)
        if _norm(actual_path) != _norm(os.path.dirname(terminal_exe)):
            raise TradeExecutorError("executor_terminal_path_mismatch", "Terminal path does not match configuration.", 409)
        if _norm(actual_data) != _norm(expected_data):
            raise TradeExecutorError("executor_data_path_mismatch", "Terminal data path does not match configuration.", 409)
        login = str(getattr(account, "login", "") or "")
        server = str(getattr(account, "server", "") or "")
        trade_mode = int(getattr(account, "trade_mode", -1))
        if login != expected_login:
            raise TradeExecutorError("executor_login_mismatch", "Terminal login does not match configuration.", 409)
        if server != expected_server:
            raise TradeExecutorError("executor_server_mismatch", "Terminal server does not match configuration.", 409)
        if environment == "demo" and trade_mode != 0:
            raise TradeExecutorError("executor_account_not_demo", "Demo path requires a demo account.", 409)
        if environment == "live" and trade_mode != 2:
            raise TradeExecutorError("executor_account_not_live", "Live path requires a real account.", 409)
        account_id = hashlib.sha256(f"{server}:{login}".encode("utf-8")).hexdigest()[:16]
        return {
            "identity": "mt5-trade:" + account_id,
            "account_id": account_id,
            "login_fingerprint": hashlib.sha256(login.encode("utf-8")).hexdigest(),
            "server_fingerprint": hashlib.sha256(server.encode("utf-8")).hexdigest(),
            "environment": environment,
        }
    except Exception:
        # Do not call shutdown: the portable terminal is shared with the MT5
        # adapter and shutting it down would drop the adapter's market data.
        raise


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise TradeExecutorError("trade_ticket_invalid", f"{field} must be numeric", 422)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TradeExecutorError("trade_ticket_invalid", f"{field} must be numeric", 422) from exc
    if not math.isfinite(number):
        raise TradeExecutorError("trade_ticket_invalid", f"{field} must be finite", 422)
    return number


def _normalise_ticket(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TradeExecutorError("trade_ticket_invalid", "ticket is required", 422)
    required = {"symbol", "side", "volume", "price", "sl", "tp", "executing_identity"}
    if set(value) != required:
        raise TradeExecutorError("trade_ticket_invalid", "ticket fields do not match the approved shape", 422)
    symbol = str(value["symbol"] or "").strip()
    side = str(value["side"] or "").strip().lower()
    identity = str(value["executing_identity"] or "").strip()
    if not symbol or side not in {"buy", "sell"} or not identity:
        raise TradeExecutorError("trade_ticket_invalid", "ticket symbol, side or identity is invalid", 422)
    volume = _finite(value["volume"], "volume")
    price = _finite(value["price"], "price")
    if volume <= 0 or price <= 0:
        raise TradeExecutorError("trade_ticket_invalid", "ticket volume and price must be positive", 422)
    return {
        "symbol": symbol,
        "symbol_upper": symbol.upper(),
        "side": side,
        "volume": volume,
        "price": price,
        "sl": None if value["sl"] is None else _finite(value["sl"], "sl"),
        "tp": None if value["tp"] is None else _finite(value["tp"], "tp"),
        "executing_identity": identity,
    }


def enforce_trade_caps(mt5: Any, order_request: Mapping[str, Any], built: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fixed operator caps: max lots and one open position, verified on the broker."""
    requested = _finite(order_request.get("volume"), "volume")
    built_volume = _finite(built.get("volume"), "volume") if built is not None else requested
    if requested > DEFAULT_MAX_VOLUME or built_volume > DEFAULT_MAX_VOLUME:
        raise DispatchRefused(
            "max_lots_cap",
            f"Fixed cap is {DEFAULT_MAX_VOLUME} lots; requested {max(requested, built_volume)}",
        )
    if requested > HARD_MAX_VOLUME:
        raise DispatchRefused("operator_cap_max_volume", f"Hard cap is {HARD_MAX_VOLUME} lots")
    positions = mt5.positions_get()
    if positions is None:
        raise DispatchRefused("open_positions_unverifiable", "Broker open positions could not be read")
    open_count = len(positions)
    if open_count + 1 > HARD_MAX_POSITIONS:
        raise DispatchRefused(
            "max_open_positions_cap",
            f"Fixed cap is {HARD_MAX_POSITIONS} open position; currently {open_count}",
        )
    return {
        "max_lots": DEFAULT_MAX_VOLUME,
        "max_open_positions": HARD_MAX_POSITIONS,
        "open_positions_now": open_count,
        "requested_volume": requested,
        "built_volume": built_volume,
    }


def _read_fill(mt5: Any, trace_id: str, deal: Any) -> dict[str, Any] | None:
    if not deal:
        return None
    try:
        deals = mt5.history_deals_get(ticket=int(deal))
    except Exception:
        return None
    if not deals:
        return None
    item = deals[0]
    return {
        "trace_id": trace_id,
        "ticket": getattr(item, "ticket", None),
        "order": getattr(item, "order", None),
        "volume": getattr(item, "volume", None),
        "price": getattr(item, "price", None),
        "time": getattr(item, "time", None),
        "symbol": getattr(item, "symbol", None),
        "comment": getattr(item, "comment", None),
    }


def _read_positions(mt5: Any, trace_id: str, symbol: str | None = None) -> list[dict[str, Any]] | None:
    try:
        raw = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
    except Exception:
        return None
    if raw is None:
        return None
    return [
        {
            "trace_id": trace_id,
            "ticket": getattr(item, "ticket", None),
            "volume": getattr(item, "volume", None),
            "price_open": getattr(item, "price_open", None),
            "sl": getattr(item, "sl", None),
            "tp": getattr(item, "tp", None),
            "symbol": getattr(item, "symbol", None),
            "comment": getattr(item, "comment", None),
        }
        for item in raw
    ]


def dispatch_trade(
    payload: Mapping[str, Any],
    *,
    mt5: Any = None,
    client: Any = None,
    engine: Any = None,
    switch_enabled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one Cloud-side dispatch for an already Core-approved ticket."""
    from app.trading.executor_core_client import CoreExecutorClient, CoreExecutorRefused

    if not isinstance(payload, Mapping):
        raise TradeExecutorError("dispatch_invalid", "Request body must be an object", 422)
    environment = str(payload.get("environment") or "").strip().lower()
    if environment not in {"demo", "live"}:
        raise TradeExecutorError("environment_invalid", "environment must be demo or live", 422)
    approval_id = str(payload.get("approval_id") or "").strip()
    trace_id = str(payload.get("trace_id") or "").strip()
    if not approval_id or not trace_id:
        raise TradeExecutorError("core_approval_and_trace_required", "Core approval and trace are required.", 422)
    order_request = payload.get("order_request")
    if not isinstance(order_request, Mapping) or not order_request:
        raise TradeExecutorError("order_request_required", "order_request is required.", 422)
    ticket = _normalise_ticket(payload.get("ticket"))

    mutation = LIVE_MUTATION if environment == "live" else DEMO_MUTATION
    scope = f"{environment}:{ticket['symbol_upper'][:32]}"
    action = ActionScope.TRADING_LIVE_DISPATCH if environment == "live" else ActionScope.TRADING_DEMO_DISPATCH
    actor = str(payload.get("actor") or "operator")[:80]

    if engine is None:
        try:
            engine = get_governed_workflow_engine()
        except Exception:
            engine = None

    def receipt(result: str, reason: str, detail: dict[str, Any] | None = None) -> bool:
        if engine is None:
            return False
        try:
            receipt_detail = {"reason": reason, "environment": environment, "trace_id": trace_id,
                              **(detail or {})}
            engine._record_audit(
                actor=actor, action=action, scope=scope,
                approval_reference=approval_id, result=result,
                correlation_id=trace_id,
                detail=json.dumps(receipt_detail, sort_keys=True, default=str),
            )
            return True
        except Exception:
            logger.exception("Cloud trade receipt append failed for trace_id=%s", trace_id)
            return False

    if ticket["sl"] is None or ticket["tp"] is None:
        receipt("refused", "protection_required", {"broker_calls": 0})
        raise TradeExecutorError(
            "protection_required",
            "Every demo and live order requires a stop loss and a take profit.",
            422,
        )
    request_sl = order_request.get("stop_loss", order_request.get("sl"))
    request_tp = order_request.get("take_profit", order_request.get("tp"))
    if request_sl in (None, "") or request_tp in (None, ""):
        receipt("refused", "protection_required", {"broker_calls": 0})
        raise TradeExecutorError(
            "protection_required",
            "order_request must carry stop_loss and take_profit.",
            422,
        )

    if environment == "live":
        enabled = switch_enabled() if switch_enabled is not None else live_switch_enabled()
        if not enabled:
            receipt("refused", "live_disabled", {"broker_calls": 0})
            raise TradeExecutorError("live_disabled", "Live orders are switched off.", 409)

    if client is None:
        try:
            client = CoreExecutorClient()
        except CoreExecutorRefused as exc:
            raise TradeExecutorError(str(exc.code), "Core executor client is not configured.", 503) from exc

    lease = None
    mt5_owned = False
    terminal_identity: dict[str, str] | None = None
    lease_released = False
    lease_consumed = False
    try:
        if mt5 is None:
            try:
                import MetaTrader5 as mt5_module  # type: ignore
            except ImportError as exc:
                raise TradeExecutorError("mt5_python_package_unavailable", "MetaTrader5 package unavailable.", 503) from exc
            mt5 = mt5_module
            mt5_owned = True
        terminal_identity = initialize_trade_terminal(environment, mt5)
        executing_identity = terminal_identity["identity"]
        if not approval_id.startswith("niblit-exec-apr-"):
            raise TradeExecutorError("core_approval_invalid", "A Core execution approval id is required.", 422)
        lease = client.acquire(
            trace_id=trace_id, owner_identity=executing_identity,
            approval_id=approval_id, ttl_seconds=60, mutation=mutation,
        )
        built = build_order_request(mt5, order_request)
        if str(built.get("symbol") or "").upper() != ticket["symbol_upper"]:
            raise DispatchRefused("ticket_symbol_mismatch", "Built symbol does not match the approved ticket")
        built_side = "buy" if int(built.get("type", -1)) == ORDER_TYPE_BUY else "sell"
        if built_side != ticket["side"]:
            raise DispatchRefused("ticket_side_mismatch", "Built side does not match the approved ticket")
        built_sl = float(built.get("sl") or 0.0)
        built_tp = float(built.get("tp") or 0.0)
        if built_sl <= 0 or built_tp <= 0:
            raise DispatchRefused("protection_required", "Every order requires a stop loss and a take profit")
        info = mt5.symbol_info(str(built["symbol"]))
        digits = int(getattr(info, "digits", 5) or 5)
        tolerance = max(1e-9, (10 ** -digits) / 2.0)
        if abs(built_sl - float(ticket["sl"])) > tolerance or abs(built_tp - float(ticket["tp"])) > tolerance:
            raise DispatchRefused(
                "protection_binding_mismatch",
                "Broker stop loss / take profit do not match the approved ticket",
            )
        caps_snapshot = enforce_trade_caps(mt5, order_request, built)
        enforce_operator_caps(mt5, order_request)
        mt5_precheck(mt5, order_request, built_request=built)
        actual_ticket = {
            "symbol": str(built["symbol"]).strip().upper(),
            "side": built_side,
            "volume": float(built["volume"]),
            "price": float(built["price"]),
            "sl": None if not float(built.get("sl") or 0.0) else float(built["sl"]),
            "tp": None if not float(built.get("tp") or 0.0) else float(built["tp"]),
            "executing_identity": executing_identity,
        }
        client.heartbeat(lease_id=lease["lease_id"], owner_identity=executing_identity, trace_id=trace_id)
        consumed = client.consume(
            approval_id=approval_id, ticket=actual_ticket, trace_id=trace_id,
            lease_id=lease["lease_id"], owner_identity=executing_identity,
            mutation=mutation,
        )
        # Consumption turns the lease into a consumed single-use lease; it is
        # not held anymore, so there is no heartbeat or release after this point.
        lease_consumed = True
        core_grant = client.execution_grant(consumed, lease, trace_id, mutation=mutation)
        broker_response = mt5_send(
            mt5, order_request, core_grant=core_grant,
            built_request=built, mutation=mutation,
        )
        fill = _read_fill(mt5, trace_id, broker_response.get("deal"))
        positions_after = _read_positions(mt5, trace_id)
        position = None
        if positions_after:
            order_ticket = broker_response.get("order")
            position = next(
                (item for item in positions_after
                 if order_ticket is not None and str(item.get("ticket")) == str(order_ticket)),
                next((item for item in positions_after
                      if str(item.get("symbol") or "").upper() == ticket["symbol_upper"]), None),
            )
        protection_verified = bool(
            position is not None
            and float(position.get("sl") or 0.0) > 0
            and float(position.get("tp") or 0.0) > 0
            and abs(float(position.get("sl") or 0.0) - float(ticket["sl"])) <= tolerance
            and abs(float(position.get("tp") or 0.0) - float(ticket["tp"])) <= tolerance
        )
        result: dict[str, Any] = {
            "ok": True,
            "dispatched": bool(broker_response.get("ok")),
            "environment": environment,
            "trace_id": trace_id,
            "approval_consumed": True,
            "execution_lease_id": lease["lease_id"],
            "executor_identity": executing_identity,
            "mutation": mutation,
            "caps": caps_snapshot,
            "precheck": {"trace_id": trace_id, "ok": True, "operator_caps": caps_snapshot},
            "broker_request": broker_response.get("broker_request"),
            "broker_response": {k: broker_response.get(k) for k in
                                ("retcode", "order", "deal", "volume", "price", "comment", "ok")},
            "fill": fill,
            "position": position,
            "positions_after": positions_after,
            "protection": {
                "stop_loss": float(ticket["sl"]),
                "take_profit": float(ticket["tp"]),
                "verified_on_position": protection_verified,
            },
        }
        result["receipt_recorded"] = receipt(
            "dispatched" if result["dispatched"] else "refused",
            "broker_response_recorded", result,
        )
        result["receipt"] = {"action": action.value if hasattr(action, "value") else str(action),
                             "result": "dispatched", "recorded": result["receipt_recorded"]}
        result["lease_consumed"] = True
        result["lease_released"] = False
        return result
    except TradeExecutorError as exc:
        receipt("refused", exc.code, {"broker_calls": 0})
        raise
    except CoreExecutorRefused as exc:
        receipt("refused", str(exc.code), {"trace_id": trace_id})
        raise TradeExecutorError(str(exc.code), "Core execution authority refused the order.", exc.status_code) from exc
    except DispatchRefused as exc:
        receipt("refused", exc.code, {"trace_id": trace_id})
        raise TradeExecutorError(exc.code, exc.detail, 409) from exc
    finally:
        if lease is not None and not lease_released and not lease_consumed and terminal_identity is not None:
            try:
                client.release(lease_id=lease["lease_id"],
                               owner_identity=str(terminal_identity["identity"]), trace_id=trace_id)
            except Exception:
                logger.exception("Core execution lease release failed for trace_id=%s", trace_id)
        # Keep the shared portable terminal attached for the MT5 adapter.
        # Calling mt5.shutdown() here would close the adapter's terminal.
        _ = mt5_owned
