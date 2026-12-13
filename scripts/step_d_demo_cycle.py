"""Step D preparation: executor identity check and the one-run demo cycle.

``identity`` attaches to the configured portable executor terminal and prints
the account number, server and trade_mode. It places no order.

``cycle`` opens one small demo position through Core approval + Cloud dispatch,
then closes the same ticket through Core approval + Cloud flatten. It is the
Step D demo cycle and must only run after a demo account is signed in.

Both commands use only the environment variables documented in
``docs/STEP_D_DEMO_RUNBOOK.md``. No secret is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLOUD_URL_ENV = "NIBLIT_CLOUD_SERVER_URL"
CORE_URL_ENV = "NIBLIT_CORE_URL"
DEFAULT_CLOUD = "http://127.0.0.1:8791"
DEFAULT_CORE = "http://127.0.0.1:8801"
CORE_OPERATOR_TOKEN_ENV = "NIBLIT_CONTROL_API_TOKEN"
CLOUD_SERVICE_TOKEN_ENV = "NIBLIT_TRADING_SERVICE_TOKEN"


class StepDRefused(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _post(url: str, token: str, body: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=30.0, trust_env=False) as client:
        response = client.post(
            url,
            json=body,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
    try:
        payload = response.json()
    except ValueError:
        payload = {"detail": f"HTTP {response.status_code}"}
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else payload
        code = detail.get("code") if isinstance(detail, dict) else str(detail)
        raise StepDRefused(f"{url.rsplit('/', 1)[-1]}:{response.status_code}:{code}")
    if not isinstance(payload, dict):
        raise StepDRefused("unexpected_response_shape")
    return payload


def _attach():
    import MetaTrader5 as mt5  # type: ignore

    from app.trading.mt5_executor_terminal import initialize_executor_terminal

    identity = initialize_executor_terminal(mt5)
    return mt5, identity


def _identity_report() -> dict[str, Any]:
    from app.trading.mt5_executor_terminal import (
        EXECUTOR_DATA_ENV,
        EXECUTOR_LOGIN_ENV,
        EXECUTOR_SERVER_ENV,
        EXECUTOR_TERMINAL_ENV,
        OBSERVER_DATA_ENV,
        OBSERVER_LOGIN_ENV,
        OBSERVER_TERMINAL_ENV,
    )

    names = (
        EXECUTOR_TERMINAL_ENV, EXECUTOR_DATA_ENV, EXECUTOR_LOGIN_ENV,
        EXECUTOR_SERVER_ENV,
        OBSERVER_TERMINAL_ENV, OBSERVER_DATA_ENV, OBSERVER_LOGIN_ENV,
    )
    return {
        "variables_set": {name: bool((os.getenv(name) or "").strip()) for name in names},
        "executor_terminal": os.getenv(EXECUTOR_TERMINAL_ENV, ""),
        "executor_data": os.getenv(EXECUTOR_DATA_ENV, ""),
        "executor_server": os.getenv(EXECUTOR_SERVER_ENV, ""),
        "observer_terminal": os.getenv(OBSERVER_TERMINAL_ENV, ""),
        "observer_data": os.getenv(OBSERVER_DATA_ENV, ""),
        "distinct_terminals": (
            os.path.normcase(os.path.abspath(os.getenv(EXECUTOR_TERMINAL_ENV, "e")))
            != os.path.normcase(os.path.abspath(os.getenv(OBSERVER_TERMINAL_ENV, "o")))
        ),
        "distinct_data_directories": (
            os.path.normcase(os.path.abspath(os.getenv(EXECUTOR_DATA_ENV, "e")))
            != os.path.normcase(os.path.abspath(os.getenv(OBSERVER_DATA_ENV, "o")))
        ),
    }


def identity() -> int:
    from app.trading.mt5_executor_terminal import ExecutorTerminalError

    report = _identity_report()
    print(json.dumps({"configuration": report}, indent=2))
    if not all(report["variables_set"].values()):
        print(json.dumps({
            "attached": False,
            "reason": "executor_and_observer_terminal_identity_not_configured",
            "order_sent": False,
        }, indent=2))
        return 2
    try:
        mt5, terminal_identity = _attach()
    except ExecutorTerminalError as exc:
        print(json.dumps({"attached": False, "reason": exc.code, "order_sent": False}, indent=2))
        return 3
    try:
        account = mt5.account_info()
        terminal = mt5.terminal_info()
        print(json.dumps({
            "attached": True,
            "login": str(getattr(account, "login", "") or ""),
            "server": str(getattr(account, "server", "") or ""),
            "trade_mode": int(getattr(account, "trade_mode", -1)),
            "terminal_path": str(getattr(terminal, "path", "") or ""),
            "data_path": str(getattr(terminal, "data_path", "") or ""),
            "executor_identity": terminal_identity["identity"],
            "distinct_terminals": report["distinct_terminals"],
            "distinct_data_directories": report["distinct_data_directories"],
            "order_sent": False,
        }, indent=2))
        return 0
    finally:
        mt5.shutdown()


def _ticket_for_open(mt5: Any, symbol: str, side: str, volume: float,
                     executing_identity: str, pinned_price: float | None) -> dict[str, Any]:
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info is None or tick is None:
        raise StepDRefused("symbol_or_tick_unavailable")
    price = float(tick.ask if side == "buy" else tick.bid)
    if pinned_price is not None:
        price = float(pinned_price)
    return {
        "symbol": symbol.strip().upper(),
        "side": side,
        "volume": float(volume),
        "price": round(price, int(getattr(info, "digits", 5) or 5)),
        "sl": None,
        "tp": None,
        "executing_identity": executing_identity,
    }


def _await_position(mt5: Any, order_ticket: Any, *,
                    terminal_path: str | None = None,
                    timeout: float = 25.0) -> tuple[Any, list[dict[str, Any]]]:
    """Wait for the opened position with a bounded, explained retry.

    The read is unfiltered: the broker matches its symbols case-sensitively
    (``EURUSDm``), so a filtered read with a normalised name can return nothing
    while the position is open. The match is on the order ticket and the
    position identifier.

    Right after Cloud's dispatch handler returns, this process no longer holds
    the terminal link (``-4 Terminal: Not found``). That is a lost connection,
    not an empty book, so each failed read is followed by a re-attach and the
    whole wait is bounded. Every attempt is recorded, so a failure names its
    cause instead of hiding behind a longer sleep.
    """
    deadline = time.time() + timeout
    attempts: list[dict[str, Any]] = []
    connected = True
    while time.time() < deadline:
        if not connected:
            ok = bool(terminal_path) and bool(mt5.initialize(path=terminal_path, portable=True))
            if not ok:
                attempts.append({"initialize": False,
                                 "error": list(mt5.last_error() or [])})
                time.sleep(0.5)
                continue
            connected = True
        positions = mt5.positions_get()
        error = mt5.last_error()
        found = None
        if positions is not None:
            for position in positions:
                if order_ticket is not None and (
                    int(getattr(position, "ticket", -1)) == int(order_ticket)
                    or int(getattr(position, "identifier", -1)) == int(order_ticket)
                ):
                    found = position
                    break
        attempts.append({
            "positions": None if positions is None else len(positions),
            "error": list(error) if error else None,
            "matched": found is not None,
        })
        if found is not None:
            return found, attempts
        if positions is None:
            # The handle is stale; drop it so the next pass re-attaches.
            mt5.shutdown()
            connected = False
        time.sleep(0.5)
    return None, attempts


def cycle(symbol: str, side: str, volume: float, price: float | None,
          timeframe: str = "1m") -> int:
    from app.trading.mt5_executor_terminal import ExecutorTerminalError
    from app.trading.mt5_flatten import build_flatten_ticket

    core = (os.getenv(CORE_URL_ENV) or DEFAULT_CORE).rstrip("/")
    cloud = (os.getenv(CLOUD_URL_ENV) or DEFAULT_CLOUD).rstrip("/")
    operator_token = (os.getenv(CORE_OPERATOR_TOKEN_ENV) or "").strip()
    service_token = (os.getenv(CLOUD_SERVICE_TOKEN_ENV) or "").strip()
    if len(operator_token) < 32 or len(service_token) < 32:
        raise StepDRefused("operator_or_service_token_not_configured")

    try:
        mt5, terminal_identity = _attach()
    except ExecutorTerminalError as exc:
        print(json.dumps({"dispatched": False, "reason": exc.code, "order_sent": False}, indent=2))
        return 3
    try:
        account = mt5.account_info()
        executing_identity = terminal_identity["identity"]
        print(json.dumps({
            "attached_login": str(getattr(account, "login", "") or ""),
            "server": str(getattr(account, "server", "") or ""),
            "trade_mode": int(getattr(account, "trade_mode", -1)),
        }, indent=2))
        # One open at a time. A position left open by an earlier run (or by a
        # close that failed) blocks a new open here, before any approval.
        existing = mt5.positions_get()
        if existing:
            print(json.dumps({
                "dispatched": False,
                "reason": "open_position_exists",
                "message": (
                    "A position is already open. No new open was sent. "
                    "Close it before you run another cycle."
                ),
                "positions": [
                    {"ticket": int(getattr(item, "ticket", -1)),
                     "symbol": str(getattr(item, "symbol", "")),
                     "volume": float(getattr(item, "volume", 0.0) or 0.0),
                     "comment": str(getattr(item, "comment", "") or "")}
                    for item in existing
                ],
                "order_sent": False,
            }, indent=2))
            return 5

        terminal_path = (os.getenv("NIBLIT_EXECUTOR_MT5_TERMINAL_PATH") or "").strip() or None

        # One trace for the whole cycle: approval, dispatch, close approval and
        # flatten all carry the same value.
        trace = "stepd-cycle-" + uuid.uuid4().hex
        # Cloud rebuilds the broker price from the live tick. Core binds the
        # approval to the exact price the ticket carries, so a tick move during
        # the round trip is a digest mismatch. Retry with a fresh read until the
        # two prices agree; never widen the approval.
        opened = None
        evidence = None
        approval = None
        for attempt in range(1, 21):
            if attempt > 1:
                if not mt5.initialize(path=terminal_path, portable=True):
                    raise StepDRefused("executor_terminal_reattach_failed")
            ticket = _ticket_for_open(mt5, symbol, side, volume, executing_identity, price)
            # Let go of the single terminal connection before Cloud takes it.
            mt5.shutdown()
            approval = _post(f"{core}/api/trading/governed/approval", operator_token, {
                "environment": "demo",
                "trace_id": trace,
                "ticket": ticket,
                "ttl_seconds": 120,
            })
            # Bind one fresh MCS view to this Core approval. Cloud reads the view
            # itself; the returned digest joins the approval with the evidence.
            evidence = _post(f"{cloud}/trading/governed/evidence", service_token, {
                "approval_id": approval["approval_id"],
                "binding_digest": approval["binding_digest"],
                "trace_id": trace,
                "symbol": symbol,
                "timeframe": timeframe,
                "ticket": ticket,
            })
            try:
                opened = _post(f"{cloud}/trading/governed/dispatch", service_token, {
                    "environment": "demo",
                    "approval_id": approval["approval_id"],
                    # The broker symbol keeps its own case ("EURUSDm"); only the
                    # approved ticket is upper-cased, which is what Cloud compares.
                    "order_request": {
                        "symbol": symbol, "side": side, "volume": volume,
                        "price": ticket["price"],
                        "deviation": 20,
                    },
                    "ticket": ticket,
                    "trace_id": trace,
                    "executing_identity": executing_identity,
                    "timeframe": timeframe,
                    "action_digest": evidence["action_digest"],
                })
            except StepDRefused as exc:
                if "approval_digest_mismatch" not in exc.code:
                    raise
                print(json.dumps({"attempt": attempt, "retry": exc.code}, indent=2))
                continue
            print(json.dumps({
                "attempt": attempt,
                "trace_id": trace,
                "approval_id": approval["approval_id"],
                "binding_digest": approval["binding_digest"],
                "ticket": ticket,
                "mcs_evidence": evidence,
            }, indent=2))
            break
        if opened is None:
            raise StepDRefused("open_not_dispatched_after_price_retries")
        print(json.dumps({"trace_id": trace, "open": opened}, indent=2))
        if not opened.get("dispatched"):
            raise StepDRefused("open_not_dispatched")

        # The order ticket is in the broker response, not at the top level.
        order_ticket = (opened.get("broker_response") or {}).get("order")
        position, attempts = _await_position(
            mt5, order_ticket, terminal_path=terminal_path,
        )
        print(json.dumps({"position_wait_attempts": attempts}, indent=2))
        if position is None:
            last = attempts[-1] if attempts else {}
            raise StepDRefused(f"position_not_visible_after_open:{last.get('error')}")

        # Use the broker's own symbol and position, not the normalised ticket
        # text: the broker matches symbols case-sensitively.
        broker_symbol = str(getattr(position, "symbol", "") or symbol)
        position_ticket = int(getattr(position, "ticket"))
        position_type = int(getattr(position, "type"))
        volume_closed = float(getattr(position, "volume", volume))

        # The close ticket carries a price read from the live tick. Core binds
        # that price, and Cloud rebuilds the ticket a moment later. A tick move
        # in that window is a digest mismatch, not a refusal of the close, so
        # take a fresh approval and try once more. Two attempts only.
        closed = None
        close_failure = None
        # Any error here leaves a position open. Catch every kind, so the
        # operator still gets the STILL OPEN block and a non-zero exit.
        try:
            for close_attempt in (1, 2):
                if close_attempt > 1:
                    time.sleep(1.0)
                    if not mt5.initialize(path=terminal_path, portable=True):
                        close_failure = "executor_terminal_reattach_failed"
                        break
                try:
                    still = [item for item in (mt5.positions_get() or [])
                             if int(getattr(item, "ticket", -1)) == position_ticket]
                    if not still:
                        # The position is gone: a close already landed.
                        closed = {"closed": True, "position_state": "flat",
                                  "note": "position was already closed"}
                        break
                    current = still[0]
                    broker_symbol = str(getattr(current, "symbol", "") or broker_symbol)
                    volume_closed = float(getattr(current, "volume", volume_closed))
                    position_type = int(getattr(current, "type", position_type))
                    close_ticket = build_flatten_ticket(
                        mt5,
                        symbol=broker_symbol,
                        position_ticket=position_ticket,
                        position_type=position_type,
                        volume=volume_closed,
                        executing_identity=executing_identity,
                    )
                finally:
                    mt5.shutdown()
                close_approval = _post(f"{core}/api/trading/governed/approval", operator_token, {
                    "environment": "demo",
                    "trace_id": trace,
                    "ticket": close_ticket,
                    "ttl_seconds": 120,
                })
                try:
                    closed = _post(f"{cloud}/trading/governed/flatten", service_token, {
                        "environment": "demo",
                        "approval_id": close_approval["approval_id"],
                        "trace_id": trace,
                        "symbol": broker_symbol,
                        "position_ticket": position_ticket,
                        "position_type": position_type,
                        "volume": volume_closed,
                        "timeframe": timeframe,
                        "actor": "step-d-operator",
                    })
                except StepDRefused as exc:
                    close_failure = exc.code
                    print(json.dumps({"close_attempt": close_attempt,
                                      "refused": exc.code}, indent=2))
                    if "approval_digest_mismatch" not in exc.code:
                        break
                    continue
                print(json.dumps({
                    "close_attempt": close_attempt,
                    "ticket_price": close_ticket["price"],
                    "trace_id": trace,
                    "close": closed,
                }, indent=2))
                break
        except Exception as exc:  # noqa: BLE001 - a close fault must be reported
            close_failure = f"{type(exc).__name__}:{exc}"

        if closed is None or not closed.get("closed"):
            print(json.dumps({
                "still_open": True,
                "message": (
                    f"STILL OPEN: position {position_ticket} on {broker_symbol}, "
                    f"{volume_closed} lots, is still open. No new open was sent. "
                    "Close it before you run another cycle."
                ),
                "ticket": position_ticket,
                "symbol": broker_symbol,
                "volume": volume_closed,
                "close_failure": close_failure,
                "order_sent": False,
            }, indent=2))
            return 6
        return 0
    finally:
        mt5.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("identity", "cycle"))
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--side", choices=("buy", "sell"), default="buy")
    parser.add_argument("--volume", type=float, default=0.01)
    parser.add_argument("--price", type=float, default=None,
                        help="pin the ticket price instead of reading the current tick")
    parser.add_argument("--timeframe", default="1m",
                        help="MCS view timeframe; it must be fresh within the maximum age")
    args = parser.parse_args()
    try:
        if args.command == "identity":
            return identity()
        return cycle(args.symbol, args.side, args.volume, args.price, args.timeframe)
    except StepDRefused as exc:
        print(json.dumps({"refused": exc.code, "order_sent": False}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
