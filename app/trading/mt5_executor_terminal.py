"""Explicit portable MT5 terminal identity for the Cloud demo executor.

The executor must never attach to the default observation terminal. A separate
portable installation/data directory and a distinct demo login are mandatory.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

EXECUTOR_TERMINAL_ENV = "NIBLIT_EXECUTOR_MT5_TERMINAL_PATH"
EXECUTOR_DATA_ENV = "NIBLIT_EXECUTOR_MT5_DATA_PATH"
EXECUTOR_LOGIN_ENV = "NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN"
OBSERVER_TERMINAL_ENV = "NIBLIT_OBSERVER_MT5_TERMINAL_PATH"
OBSERVER_DATA_ENV = "NIBLIT_OBSERVER_MT5_DATA_PATH"
OBSERVER_LOGIN_ENV = "NIBLIT_OBSERVER_MT5_EXPECTED_LOGIN"


class ExecutorTerminalError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def initialize_executor_terminal(mt5: Any) -> dict[str, str]:
    required = (
        EXECUTOR_TERMINAL_ENV, EXECUTOR_DATA_ENV, EXECUTOR_LOGIN_ENV,
        OBSERVER_TERMINAL_ENV, OBSERVER_DATA_ENV, OBSERVER_LOGIN_ENV,
    )
    values = {name: (os.getenv(name) or "").strip() for name in required}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ExecutorTerminalError("executor_and_observer_terminal_identity_not_configured")
    executor_path = Path(values[EXECUTOR_TERMINAL_ENV]).resolve()
    executor_data = Path(values[EXECUTOR_DATA_ENV]).resolve()
    observer_path = Path(values[OBSERVER_TERMINAL_ENV]).resolve()
    observer_data = Path(values[OBSERVER_DATA_ENV]).resolve()
    if not executor_path.is_file() or not executor_data.is_dir():
        raise ExecutorTerminalError("executor_portable_terminal_or_data_directory_missing")
    if _norm(str(executor_path)) == _norm(str(observer_path)):
        raise ExecutorTerminalError("executor_terminal_matches_observer_terminal")
    if _norm(str(executor_data)) == _norm(str(observer_data)):
        raise ExecutorTerminalError("executor_data_directory_matches_observer")
    if values[EXECUTOR_LOGIN_ENV] == values[OBSERVER_LOGIN_ENV]:
        raise ExecutorTerminalError("executor_login_matches_observer_login")
    if not mt5.initialize(path=str(executor_path), portable=True):
        raise ExecutorTerminalError("executor_mt5_initialize_failed")
    try:
        terminal = mt5.terminal_info()
        account = mt5.account_info()
        if terminal is None or account is None:
            raise ExecutorTerminalError("executor_terminal_or_account_unavailable")
        actual_path = str(getattr(terminal, "path", "") or "")
        actual_data = str(getattr(terminal, "data_path", "") or "")
        if _norm(actual_path) != _norm(str(executor_path)):
            raise ExecutorTerminalError("executor_terminal_path_mismatch")
        if _norm(actual_data) != _norm(str(executor_data)):
            raise ExecutorTerminalError("executor_terminal_data_path_mismatch")
        login = str(getattr(account, "login", "") or "")
        server = str(getattr(account, "server", "") or "")
        trade_mode = int(getattr(account, "trade_mode", -1))
        if login != values[EXECUTOR_LOGIN_ENV]:
            raise ExecutorTerminalError("executor_login_mismatch")
        if login == values[OBSERVER_LOGIN_ENV]:
            raise ExecutorTerminalError("executor_login_matches_observer_login")
        if trade_mode != 0:
            raise ExecutorTerminalError("executor_account_is_not_demo")
        identity_material = "|".join((actual_path, actual_data, login, server)).encode("utf-8")
        identity = "mt5-demo-executor:" + hashlib.sha256(identity_material).hexdigest()
        return {
            "identity": identity,
            "login_fingerprint": hashlib.sha256(login.encode("utf-8")).hexdigest(),
            "server_fingerprint": hashlib.sha256(server.encode("utf-8")).hexdigest(),
            "terminal_path_verified": "true",
            "data_path_verified": "true",
            "observer_path_distinct": "true",
            "observer_login_distinct": "true",
        }
    except Exception:
        mt5.shutdown()
        raise
