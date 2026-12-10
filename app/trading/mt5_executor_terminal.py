"""Explicit portable MT5 terminal identity for the Cloud demo executor.

The executor must be its own process with its own data folder and a distinct
demo login. It never attaches to the stock installation or to the live
account's data folder, and the account it finds must be demo.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

EXECUTOR_TERMINAL_ENV = "NIBLIT_EXECUTOR_MT5_TERMINAL_PATH"
EXECUTOR_DATA_ENV = "NIBLIT_EXECUTOR_MT5_DATA_PATH"
EXECUTOR_LOGIN_ENV = "NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN"
EXECUTOR_SERVER_ENV = "NIBLIT_EXECUTOR_MT5_EXPECTED_SERVER"
LIVE_ACCOUNT_DATA_FOLDER_ENV = "NIBLIT_LIVE_ACCOUNT_MT5_DATA_FOLDER"
OBSERVER_TERMINAL_ENV = "NIBLIT_OBSERVER_MT5_TERMINAL_PATH"
OBSERVER_DATA_ENV = "NIBLIT_OBSERVER_MT5_DATA_PATH"
OBSERVER_LOGIN_ENV = "NIBLIT_OBSERVER_MT5_EXPECTED_LOGIN"

#: The stock, non-portable MetaTrader installation. The account inside it can
#: change between two calls, so the executor never attaches to it.
DEFAULT_INSTALL_DIR = os.path.normcase(os.path.abspath(r"C:\Program Files\MetaTrader 5"))
DEFAULT_TERMINAL_EXE = os.path.normcase(
    os.path.abspath(r"C:\Program Files\MetaTrader 5\terminal64.exe")
)


class ExecutorTerminalError(RuntimeError):
    """A stable refusal code, with the missing variable named when there is one."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _install_dir(path: str) -> str:
    """Install directory for a path. MT5 reports the folder, not the exe."""
    normalised = _norm(path)
    if normalised.endswith(".exe"):
        return os.path.dirname(normalised)
    return normalised


def live_account_data_folder() -> str:
    """The live account's data folder name, read from the environment only.

    There is no default and no copy of the name in the code. When the value is
    missing or empty the executor refuses before any terminal attach, and the
    error names the variable that the operator must set.
    """
    value = (os.getenv(LIVE_ACCOUNT_DATA_FOLDER_ENV) or "").strip()
    if not value:
        raise ExecutorTerminalError(
            "live_account_data_folder_not_configured", LIVE_ACCOUNT_DATA_FOLDER_ENV
        )
    return value


def _is_live_account_data_dir(path: str, live_folder: str) -> bool:
    """True for the data folder that holds the live funded account."""
    return os.path.basename(_norm(path)) == live_folder


def _is_default_installation(path: str) -> bool:
    """True for the stock install directory or its terminal executable."""
    normalised = _norm(path)
    if normalised in {DEFAULT_INSTALL_DIR, DEFAULT_TERMINAL_EXE}:
        return True
    return os.path.dirname(normalised) == DEFAULT_INSTALL_DIR


def initialize_executor_terminal(mt5: Any) -> dict[str, str]:
    required = (
        EXECUTOR_TERMINAL_ENV, EXECUTOR_DATA_ENV, EXECUTOR_LOGIN_ENV,
        EXECUTOR_SERVER_ENV,
        OBSERVER_TERMINAL_ENV, OBSERVER_DATA_ENV, OBSERVER_LOGIN_ENV,
    )
    values = {name: (os.getenv(name) or "").strip() for name in required}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ExecutorTerminalError(
            "executor_and_observer_terminal_identity_not_configured", ", ".join(missing)
        )
    live_folder = live_account_data_folder()
    executor_path = Path(values[EXECUTOR_TERMINAL_ENV]).resolve()
    executor_data = Path(values[EXECUTOR_DATA_ENV]).resolve()
    observer_path = Path(values[OBSERVER_TERMINAL_ENV]).resolve()
    observer_data = Path(values[OBSERVER_DATA_ENV]).resolve()
    # The executor must be its own process with its own data folder. The stock
    # installation and the live account's data folder are refused by name
    # before any attach, so a demo login in them cannot open the door.
    if _is_default_installation(str(executor_path)):
        raise ExecutorTerminalError("executor_terminal_is_default_installation")
    if _is_live_account_data_dir(str(executor_data), live_folder):
        raise ExecutorTerminalError("executor_data_directory_is_live_account")
    if not executor_path.is_file() or not executor_data.is_dir():
        raise ExecutorTerminalError("executor_portable_terminal_or_data_directory_missing")
    if not observer_data.is_dir():
        raise ExecutorTerminalError("observer_data_directory_missing")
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
        # The path the terminal reports is the real one. The environment cannot
        # hide a stock install or the live account's data folder.
        if _is_default_installation(actual_path):
            raise ExecutorTerminalError("executor_terminal_is_default_installation")
        if _is_live_account_data_dir(actual_data, live_folder):
            raise ExecutorTerminalError("executor_data_directory_is_live_account")
        if _install_dir(actual_path) != _install_dir(str(executor_path)):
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
        if server != values[EXECUTOR_SERVER_ENV]:
            raise ExecutorTerminalError("executor_server_mismatch")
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
