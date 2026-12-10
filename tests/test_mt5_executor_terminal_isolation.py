from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.trading.mt5_executor_terminal import (
    DEFAULT_TERMINAL_EXE,
    EXECUTOR_DATA_ENV,
    EXECUTOR_LOGIN_ENV,
    EXECUTOR_SERVER_ENV,
    EXECUTOR_TERMINAL_ENV,
    LIVE_ACCOUNT_DATA_FOLDER_ENV,
    OBSERVER_DATA_ENV,
    OBSERVER_LOGIN_ENV,
    OBSERVER_TERMINAL_ENV,
    ExecutorTerminalError,
    initialize_executor_terminal,
)


#: A made-up live-folder name. The real one is never in the code or the tests.
LIVE_FOLDER = "live-account-data-folder-for-tests"


class FakeMT5:
    """A terminal stub that records every call that could reach the broker."""

    def __init__(self, terminal_path: str, data_path: str, login: str = "2002",
                 *, trade_mode: int = 0, server: str = "Exness-Demo",
                 reported_path: str | None = None,
                 reported_data: str | None = None):
        self.path = terminal_path
        self.reported_path = reported_path or terminal_path
        self.data_path = data_path
        self.reported_data = reported_data or data_path
        self.login = login
        self.trade_mode = trade_mode
        self.server = server
        self.initialized = False
        self.shutdown_called = False
        #: Anything a broker would see. Every refusal must leave this empty.
        self.broker_calls: list[str] = []

    def initialize(self, path, portable):
        self.initialized = True
        assert portable is True
        # The module resolves the env path, which restores the on-disk case.
        assert os.path.normcase(os.path.abspath(path)) == os.path.normcase(
            os.path.abspath(self.path)
        )
        return True

    def terminal_info(self):
        return SimpleNamespace(path=self.reported_path, data_path=self.reported_data)

    def account_info(self):
        return SimpleNamespace(login=self.login, server=self.server,
                               trade_mode=self.trade_mode)

    def order_check(self, request):
        self.broker_calls.append("order_check")
        raise AssertionError("the guard let a broker call through")

    def order_send(self, request):
        self.broker_calls.append("order_send")
        raise AssertionError("the guard let a broker call through")

    def shutdown(self):
        self.shutdown_called = True


def configure_paths(monkeypatch, tmp_path: Path, *, executor_login="2002",
                    observer_login="1001", executor_server="Exness-Demo"):
    executor_dir = tmp_path / "executor-install"
    observer_dir = tmp_path / "observer-install"
    executor_dir.mkdir()
    observer_dir.mkdir()
    executor_exe = executor_dir / "terminal64.exe"
    observer_exe = observer_dir / "terminal64.exe"
    executor_exe.write_bytes(b"portable-executor-terminal")
    observer_exe.write_bytes(b"observer-terminal")
    executor_data = tmp_path / "executor-data"
    observer_data = tmp_path / "observer-data"
    executor_data.mkdir()
    observer_data.mkdir()
    values = {
        LIVE_ACCOUNT_DATA_FOLDER_ENV: LIVE_FOLDER,
        EXECUTOR_TERMINAL_ENV: str(executor_exe),
        EXECUTOR_DATA_ENV: str(executor_data),
        EXECUTOR_LOGIN_ENV: executor_login,
        EXECUTOR_SERVER_ENV: executor_server,
        OBSERVER_TERMINAL_ENV: str(observer_exe),
        OBSERVER_DATA_ENV: str(observer_data),
        OBSERVER_LOGIN_ENV: observer_login,
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return executor_exe, executor_data, observer_exe, observer_data


def test_executor_requires_a_separate_terminal_and_data_directory(monkeypatch, tmp_path):
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data))
    result = initialize_executor_terminal(fake)
    assert result["terminal_path_verified"] == "true"
    assert result["data_path_verified"] == "true"
    assert result["observer_path_distinct"] == "true"
    assert result["observer_login_distinct"] == "true"
    assert result["identity"].startswith("mt5-demo-executor:")
    assert fake.initialized is True
    assert fake.broker_calls == []


def test_missing_terminal_identity_fails_before_mt5_initialize(monkeypatch):
    for key in (
        EXECUTOR_TERMINAL_ENV, EXECUTOR_DATA_ENV, EXECUTOR_LOGIN_ENV,
        OBSERVER_TERMINAL_ENV, OBSERVER_DATA_ENV, OBSERVER_LOGIN_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    fake = FakeMT5("missing", "missing")
    with pytest.raises(ExecutorTerminalError, match="not_configured"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False


def test_shared_terminal_or_data_directory_is_refused(monkeypatch, tmp_path):
    exe, data, observer_exe, observer_data = configure_paths(monkeypatch, tmp_path)
    monkeypatch.setenv(EXECUTOR_TERMINAL_ENV, str(observer_exe))
    fake = FakeMT5(str(observer_exe), str(data))
    with pytest.raises(ExecutorTerminalError, match="matches_observer"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False

    monkeypatch.setenv(EXECUTOR_TERMINAL_ENV, str(exe))
    monkeypatch.setenv(EXECUTOR_DATA_ENV, str(observer_data))
    fake = FakeMT5(str(exe), str(observer_data))
    with pytest.raises(ExecutorTerminalError, match="data_directory_matches"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False


def test_live_account_data_folder_is_refused_before_terminal_attach(monkeypatch, tmp_path):
    """The live account's folder is refused by name, not by a typed path."""
    exe, _, _, _ = configure_paths(monkeypatch, tmp_path)
    live_data = tmp_path / LIVE_FOLDER
    live_data.mkdir()
    monkeypatch.setenv(EXECUTOR_DATA_ENV, str(live_data))
    fake = FakeMT5(str(exe), str(live_data), login="2002", trade_mode=0)
    with pytest.raises(ExecutorTerminalError, match="executor_data_directory_is_live_account"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False
    assert fake.broker_calls == []


def test_live_account_data_folder_is_refused_after_attach(monkeypatch, tmp_path):
    """A portable env folder does not hide the live data folder in the report."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data), login="2002", trade_mode=0,
                   reported_data=str(tmp_path / LIVE_FOLDER))
    with pytest.raises(ExecutorTerminalError, match="executor_data_directory_is_live_account"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True


def test_missing_live_account_data_folder_is_refused_and_names_the_variable(
    monkeypatch, tmp_path
):
    """No default exists: a missing variable refuses, and names what to set."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    monkeypatch.delenv(LIVE_ACCOUNT_DATA_FOLDER_ENV, raising=False)
    fake = FakeMT5(str(exe), str(data))
    with pytest.raises(ExecutorTerminalError) as excinfo:
        initialize_executor_terminal(fake)
    assert excinfo.value.code == "live_account_data_folder_not_configured"
    assert LIVE_ACCOUNT_DATA_FOLDER_ENV in str(excinfo.value)
    assert fake.initialized is False
    assert fake.broker_calls == []


def test_same_login_is_refused_before_terminal_attach(monkeypatch, tmp_path):
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="same",
                                      observer_login="same")
    fake = FakeMT5(str(exe), str(data), login="same")
    with pytest.raises(ExecutorTerminalError, match="login_matches_observer"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False


# --- funded-terminal guards, proven with zero broker calls -------------------


def test_funded_account_trade_mode_is_refused_before_any_broker_call(monkeypatch, tmp_path):
    """The signed-in terminal is a real-money account: trade_mode is not 0."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    for mode in (1, 2):
        fake = FakeMT5(str(exe), str(data), login="2002", trade_mode=mode,
                       server="Headway-Real")
        with pytest.raises(ExecutorTerminalError, match="executor_account_is_not_demo"):
            initialize_executor_terminal(fake)
        assert fake.broker_calls == []
        assert fake.shutdown_called is True


def test_unexpected_login_is_refused_before_any_broker_call(monkeypatch, tmp_path):
    """A demo terminal signed in as a different account is still refused."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="7000001")
    fake = FakeMT5(str(exe), str(data), login="7000002", trade_mode=0)
    with pytest.raises(ExecutorTerminalError, match="executor_login_mismatch"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True


def test_account_switch_in_the_same_terminal_refuses_the_executor(monkeypatch, tmp_path):
    """The 08:26 demo login becomes the 09:00 live login in one terminal.

    The first call is allowed. The same terminal then reports the live account,
    and the next call is refused before any broker call.
    """
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="486129611",
                                      executor_server="Exness-MT5Trial10")
    fake = FakeMT5(str(exe), str(data), login="486129611", trade_mode=0,
                   server="Exness-MT5Trial10")
    first = initialize_executor_terminal(fake)
    assert first["identity"].startswith("mt5-demo-executor:")

    # The operator switches the account inside the same terminal window.
    fake.login = "201150968"
    fake.server = "Headway-Real"
    fake.trade_mode = 1

    # The switch changes the login first; the funded trade_mode would refuse
    # on its own. Either way the second call stops before any broker call.
    with pytest.raises(ExecutorTerminalError, match="executor_login_mismatch"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []


def test_stock_installation_path_is_refused_before_attach(monkeypatch, tmp_path):
    """The stock install is never an executor, whatever it currently shows."""
    _, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="486129611")
    monkeypatch.setenv(EXECUTOR_TERMINAL_ENV, DEFAULT_TERMINAL_EXE)
    fake = FakeMT5(DEFAULT_TERMINAL_EXE, str(data), login="486129611", trade_mode=0,
                   server="Exness-MT5Trial10")
    with pytest.raises(ExecutorTerminalError, match="executor_terminal_is_default_installation"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False
    assert fake.broker_calls == []


def test_stock_installation_report_under_a_portable_env_path_is_refused(monkeypatch, tmp_path):
    """A portable env path in the environment does not hide a stock report."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data), login="2002", trade_mode=0,
                   reported_path=DEFAULT_TERMINAL_EXE)
    with pytest.raises(ExecutorTerminalError, match="executor_terminal_is_default_installation"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True


def test_live_account_data_folder_by_full_path_is_refused(monkeypatch, tmp_path):
    """The full live data path in the environment is refused before attach."""
    exe, _, _, _ = configure_paths(monkeypatch, tmp_path)
    live_data = Path("C:/MetaQuotesData") / LIVE_FOLDER
    monkeypatch.setenv(EXECUTOR_DATA_ENV, str(live_data))
    fake = FakeMT5(str(exe), str(live_data), login="2002", trade_mode=0)
    with pytest.raises(ExecutorTerminalError, match="executor_data_directory_is_live_account"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False
    assert fake.broker_calls == []


def test_live_login_is_refused_before_any_broker_call(monkeypatch, tmp_path):
    """A demo-mode terminal carrying the funded login is refused."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="486129611")
    fake = FakeMT5(str(exe), str(data), login="201150968", trade_mode=0,
                   server="Headway-Real")
    with pytest.raises(ExecutorTerminalError, match="executor_login_mismatch"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True


def test_unexpected_server_is_refused_before_any_broker_call(monkeypatch, tmp_path):
    """The right login on the wrong server is still refused."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data), login="2002", trade_mode=0,
                   server="Other-Broker-Demo")
    with pytest.raises(ExecutorTerminalError, match="executor_server_mismatch"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True


def test_reported_path_that_is_not_the_executor_path_is_refused(monkeypatch, tmp_path):
    """A different install folder is refused, even when it is not the stock one."""
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data), login="2002", trade_mode=0,
                   reported_path=str(tmp_path / "other-install"))
    with pytest.raises(ExecutorTerminalError, match="executor_terminal_path_mismatch"):
        initialize_executor_terminal(fake)
    assert fake.broker_calls == []
    assert fake.shutdown_called is True
