from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.trading.mt5_executor_terminal import (
    EXECUTOR_DATA_ENV,
    EXECUTOR_LOGIN_ENV,
    EXECUTOR_TERMINAL_ENV,
    OBSERVER_DATA_ENV,
    OBSERVER_LOGIN_ENV,
    OBSERVER_TERMINAL_ENV,
    ExecutorTerminalError,
    initialize_executor_terminal,
)


class FakeMT5:
    def __init__(self, terminal_path: str, data_path: str, login: str = "2002"):
        self.path = terminal_path
        self.data_path = data_path
        self.login = login
        self.initialized = False
        self.shutdown_called = False

    def initialize(self, path, portable):
        self.initialized = True
        assert portable is True
        assert path == self.path
        return True

    def terminal_info(self):
        return SimpleNamespace(path=self.path, data_path=self.data_path)

    def account_info(self):
        return SimpleNamespace(login=self.login, server="Exness-Demo", trade_mode=0)

    def shutdown(self):
        self.shutdown_called = True


def configure_paths(monkeypatch, tmp_path: Path, *, executor_login="2002", observer_login="1001"):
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
        EXECUTOR_TERMINAL_ENV: str(executor_exe),
        EXECUTOR_DATA_ENV: str(executor_data),
        EXECUTOR_LOGIN_ENV: executor_login,
        OBSERVER_TERMINAL_ENV: str(observer_exe),
        OBSERVER_DATA_ENV: str(observer_data),
        OBSERVER_LOGIN_ENV: observer_login,
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return executor_exe, executor_data, observer_exe, observer_data


def test_executor_requires_a_separate_portable_terminal_and_data_directory(monkeypatch, tmp_path):
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path)
    fake = FakeMT5(str(exe), str(data))
    result = initialize_executor_terminal(fake)
    assert result["terminal_path_verified"] == "true"
    assert result["data_path_verified"] == "true"
    assert result["observer_path_distinct"] == "true"
    assert result["observer_login_distinct"] == "true"
    assert result["identity"].startswith("mt5-demo-executor:")
    assert fake.initialized is True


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


def test_same_login_is_refused_before_terminal_attach(monkeypatch, tmp_path):
    exe, data, _, _ = configure_paths(monkeypatch, tmp_path, executor_login="same", observer_login="same")
    fake = FakeMT5(str(exe), str(data), login="same")
    with pytest.raises(ExecutorTerminalError, match="login_matches_observer"):
        initialize_executor_terminal(fake)
    assert fake.initialized is False
