"""Unit tests for the read-only observer bars source (no real terminal)."""

from __future__ import annotations

import sys
import time
import types

import pytest

from app.trading import mt5_observer_bars as bars


class _Rates(list):
    pass


def _fake_mt5(
    *, login: int = 555001, select: bool = True, forming: bool = True,
    symbol_info: object | None = None,
) -> types.ModuleType:
    mt5 = types.ModuleType("MetaTrader5")
    now = int(time.time())
    closed = now // 3600 * 3600 - 3600
    rows = [
        {"time": closed - 3600, "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1, "tick_volume": 10},
        {"time": closed, "open": 1.1, "high": 1.3, "low": 1.0, "close": 1.2, "tick_volume": 11},
    ]
    if forming:
        rows.append({"time": closed + 3600, "open": 1.2, "high": 1.4, "low": 1.1, "close": 1.3, "tick_volume": 12})
    mt5.TIMEFRAME_H1 = 16385
    mt5.TIMEFRAME_M5 = 5
    mt5.last_error = lambda: (0, "ok")
    mt5.initialize = lambda path: True
    mt5.shutdown = lambda: None
    mt5.symbol_select = lambda symbol, enable: select
    mt5.copy_rates_from_pos = lambda symbol, timeframe, start, count: _Rates(rows[:count])
    mt5.account_info = lambda: types.SimpleNamespace(login=login, server="Fake-Demo")
    mt5.symbol_info = lambda symbol: symbol_info
    return mt5


@pytest.fixture()
def terminal(tmp_path, monkeypatch):
    exe = tmp_path / "terminal64.exe"
    exe.write_text("stub", encoding="utf-8")
    monkeypatch.setenv(bars.OBSERVER_TERMINAL_ENV, str(exe))
    monkeypatch.setenv(bars.OBSERVER_LOGIN_ENV, "555001")
    return exe


def test_reads_closed_bars_only(terminal, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5())
    rows = bars.read_bars("EURUSD", "1h", 10)
    assert len(rows) == 2, "the forming bar must be dropped"
    assert rows[-1] == (rows[-1][0], 1.1, 1.3, 1.0, 1.2, 11.0)
    assert all(len(row) == 6 for row in rows)


def test_spread_is_converted_from_points(terminal, monkeypatch) -> None:
    info = types.SimpleNamespace(spread=20, point=0.1, digits=1)
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5(symbol_info=info))
    rows, quote = bars.read_bars_and_quote("US500", "1h", 10)
    assert len(rows) == 2
    assert quote == {
        "spread_points": 20,
        "point": 0.1,
        "digits": 1,
        "spread_price": 2.0,
    }


def test_missing_symbol_info_keeps_spread_null(terminal, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5(symbol_info=None))
    rows, quote = bars.read_bars_and_quote("EURUSD", "1h", 10)
    assert len(rows) == 2
    assert quote is None


def test_wrong_login_is_refused_before_reading(terminal, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5(login=201150968))
    with pytest.raises(bars.ObserverBarsError) as excinfo:
        bars.read_bars("EURUSD", "1h", 10)
    assert excinfo.value.code == "observer_login_mismatch"


def test_unconfigured_terminal_is_refused(monkeypatch) -> None:
    monkeypatch.delenv(bars.OBSERVER_TERMINAL_ENV, raising=False)
    with pytest.raises(bars.ObserverBarsError) as excinfo:
        bars.read_bars("EURUSD", "1h", 10)
    assert excinfo.value.code == "observer_terminal_not_configured"


def test_unsupported_timeframe_is_refused(terminal, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5())
    with pytest.raises(bars.ObserverBarsError) as excinfo:
        bars.read_bars("EURUSD", "7m", 10)
    assert excinfo.value.code == "timeframe_unsupported"


def test_unavailable_symbol_is_refused(terminal, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "MetaTrader5", _fake_mt5(select=False))
    with pytest.raises(bars.ObserverBarsError) as excinfo:
        bars.read_bars("NOPE", "1h", 10)
    assert excinfo.value.code == "symbol_unavailable"
