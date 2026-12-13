"""Fault injection for the Step D close.

The close is made to fail with a connect error, not a refusal. The cycle must
still print the STILL OPEN block and exit 6. No terminal and no network is
touched: the MT5 module and ``_post`` are both replaced.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    path = ROOT / "scripts" / "step_d_demo_cycle.py"
    spec = importlib.util.spec_from_file_location("step_d_cycle_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeMT5:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1

    def __init__(self) -> None:
        self.opened = False

    def initialize(self, path=None, portable=True):  # noqa: ANN001
        return True

    def shutdown(self) -> None:
        return None

    def last_error(self):
        return (1, "Success")

    def account_info(self):
        return types.SimpleNamespace(login=1, server="test", trade_mode=0)

    def symbol_info(self, _symbol: str):
        return types.SimpleNamespace(digits=5, point=0.00001)

    def symbol_info_tick(self, _symbol: str):
        return types.SimpleNamespace(ask=1.10000, bid=1.09990)

    def history_deals_get(self, **_kwargs):
        return None

    def positions_get(self, *_args, **_kwargs):
        if not self.opened:
            return []
        return [types.SimpleNamespace(
            ticket=11, identifier=11, symbol="EURUSDm", type=0, volume=0.01,
        )]


@pytest.fixture()
def script(monkeypatch):
    module = _load_script()
    fake = _FakeMT5()
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake)
    monkeypatch.setenv("NIBLIT_CONTROL_API_TOKEN", "o" * 40)
    monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", "s" * 40)
    monkeypatch.setenv("NIBLIT_EXECUTOR_MT5_TERMINAL_PATH", "C:/fake/terminal64.exe")

    from app.trading import mt5_executor_terminal

    monkeypatch.setattr(
        mt5_executor_terminal, "initialize_executor_terminal",
        lambda _mt5: {"identity": "mt5-demo-executor:test"},
    )

    def _post(url: str, _token: str, _body: dict):
        if url.endswith("/approval"):
            return {"approval_id": "apr-1", "binding_digest": "b" * 64}
        if url.endswith("/evidence"):
            return {"action_digest": "d" * 64}
        if url.endswith("/dispatch"):
            fake.opened = True
            return {"dispatched": True, "broker_response": {"order": 11}}
        if url.endswith("/flatten"):
            raise httpx.ConnectError("connection reset by peer")
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(module, "_post", _post)
    return module, fake


def test_close_connect_error_still_reports_still_open(script, capsys) -> None:
    module, _fake = script
    code = module.cycle("EURUSDm", "buy", 0.01, None, "1m")
    out = capsys.readouterr().out
    assert code == 6, out
    assert '"still_open": true' in out
    assert "STILL OPEN" in out
    assert '"ticket": 11' in out
    assert '"symbol": "EURUSDm"' in out
    assert '"volume": 0.01' in out
    assert "Traceback" not in out
