"""Route-level tests for the observer-backed market routes.

No terminal is touched: ``read_bars`` is replaced with shaped bars. The tests
prove the 200 shape, the 503 near-match list, the stale-cache answer, and the
derived market state (with nulls where the source gives nothing).
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app import security
from app.config import reset_config
from app.main import create_app
from app.trading import mt5_observer_bars as bars

TOKEN = "k" * 48


QUOTE = {"spread_points": 20, "point": 0.1, "digits": 1, "spread_price": 2.0}


def _ohlcv(count: int, *, step: float = 0.001) -> list[tuple[float, float, float, float, float, float]]:
    start = int(time.time()) // 3600 * 3600 - count * 3600
    rows = []
    price = 1.1000
    for index in range(count):
        open_ = price
        close = price + step
        rows.append((
            float(start + index * 3600),
            open_,
            close + 0.0004,
            open_ - 0.0004,
            close,
            100.0 + index,
        ))
        price = close
    return rows


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    monkeypatch.delenv("LLAMA_CPP_SERVER_URL", raising=False)
    reset_config()
    bars.clear_cache()
    app = create_app()
    yield TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})
    bars.clear_cache()
    reset_config()


def test_snapshot_returns_shaped_bars(client, monkeypatch):
    monkeypatch.setattr(
        bars, "read_bars_and_quote", lambda symbol, timeframe, count: (_ohlcv(25), None)
    )
    response = client.get("/trading/market/snapshot?symbol=EURUSD&timeframe=1h&bars=25")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["symbol"] == "EURUSD"
    assert body["timeframe"] == "1h"
    assert body["stale"] is False
    assert len(body["bars"]) == 25
    assert set(body["bars"][0]) == {"timestamp", "open", "high", "low", "close", "volume"}
    assert body["bars"][-1]["close"] == body["latest_price"]


def test_symbol_unavailable_carries_near_matches(client, monkeypatch):
    def _raise(symbol, timeframe, count):
        raise bars.ObserverBarsError(
            "symbol_unavailable", symbol, ["EURUSD", "EURUSD.x", "EURUSDT"]
        )

    monkeypatch.setattr(bars, "read_bars_and_quote", _raise)
    response = client.get("/trading/market/snapshot?symbol=EURUSDm&timeframe=1h&bars=3")
    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "symbol_unavailable"
    assert detail["near_matches"] == ["EURUSD", "EURUSD.x", "EURUSDT"]


def test_busy_terminal_serves_stale_cache(client, monkeypatch):
    monkeypatch.setattr(
        bars, "read_bars_and_quote", lambda symbol, timeframe, count: (_ohlcv(5), None)
    )
    first = client.get("/trading/market/snapshot?symbol=EURUSD&timeframe=1h&bars=5")
    assert first.status_code == 200
    assert first.json()["stale"] is False

    # Hold the terminal, then ask for a refresh: no queue, cached bars instead.
    assert bars._read_lock.acquire(blocking=False)
    try:
        second = client.get(
            "/trading/market/snapshot?symbol=EURUSD&timeframe=1h&bars=5&refresh=true"
        )
    finally:
        bars._read_lock.release()
    assert second.status_code == 200, second.text
    assert second.json()["stale"] is True
    assert len(second.json()["bars"]) == 5


def test_busy_terminal_without_cache_is_503(client):
    assert bars._read_lock.acquire(blocking=False)
    try:
        response = client.get("/trading/market/snapshot?symbol=USDJPY&timeframe=1h&bars=5")
    finally:
        bars._read_lock.release()
    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "observer_terminal_busy"


def test_state_route_derives_values_and_keeps_spread_null(client, monkeypatch):
    monkeypatch.setattr(
        bars, "read_bars_and_quote", lambda symbol, timeframe, count: (_ohlcv(30), None)
    )
    response = client.get("/trading/market/state?symbol=EURUSD&timeframe=1h")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["symbol"] == "EURUSD"
    assert body["bar_count"] == 30
    assert body["last_close"] == pytest.approx(1.1000 + 30 * 0.001)
    assert body["atr"] is not None and body["atr"] > 0
    assert body["spread"] is None
    assert body["spread_points"] is None
    assert body["volatility"] in {"low", "medium", "high"}
    assert body["stale"] is False


def test_state_and_snapshot_report_the_symbol_spread(client, monkeypatch):
    monkeypatch.setattr(
        bars, "read_bars_and_quote", lambda symbol, timeframe, count: (_ohlcv(30), QUOTE)
    )
    state = client.get("/trading/market/state?symbol=US500&timeframe=1h")
    assert state.status_code == 200, state.text
    state_body = state.json()
    assert state_body["spread"] == pytest.approx(2.0)
    assert state_body["spread_points"] == 20
    assert state_body["point"] == 0.1
    assert state_body["digits"] == 1

    snapshot = client.get("/trading/market/snapshot?symbol=US500&timeframe=1h&bars=5")
    assert snapshot.status_code == 200, snapshot.text
    snap_body = snapshot.json()
    assert snap_body["spread"] == pytest.approx(2.0)
    assert snap_body["spread_points"] == 20
    assert snap_body["point"] == 0.1
    assert snap_body["digits"] == 1
