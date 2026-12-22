"""Volatility cap in the pre-trade risk engine and the simulation API."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.execution.local_simulator import reset_local_simulator
from app.main import create_app
from app.trading import auth
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import (
    REASON_ENGINE_ERROR,
    REASON_PERMITTED,
    REASON_VOLATILITY_HIGH,
    REASON_VOLATILITY_MISSING,
    REASON_VOLATILITY_STALE,
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
    VolatilityInput,
    reset_pretrade_risk_engine,
)

NOW = 1_800_000_000.0
HOUR = int((NOW % 86400) // 3600)
TOKEN = "s" * 48
HEADERS = {"Authorization": "Bearer " + TOKEN}


def make_spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="EURUSDm", base_currency="EUR", quote_currency="USD",
        margin_currency="USD", contract_size=100_000.0, volume_min=0.01,
        volume_max=100.0, volume_step=0.01, tick_size=0.00001, tick_value=1.0,
        digits=5, point=0.00001, trade_mode=4, trade_calc_mode=0,
        stops_level_points=0, observed_at=NOW, source="test:broker_evidence",
        account_identity="486129611", broker="Exness Technologies Ltd",
        server="Exness-MT5Trial10",
    )


def make_request(**overrides) -> PreTradeRequest:
    defaults = dict(
        symbol="EURUSDm", side="long", volume=0.02, entry_price=1.08700,
        stop_loss=1.08600, instrument=make_spec(), account_currency="USD",
        account_equity=10_000.0, balance=10_000.0, day_start_equity=10_000.0,
        peak_equity=10_000.0, bid=1.08692, ask=1.08700, point=0.00001,
        quote_observed_at=NOW, quote_source="test:broker_quote",
        session_hour_utc=HOUR, session_weekday=4, trading_day_open=True,
        limits=RiskLimits(max_volatility_points=40.0),
        volatility=VolatilityInput(value_price=0.00018, measure="atr14_5m",
                                   source="test:closed_bars", observed_at=NOW),
    )
    defaults.update(overrides)
    return PreTradeRequest(**defaults)


@pytest.fixture
def engine() -> PreTradeRiskEngine:
    return PreTradeRiskEngine()


def test_volatility_under_the_cap_is_permitted(engine):
    permit = engine.evaluate(make_request(), now=NOW)
    assert permit.permitted is True
    assert permit.reason == REASON_PERMITTED
    body = permit.to_dict()
    assert body["volatility_points"] == pytest.approx(18.0)
    assert body["volatility_measure"] == "atr14_5m"
    assert body["volatility_source"] == "test:closed_bars"
    checks = {c["name"]: c for c in body["permits"]}
    assert checks["volatility_observable"]["passed"] is True
    assert checks["volatility_fresh"]["passed"] is True
    assert checks["volatility_limit"]["passed"] is True


def test_volatility_over_the_cap_is_refused(engine):
    request = make_request(volatility=VolatilityInput(
        value_price=0.00045, measure="atr14_5m", source="test:closed_bars", observed_at=NOW))
    permit = engine.evaluate(request, now=NOW)
    assert permit.permitted is False
    assert permit.reason == REASON_VOLATILITY_HIGH
    body = permit.to_dict()
    assert body["volatility_points"] == pytest.approx(45.0)
    checks = {c["name"]: c for c in body["permits"]}
    assert checks["volatility_limit"]["passed"] is False
    assert "45.0pt" in checks["volatility_limit"]["detail"]
    assert "40.0pt" in checks["volatility_limit"]["detail"]


def test_missing_or_unsourced_volatility_is_refused(engine):
    assert engine.evaluate(make_request(volatility=None), now=NOW).reason == REASON_VOLATILITY_MISSING
    no_source = VolatilityInput(value_price=0.00018, source="", observed_at=NOW)
    assert engine.evaluate(make_request(volatility=no_source), now=NOW).reason == REASON_VOLATILITY_MISSING
    no_value = VolatilityInput(value_price=None, source="test:closed_bars", observed_at=NOW)
    assert engine.evaluate(make_request(volatility=no_value), now=NOW).reason == REASON_VOLATILITY_MISSING


def test_stale_volatility_is_refused(engine):
    stale = VolatilityInput(value_price=0.00018, source="test:closed_bars",
                            observed_at=NOW - 3600.0)
    permit = engine.evaluate(make_request(volatility=stale), now=NOW)
    assert permit.permitted is False
    assert permit.reason == REASON_VOLATILITY_STALE
    checks = {c["name"]: c for c in permit.to_dict()["permits"]}
    assert checks["volatility_fresh"]["passed"] is False


def test_no_cap_keeps_previous_behaviour(engine):
    request = make_request(limits=RiskLimits(), volatility=None)
    permit = engine.evaluate(request, now=NOW)
    assert permit.permitted is True
    assert permit.volatility_points is None


def test_invalid_cap_is_rejected(engine):
    request = make_request(limits=RiskLimits(max_volatility_points=0.0))
    permit = engine.evaluate(request, now=NOW)
    assert permit.permitted is False
    assert permit.reason == REASON_ENGINE_ERROR


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(auth.TRADING_TOKEN_ENV, TOKEN)
    monkeypatch.delenv("NIBLIT_SIM_MAX_VOLATILITY_POINTS", raising=False)
    reset_local_simulator()
    reset_pretrade_risk_engine()
    yield TestClient(create_app())
    reset_local_simulator()
    reset_pretrade_risk_engine()


def enter_body(**overrides):
    body = {
        "symbol": "EURUSDm", "side": "long", "volume": 0.02,
        "stop_loss": 1.08600, "take_profit": 1.08800,
        "bid": 1.08692, "ask": 1.08700,
        "idempotency_key": "vol-enter-0001",
        "volatility_atr_price": 0.00015, "volatility_measure": "atr14_5m",
        "volatility_source": "test_bars", "volatility_observed_at": time.time(),
    }
    body.update(overrides)
    return body


def test_enter_permits_volatility_under_the_default_cap(client):
    body = client.post("/trading/sim/enter", headers=HEADERS, json=enter_body()).json()
    assert body["permit"]["permitted"] is True
    assert body["position"]["status"] == "open"
    assert body["permit"]["volatility_points"] == pytest.approx(15.0)
    assert body["permit"]["volatility_measure"] == "atr14_5m"
    assert body["permit"]["volatility_source"] == "test_bars"


def test_enter_refuses_volatility_over_the_default_cap(client):
    body = client.post("/trading/sim/enter", headers=HEADERS,
                       json=enter_body(volatility_atr_price=0.00045)).json()
    assert body["permit"]["permitted"] is False
    assert body["order"] is None
    assert body["position"] is None
    assert "volatility_limit_exceeded" in body["permit"]["detail"]


def test_enter_refuses_missing_volatility(client):
    body = {k: v for k, v in enter_body().items()
            if not k.startswith("volatility_")}
    result = client.post("/trading/sim/enter", headers=HEADERS, json=body).json()
    assert result["permit"]["permitted"] is False
    assert "volatility_not_observable" in result["permit"]["detail"]


def test_enter_refuses_stale_volatility(client):
    body = client.post("/trading/sim/enter", headers=HEADERS,
                       json=enter_body(volatility_observed_at=time.time() - 3600)).json()
    assert body["permit"]["permitted"] is False
    assert "stale_volatility" in body["permit"]["detail"]


def test_env_overrides_the_volatility_cap(client, monkeypatch):
    monkeypatch.setenv("NIBLIT_SIM_MAX_VOLATILITY_POINTS", "12")
    body = client.post("/trading/sim/enter", headers=HEADERS, json=enter_body()).json()
    assert body["permit"]["permitted"] is False
    assert "volatility_limit_exceeded" in body["permit"]["detail"]
    status = client.get("/trading/sim/status", headers=HEADERS).json()
    assert status["volatility_cap_points"] == pytest.approx(12.0)


def test_cycle_also_enforces_the_volatility_cap(client):
    cycle = {
        "symbol": "EURUSDm", "side": "long", "volume": 0.02,
        "stop_loss": 1.08600, "take_profit": 1.08800,
        "entry_bid": 1.08692, "entry_ask": 1.08700,
        "exit_bid": 1.08810, "exit_ask": 1.08820, "outcome": "target",
        "idempotency_key": "vol-cycle-0001",
        "volatility_atr_price": 0.00050, "volatility_measure": "atr14_5m",
        "volatility_source": "test_bars", "volatility_observed_at": time.time(),
    }
    body = client.post("/trading/sim/cycle", headers=HEADERS, json=cycle).json()
    assert body["permit"]["permitted"] is False
    assert body["order"] is None
    assert "volatility_limit_exceeded" in body["permit"]["detail"]
