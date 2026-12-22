"""R16.2 Stage II-B — permit lifecycle regression tests.

The lifecycle contract these tests pin down:

* a permit is content-addressed, single-use, scope-bound and expires after 30 s;
* *validation* of a redemption does not consume the permit, so a submission that
  fails its own checks (quote, protection levels, stop mismatch) does not burn it;
* *consumption* is atomic, happens exactly once under the registry lock, and
  happens before any order is committed, so a burned permit always corresponds to
  an accepted order;
* a permit refused at issue time keeps its risk reason, and a later submit of that
  id reports it instead of ``permit_not_issued``;
* a restart has no permits at all (fail-closed), and a replay is refused.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.execution.local_simulator import reset_local_simulator
from app.main import create_app
from app.trading import auth
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import (
    PERMIT_TTL_SECONDS,
    CostInputs,
    PreTradeError,
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
    get_pretrade_risk_engine,
    reset_pretrade_risk_engine,
)

TOKEN = "p" * 48
HEADERS = {"Authorization": "Bearer " + TOKEN}
NOW = 1_800_000_000.0
HOUR = int((NOW % 86400) // 3600)


def make_request(*, stop_loss: float = 1.08600, volume: float = 0.02, **overrides):
    spec = InstrumentSpec(
        symbol="EURUSDm",
        base_currency="EUR",
        quote_currency="USD",
        margin_currency="USD",
        contract_size=100_000.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        tick_size=0.00001,
        tick_value=1.0,
        digits=5,
        point=0.00001,
        trade_mode=4,
        trade_calc_mode=0,
        stops_level_points=0,
        observed_at=NOW,
        source="test:broker_evidence",
        account_identity="486129611",
        broker="Exness Technologies Ltd",
        server="Exness-MT5Trial10",
    )
    defaults = dict(
        symbol="EURUSDm",
        side="long",
        volume=volume,
        entry_price=1.08700,
        stop_loss=stop_loss,
        instrument=spec,
        account_currency="USD",
        account_equity=10_000.0,
        balance=10_000.0,
        day_start_equity=10_000.0,
        peak_equity=10_000.0,
        bid=1.08692,
        ask=1.08700,
        point=0.00001,
        quote_observed_at=NOW,
        quote_source="test:broker_quote",
        session_hour_utc=HOUR,
        limits=RiskLimits(permit_ttl_seconds=PERMIT_TTL_SECONDS),
        costs=CostInputs(),
    )
    defaults.update(overrides)
    return PreTradeRequest(**defaults)


def issued(engine: PreTradeRiskEngine, **kwargs):
    request = make_request(**kwargs)
    permit = engine.issue(request, now=NOW)
    assert permit.permitted is True, permit.reason
    return permit


class TestPermitTtl:
    def test_ttl_is_the_documented_thirty_seconds(self):
        permit = issued(PreTradeRiskEngine())
        assert permit.expires_at - permit.issued_at == pytest.approx(30.0)

    def test_expired_permit_keeps_a_specific_reason(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        with pytest.raises(PreTradeError) as caught:
            engine.validate_redemption(
                permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW + 31.0
            )
        assert caught.value.code == "permit_expired"
        with pytest.raises(PreTradeError):
            engine.consume(
                permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW + 31.0
            )

    def test_unexpired_permit_is_valid_at_the_boundary(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        engine.validate_redemption(
            permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW + 29.0
        )


class TestRedemptionIsAtomic:
    def test_validation_alone_does_not_consume(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        engine.validate_redemption(
            permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW
        )
        assert engine.lookup(permit.permit_id).consumed_at is None
        engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
        assert engine.lookup(permit.permit_id).consumed_at is not None

    def test_replay_is_refused(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
        with pytest.raises(PreTradeError) as caught:
            engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
        assert caught.value.code == "permit_already_consumed"

    def test_scope_and_volume_are_bound(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        with pytest.raises(PreTradeError) as caught:
            engine.consume(permit.permit_id, symbol="GBPUSDm", side="long", volume=0.02, now=NOW)
        assert caught.value.code == "permit_scope_mismatch"
        with pytest.raises(PreTradeError) as caught:
            engine.consume(permit.permit_id, symbol="EURUSDm", side="short", volume=0.02, now=NOW)
        assert caught.value.code == "permit_scope_mismatch"
        with pytest.raises(PreTradeError) as caught:
            engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.03, now=NOW)
        assert caught.value.code == "permit_volume_mismatch"
        assert engine.lookup(permit.permit_id).consumed_at is None

    def test_six_concurrent_redemptions_yield_one_consumer(self):
        engine = PreTradeRiskEngine()
        permit = issued(engine)
        outcomes: list[str] = []
        barrier = threading.Barrier(6)

        def attempt() -> None:
            barrier.wait()
            try:
                engine.consume(
                    permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW
                )
                outcomes.append("accepted")
            except PreTradeError as exc:
                outcomes.append(exc.code)

        threads = [threading.Thread(target=attempt) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert outcomes.count("accepted") == 1
        assert outcomes.count("permit_already_consumed") == 5


class TestRefusalsStayDiagnostic:
    def test_refused_permit_reports_its_risk_reason(self):
        engine = PreTradeRiskEngine()
        request = make_request(stop_loss=0.98700)  # 1 % risk far above the budget
        permit = engine.issue(request, now=NOW)
        assert permit.permitted is False
        assert permit.reason == "risk_budget_exceeded"
        with pytest.raises(PreTradeError) as caught:
            engine.validate_redemption(
                permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW
            )
        assert caught.value.code == "permit_not_permitted"
        assert caught.value.detail == "risk_budget_exceeded"

    def test_a_refused_permit_cannot_be_consumed(self):
        engine = PreTradeRiskEngine()
        permit = engine.issue(make_request(stop_loss=0.98700), now=NOW)
        with pytest.raises(PreTradeError):
            engine.consume(permit.permit_id, symbol="EURUSDm", side="long", volume=0.02, now=NOW)

    def test_unknown_permit_is_still_not_issued(self):
        engine = PreTradeRiskEngine()
        with pytest.raises(PreTradeError) as caught:
            engine.consume("permit-" + "0" * 24, symbol="EURUSDm", side="long", volume=0.02, now=NOW)
        assert caught.value.code == "permit_not_issued"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(auth.TRADING_TOKEN_ENV, TOKEN)
    reset_local_simulator()
    reset_pretrade_risk_engine()
    yield TestClient(create_app())
    reset_local_simulator()
    reset_pretrade_risk_engine()


def quote(client):
    response = client.post(
        "/trading/sim/quote",
        headers=HEADERS,
        json={"symbol": "EURUSDm", "bid": 1.08692, "ask": 1.08700},
    )
    assert response.status_code == 200


def pretrade(client, stop_loss=1.08600):
    return client.post(
        "/trading/sim/pretrade",
        headers=HEADERS,
        json={"symbol": "EURUSDm", "side": "long", "volume": 0.02, "stop_loss": stop_loss,
              "volatility_atr_price": 0.00018, "volatility_measure": "atr14_5m",
              "volatility_source": "test_bars", "volatility_observed_at": time.time()},
    ).json()["permit"]


def submit(client, permit_id, *, idempotency_key="lifecycle-0001", take_profit=1.08800,
           stop_loss=1.08600, volume=0.02):
    return client.post(
        "/trading/sim/order",
        headers=HEADERS,
        json={
            "permit_id": permit_id,
            "idempotency_key": idempotency_key,
            "symbol": "EURUSDm",
            "side": "long",
            "volume": volume,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
        },
    )


class TestHttpLifecycle:
    def test_rejected_submission_does_not_burn_the_permit(self, client):
        quote(client)
        permit = pretrade(client)
        # A long target below entry is refused by the simulator, not the permit.
        refused = submit(client, permit["permit_id"], take_profit=1.08000)
        assert refused.status_code == 409
        assert "invalid_protection_levels" in refused.json()["detail"]
        # The same permit still works for the intended, valid submission.
        accepted = submit(client, permit["permit_id"])
        assert accepted.status_code == 200
        assert accepted.json()["order"]["status"] == "filled"

    def test_refused_pretrade_names_the_risk_reason_on_submit(self, client):
        quote(client)
        permit = pretrade(client, stop_loss=0.98700)
        assert permit["permitted"] is False
        response = submit(client, permit["permit_id"])
        assert response.status_code == 409
        detail = response.json()["detail"]
        assert "permit_not_permitted" in detail
        assert "risk_budget_exceeded" in detail

    def test_replay_after_acceptance_creates_no_second_position(self, client):
        quote(client)
        permit = pretrade(client)
        first = submit(client, permit["permit_id"], idempotency_key="lifecycle-a")
        assert first.status_code == 200
        second = submit(client, permit["permit_id"], idempotency_key="lifecycle-b")
        assert second.status_code == 409
        assert "permit_already_consumed" in second.json()["detail"]
        status = client.get("/trading/sim/status", headers=HEADERS).json()
        assert status["account"]["open_positions"] == 1

    def test_expired_permit_is_refused_over_http(self, client):
        quote(client)
        engine = get_pretrade_risk_engine()
        permit = engine.issue(make_request(), now=time.time() - PERMIT_TTL_SECONDS - 2)
        assert permit.permitted is True
        response = submit(client, permit.permit_id)
        assert response.status_code == 409
        assert "permit_expired" in response.json()["detail"]

    def test_restart_invalidates_issued_permits(self, client):
        quote(client)
        permit = pretrade(client)
        # A process restart recreates both the registry and the simulator that
        # holds it; neither the permit nor the simulated position survives it.
        reset_local_simulator()
        reset_pretrade_risk_engine()
        response = submit(client, permit["permit_id"])
        assert response.status_code == 409
        assert "permit_not_issued" in response.json()["detail"]
