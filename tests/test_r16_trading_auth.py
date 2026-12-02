"""R16 Phase 1 — the trading control plane requires an authenticated service token.

The boundary is the tiered model in ``app.security``: observation routes admit
a loopback caller or a service token, control-plane routes always require the
token, and every refusal is an RFC 9457 ``application/problem+json`` document
whose ``code`` is the stable discriminator.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import security
from app.config import reset_config
from app.main import create_app

TOKEN = "k" * 48
ENV = security.SERVICE_TOKEN_ENV
LEGACY_ENV = "NIBLIT_TRADING_API_TOKEN"


@pytest.fixture(autouse=True)
def _clean_tokens(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(LEGACY_ENV, raising=False)
    reset_config()
    yield
    reset_config()


def _app(monkeypatch, token: str | None = None):
    """Build the app *after* the token state is in place."""
    if token is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, token)
    reset_config()
    return create_app()


def _client(app, token=TOKEN, scheme="Bearer") -> TestClient:
    return TestClient(app, headers={"Authorization": f"{scheme} {token}"})


def _problem(response) -> dict:
    assert response.headers["content-type"].startswith("application/problem+json")
    return response.json()


def test_no_configured_token_disables_control_routes(monkeypatch):
    app = _app(monkeypatch)
    response = TestClient(app).post("/trading/pipeline/pause")
    assert response.status_code == 503
    body = _problem(response)
    assert body["code"] == "service_auth_unconfigured"
    assert ENV in body["detail"]


def test_short_configured_token_is_refused(monkeypatch):
    app = _app(monkeypatch, "too-short")
    response = TestClient(app).post("/trading/pipeline/pause")
    assert response.status_code == 503
    assert _problem(response)["code"] == "service_auth_misconfigured"


def test_missing_authorization_header_is_rejected(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    response = TestClient(app).post("/trading/pipeline/pause")
    assert response.status_code == 401
    assert _problem(response)["code"] == "service_auth_required"
    assert response.headers["www-authenticate"].startswith("Bearer")


def test_wrong_scheme_is_rejected(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    assert _client(app, scheme="Basic").post("/trading/pipeline/pause").status_code == 401


def test_wrong_token_is_rejected(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    assert _client(app, token="x" * len(TOKEN)).post("/trading/pipeline/pause").status_code == 401


def test_token_of_different_length_is_rejected(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    assert _client(app, token=TOKEN[:-1]).post("/trading/pipeline/pause").status_code == 401


def test_valid_token_is_accepted(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    client = _client(app)
    assert client.post("/trading/pipeline/pause").status_code == 200
    assert client.post("/trading/pipeline/resume").status_code == 200


def test_valid_token_accepts_case_insensitive_scheme(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    assert _client(app, scheme="bearer").post("/trading/pipeline/pause").status_code == 200


def test_legacy_operator_token_still_authenticates(monkeypatch):
    """An upgrade must not lock an operator out of the secret they already have."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv(LEGACY_ENV, TOKEN)
    reset_config()
    app = create_app()
    assert _client(app).post("/trading/pipeline/pause").status_code == 200


def test_read_routes_stay_open_to_a_loopback_caller(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    # The desktop and Core observe state from this machine; observation is not
    # execution authority, so it does not require the service token.
    assert TestClient(app).get("/trading/health").status_code == 200


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/trading/trade/proposal?symbol=BTC/USDT&timeframe=1h", None),
        ("post", "/trading/trade/validate", {"symbol": "BTC/USDT", "side": "long"}),
        ("post", "/trading/trade/execute", {"core_confirmation": {"ticket": "a" * 32}}),
        ("post", "/trading/pipeline/pause", None),
        ("post", "/trading/pipeline/resume", None),
    ],
)
def test_mutating_routes_reject_unauthorized_callers(monkeypatch, method, path, body):
    app = _app(monkeypatch, TOKEN)
    client = TestClient(app)
    response = (
        getattr(client, method)(path)
        if body is None
        else getattr(client, method)(path, json=body)
    )
    assert response.status_code == 401
    # The execution/ticket boundary must not be reached at all.
    assert "execution_authorized" not in response.json()


def test_unauthorized_execute_does_not_reach_ticket_handler(monkeypatch):
    app = _app(monkeypatch, TOKEN)
    response = TestClient(app).post(
        "/trading/trade/execute", json={"core_confirmation": {"ticket": "a" * 32}}
    )
    assert response.status_code == 401
    assert _problem(response)["code"] == "service_auth_required"


def test_unauthorized_pause_leaves_pipeline_running(monkeypatch):
    from app.trading.pipeline import get_trading_pipeline

    app = _app(monkeypatch, TOKEN)
    pipeline = get_trading_pipeline()
    pipeline.resume()

    assert TestClient(app).post("/trading/pipeline/pause").status_code == 401
    assert pipeline.is_paused is False


def test_no_default_token_is_baked_in():
    assert security.SERVICE_TOKEN_ENV == ENV
    with open(security.__file__, encoding="utf-8") as handle:
        text = handle.read()
    # The boundary must not ship a literal fallback credential.
    assert "NIBLIT_TRADING_API_TOKEN=" not in text
    assert "default_token" not in text.lower()
