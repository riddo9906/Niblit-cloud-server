from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import security
from app.trading import mode_state
from app.trading.router import router

TOKEN = "test-service-token-0123456789abcdef"


#: Test artefacts stay inside the workspace, not the system temp directory
#: (the host denies access to the per-user pytest temp root).
ARTIFACT_ROOT = Path(r"D:\NiblitAIOS\tmp")


@pytest.fixture()
def state_file(monkeypatch):
    root = ARTIFACT_ROOT / f"governed-mode-{uuid.uuid4().hex}"
    path = root / "runtime-state" / "trading-mode.json"
    monkeypatch.setenv(mode_state.MODE_STATE_ENV, str(path))
    try:
        yield path
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def no_demo_profile(monkeypatch):
    monkeypatch.delenv("NIBLIT_EXNESS_DEMO_PROFILE", raising=False)
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


def _client(*, token: str | None = TOKEN) -> TestClient:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return TestClient(_app(), headers=headers)


def test_missing_state_defaults_to_paper(state_file):
    state = mode_state.read_state()
    assert state["mode"] == "paper"
    assert state["persisted"] is False
    assert mode_state.read_mode() == "paper"


def test_written_mode_is_atomic_and_persisted(state_file):
    record = mode_state.write_mode("demo", actor="operator")
    assert record["mode"] == "demo"
    assert json.loads(state_file.read_text(encoding="utf-8"))["mode"] == "demo"
    assert mode_state.read_state()["persisted"] is True
    assert mode_state.read_mode() == "demo"


def test_corrupt_state_fails_closed_to_paper(state_file):
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text("{not json", encoding="utf-8")
    assert mode_state.read_mode() == "paper"


def test_unknown_mode_is_rejected(state_file):
    with pytest.raises(ValueError):
        mode_state.write_mode("turbo")


def test_get_mode_exposes_capabilities(state_file, no_demo_profile):
    response = _client(token=None).get("/trading/governed/mode")
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "paper"
    assert body["backend_default"] == "paper"
    assert body["dispatched"] is False
    assert body["excluded_position_id"] == "622748453"
    assert body["capabilities"]["paper"]["available"] is True
    assert body["capabilities"]["live"]["available"] is False
    assert body["capabilities"]["demo"]["available"] is False


def test_mode_post_requires_the_service_token(state_file, monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client(token=None).post("/trading/governed/mode", json={"mode": "paper"})
    assert response.status_code in (401, 403)


def test_mode_post_persists_paper_with_the_service_token(state_file, monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client().post("/trading/governed/mode", json={"mode": "paper"})
    assert response.status_code == 200
    assert response.json()["persisted"] is True
    assert mode_state.read_mode() == "paper"


def test_mode_post_refuses_demo_when_the_account_is_unverified(
    state_file, monkeypatch, no_demo_profile
):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client().post("/trading/governed/mode", json={"mode": "demo"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "demo_not_verified"
    assert mode_state.read_mode() == "paper"


def test_live_requires_confirmation_and_stays_unavailable(state_file, monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    client = _client()
    assert client.post("/trading/governed/mode", json={"mode": "live"}).status_code == 400
    response = client.post(
        "/trading/governed/mode", json={"mode": "live", "confirm_live": True}
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "live_execution_unavailable"
    assert mode_state.read_mode() == "paper"


def test_approval_requires_the_service_token(state_file, monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client(token=None).post(
        "/trading/governed/approval",
        json={"environment": "demo", "order_request": {"symbol": "ETHUSDm"}},
    )
    assert response.status_code in (401, 403)


def test_approval_refuses_the_protected_ticket(state_file, monkeypatch, no_demo_profile):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client().post(
        "/trading/governed/approval",
        json={"environment": "demo", "order_request": {"position_id": "622748453"}},
    )
    assert response.status_code == 410
    assert response.json()["detail"]["code"] == "approval_issuance_moved_to_core"


def test_approval_refuses_an_unverified_demo_account(
    state_file, monkeypatch, no_demo_profile
):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client().post(
        "/trading/governed/approval",
        json={"environment": "demo", "order_request": {"symbol": "ETHUSDm"}},
    )
    assert response.status_code == 410
    assert response.json()["detail"]["code"] == "approval_issuance_moved_to_core"


def test_dispatch_without_approval_never_dispatches(state_file, monkeypatch):
    monkeypatch.setenv(security.SERVICE_TOKEN_ENV, TOKEN)
    response = _client().post(
        "/trading/governed/dispatch",
        json={"environment": "demo", "approval_id": "apr_missing", "trace_id": "trace-missing",
              "order_request": {"symbol": "ETHUSDm"}},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "core_executor_service_token_unconfigured"
