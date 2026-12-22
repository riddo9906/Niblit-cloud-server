"""Client Portal authenticated, read-only Android/mobile gateway."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app import mobile_gateway as mobile
from app import portal_mobile_auth, market_advisory

client = TestClient(mobile.app)


def test_unauthed_calls_have_no_trading_or_inference_access(monkeypatch):
    def auth_required(header):
        raise HTTPException(401,"Client Portal sign-in required")
    monkeypatch.setattr(portal_mobile_auth,"portal_session",auth_required)
    assert client.get("/mobile/models").status_code==401
    assert client.get("/mobile/me").status_code==401
    assert client.get("/mobile/observations").status_code==401
    assert client.post("/mobile/advisory",json={
        "adapter":"mt5","symbol":"BTCUSDm","model":"qwen2.5-coder-14b"}).status_code==401
    assert client.post("/mobile/orders",json={"side":"buy"}).status_code==404


def test_approved_portal_identity_controls_model_selection(monkeypatch):
    monkeypatch.setattr(portal_mobile_auth,"portal_session",lambda token: {
        "name":"approved_client","role":"viewer","account_id":"a"*32,"tier":"community"
    } if token=="Bearer permitted" else (_ for _ in ()).throw(HTTPException(401,"sign in")))
    monkeypatch.setattr(mobile,"is_model_up",lambda port:port==8967)
    h={"Authorization":"Bearer permitted"}
    assert client.get("/mobile/me",headers=h).json()["account_id"]=="a"*32
    models=client.get("/mobile/models",headers=h)
    assert models.status_code==200
    assert [x["id"] for x in models.json()["data"]]==["qwen2.5-coder-14b"]
    assert client.get("/mobile/models",headers={"Authorization":"Bearer revoked"}).status_code==401


def test_mobile_registration_and_login_reuse_portal(monkeypatch):
    monkeypatch.setattr(portal_mobile_auth,"portal_signup",lambda name,password,ack:{
        "status":"pending_approval","message":"Awaiting administrator approval"})
    monkeypatch.setattr(portal_mobile_auth,"portal_login",lambda name,password:{
        "session_token":"portal-session-not-a-static-gateway-key",
        "username":name,"session_source":"niblit_client_portal","expires_in":28800})
    body={"username":"new_viewer","password":"unique-strong-pass-123"}
    assert client.post("/mobile/signup",json=body).status_code==422
    assert client.post("/mobile/signup",json={**body,
        "shared_workspace_acknowledged":False}).status_code==422
    assert client.post("/mobile/signup",json={**body,
        "shared_workspace_acknowledged":True}).status_code==202
    result=client.post("/mobile/login",json=body)
    assert result.status_code==200
    assert result.json()["session_source"]=="niblit_client_portal"
    assert client.post("/mobile/signup",json={"username":"invalid/name",
        "password":"unique-strong-pass-123"}).status_code==422


def test_advisory_only_uses_niblit_observed_evidence():
    observers=[
        {"adapter":"mt5","symbol":"BTCUSDm","running":True,
         "assessment":{"side":"sell","rsi14":35,"mean20":59000,
             "secret":"should-not-leak","strategies":[{"strategy":"trend_v1",
             "side":"sell","reason":"downtrend"}]}},
        {"adapter":"freqtrade","symbol":"SOL/USDT:USDT",
         "assessment":{"side":"buy","rsi14":62}}
    ]
    evidence=market_advisory.extract_instrument(observers,"mt5","BTCUSDm")
    assert evidence["assessment"]["side"]=="sell"
    assert evidence["assessment"]["rsi14"]==35
    assert "secret" not in str(evidence)
    request=market_advisory.model_request(evidence,"qwen2.5-coder-14b")
    assert request["model"]=="qwen2.5-coder-14b"
    assert "Never invent" in request["messages"][0]["content"]
    assert "order_send" not in str(request)
    with pytest.raises(HTTPException) as error:
        market_advisory.extract_instrument(observers,"mt5","fake-symbol")
    assert error.value.status_code==404


def test_login_cannot_expose_broker_mutation_endpoint():
    available_paths={route.path for route in mobile.app.routes}
    assert not any("/orders" in path or "/close" in path or "/execute" in path
                   for path in available_paths)
    assert "/mobile/advisory" in available_paths
    assert "/mobile/login" in available_paths
    assert "/mobile/signup" in available_paths


def test_mobile_preview_page_has_60fps_touch_live_view_and_no_bypass_buttons():
    page = client.get("/mobile/")
    assert page.status_code == 200
    html = page.text
    assert 'value="60" selected' in html
    assert "60 FPS" in html and "30 FPS" in html and "15 FPS" in html
    assert "touch-action:none" in html
    assert "desktopUnlock" not in html
    assert "desktopStop" not in html
    assert "Emergency Stop" not in html
    assert "Unlock L2" not in html

    script = client.get("/mobile-v2.js")
    assert script.status_code == 200
    js = script.text
    assert "/mobile/desktop/live/stream" in js
    assert "/mobile/desktop/lease" in js
    assert "/mobile/desktop/control" in js
    assert "operation: \"acquire\"" in js
    assert "reason: \"disconnect\"" in js
    assert "input.drag" in js and "input.scroll" in js and "input.right_click" in js
    assert "input.hotkey" in js and "input.type" in js
    assert "security.set_level" not in js
    assert "security.emergency_stop" not in js
    assert "/mobile/desktop/frame" not in js


def test_private_apk_download_is_fixed_file_and_does_not_grant_access(monkeypatch, tmp_path):
    apk = tmp_path / "niblit-ai-v0.2.1-debug.apk"
    apk.write_bytes(b"fixture-apk-for-route-test")
    monkeypatch.setattr(mobile, "MOBILE_APK", apk)
    response = client.get("/mobile/apk")
    assert response.status_code == 200
    assert response.content == b"fixture-apk-for-route-test"
    assert response.headers["cache-control"] == "no-store"
    assert "attachment" in response.headers["content-disposition"]
    assert client.post("/mobile/orders", json={"side": "buy"}).status_code == 404
    apk.unlink()
    assert client.get("/mobile/apk").status_code == 503
