from datetime import datetime, timedelta, timezone

import pytest

from app.trading.governed_workflows import (
    ActionScope,
    GovernedWorkflowEngine,
    PROTECTED_POSITION_ID,
    build_restart_plan_manifest,
)


def test_external_token_and_restart_and_mcp_diagnosis():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)

    # Missing token detected without exposing secret values
    tok_apr = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:mcp_gateway",
        environment="infra",
        approver="operator",
        now=now,
    )
    missing = engine.provision_external_token(
        actor="freebuff",
        approval_id=tok_apr.approval_id,
        service_identity="mcp_gateway",
        token_present_fn=lambda _: False,
        now=now,
    )
    assert missing["provisioned"] is False
    assert missing["receipt"]["result"] == "missing_external_token"
    assert "secret" not in missing["receipt"]["actor"]

    # Restart rejected when a fresh PID snapshot differs from the approved plan
    observed = {
        "niblit-core": {"port": 8801, "pid": 18468},
        "niblit-mcp-gateway": {"port": 8794, "pid": 4404},
    }
    plan = build_restart_plan_manifest(observed_services=observed, change_id="chg-01")
    plan["execution_authorized"] = True
    plan["restart_allowed"] = True
    rst_apr = engine.issue_approval(
        action=ActionScope.SERVICE_RESTART,
        scope="service_restart",
        environment="infra",
        approver="operator",
        binding=plan,
        now=now,
    )
    mismatch = engine.execute_service_restart(
        actor="freebuff",
        approval_id=rst_apr.approval_id,
        approved_plan=plan,
        actual_services={"niblit-core": 18468},
        actual_service_ports={"niblit-core": 8801},
        restart_fn=lambda _: True,
        now=now,
    )
    assert mismatch["restarted"] is False
    assert mismatch["receipt"]["result"] == "rejected_service_state_mismatch"

    # Local health independent from external CONNECTION_CLOSED diagnosis
    mcp_apr = engine.issue_approval(
        action=ActionScope.MCP_EXTERNAL_VERIFY,
        scope="mcp_connectivity",
        environment="infra",
        approver="operator",
        now=now,
    )
    probe = engine.verify_mcp_connectivity(
        actor="freebuff",
        approval_id=mcp_apr.approval_id,
        local_health_fn=lambda: {"8801": True, "8794": True},
        external_probe_fn=lambda: {"ok": False, "error": "CONNECTION_CLOSED"},
        now=now,
    )
    assert probe["local_health"] == {"8801": True, "8794": True}
    assert probe["external_ok"] is False
    assert probe["auto_restarted"] is False
    assert probe["diagnosis"]["category"] == "tunnel_or_origin_connection_closed"


def test_demo_and_live_order_dispatch_separation_and_timeout_reconcile():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)
    order = {"symbol": "ETHUSDm", "side": "BUY", "volume": 0.01, "request_id": "req-1"}

    # Demo dispatch rejected without demo approval
    no_apr = engine.execute_order_dispatch(
        actor="strategy",
        environment="demo",
        approval_id=None,
        order_request=order,
        precheck_fn=lambda _: True,
        dispatch_fn=lambda _: {"retcode": 10009},
        reconcile_fn=lambda _: {"executed": False},
        now=now,
    )
    assert no_apr["dispatched"] is False
    assert no_apr["backend_default"] == "paper"
    assert no_apr["excluded_position_id"] == PROTECTED_POSITION_ID

    # Demo approval cannot authorize live dispatch
    demo_apr = engine.issue_approval(
        action=ActionScope.TRADING_DEMO_DISPATCH,
        scope="Demo order dispatch",
        environment="demo",
        approver="operator",
        binding=order,
        now=now,
    )
    cross_env = engine.execute_order_dispatch(
        actor="strategy",
        environment="live",
        approval_id=demo_apr.approval_id,
        order_request=order,
        precheck_fn=lambda _: True,
        dispatch_fn=lambda _: {"retcode": 10009},
        reconcile_fn=lambda _: {"executed": False},
        now=now,
    )
    assert cross_env["dispatched"] is False

    # Protected position 622748453 always rejected
    prot_res = engine.execute_order_dispatch(
        actor="strategy",
        environment="live",
        approval_id=demo_apr.approval_id,
        order_request={"position_id": PROTECTED_POSITION_ID, "symbol": "XAUUSDm"},
        precheck_fn=lambda _: True,
        dispatch_fn=lambda _: {"retcode": 10009},
        reconcile_fn=lambda _: {"executed": False},
        now=now,
    )
    assert prot_res["dispatched"] is False
    assert prot_res["receipt"]["result"] == "rejected_protected_position"

    # Live approval + timeout reconciles before retry and is single-use
    live_apr = engine.issue_approval(
        action=ActionScope.TRADING_LIVE_DISPATCH,
        scope="Live order dispatch",
        environment="live",
        approver="operator",
        ttl_seconds=60,
        binding=order,
        now=now,
    )

    def _timeout_dispatch(_):
        raise TimeoutError("broker_timeout")

    timeout_res = engine.execute_order_dispatch(
        actor="strategy",
        environment="live",
        approval_id=live_apr.approval_id,
        order_request=order,
        precheck_fn=lambda _: True,
        dispatch_fn=_timeout_dispatch,
        reconcile_fn=lambda corr_id: {"executed": True, "status": "filled", "corr_id": corr_id},
        now=now,
    )
    assert timeout_res["dispatched"] is True
    assert timeout_res["receipt"]["result"] == "reconciled_after_timeout"

    # Reusing single-use approval fails
    replay = engine.execute_order_dispatch(
        actor="strategy",
        environment="live",
        approval_id=live_apr.approval_id,
        order_request=order,
        precheck_fn=lambda _: True,
        dispatch_fn=lambda _: {"retcode": 10009},
        reconcile_fn=lambda _: {"executed": False},
        now=now + timedelta(seconds=5),
    )
    assert replay["dispatched"] is False


def test_screenshot_capture_approval_and_expiry():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)
    req = {
        "mode": "ui",
        "window": "Niblit Market Desk",
        "purpose": "verify_console",
        "redact_account": True,
        "storage_path": r"D:\NiblitAIOS\integrations\freebuff\test-artifacts\ui.png",
    }

    unapproved = engine.execute_screenshot_capture(
        actor="freebuff",
        approval_id=None,
        capture_request=req,
        capture_fn=lambda r: r["storage_path"],
        now=now,
    )
    assert unapproved["captured"] is False
    assert unapproved["status"] == "approval_required"

    apr = engine.issue_approval(
        action=ActionScope.DESKTOP_SCREENSHOT_CAPTURE,
        scope="desktop_screenshot",
        environment="desktop",
        approver="operator",
        ttl_seconds=30,
        binding=req,
        now=now,
    )
    expired = engine.execute_screenshot_capture(
        actor="freebuff",
        approval_id=apr.approval_id,
        capture_request=req,
        capture_fn=lambda r: r["storage_path"],
        now=now + timedelta(seconds=60),
    )
    assert expired["captured"] is False
    assert expired["status"] == "approval_required"

    approved = engine.execute_screenshot_capture(
        actor="freebuff",
        approval_id=apr.approval_id,
        capture_request=req,
        capture_fn=lambda r: r["storage_path"],
        now=now + timedelta(seconds=5),
    )
    assert approved["captured"] is True
    assert approved["saved_path"].startswith("D:\\")
    assert all(
        {"actor", "action", "scope", "approval_reference", "timestamp", "result", "correlation_id"}.issubset(e.keys())
        for e in engine.audit_log
    )


def test_end_to_end_gate_readiness_and_release_manifest():
    import json
    from pathlib import Path
    from app.trading.governed_workflows import build_end_to_end_gate_readiness

    manifest_path = Path(
        r"D:\NiblitAIOS\integrations\freebuff\build-artifacts\repackaged-release\RELEASE-MANIFEST.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Drift in live PIDs blocks restart readiness even when token & approval are set
    drift = build_end_to_end_gate_readiness(
        external_token_present=True,
        restart_approved=True,
        approved_restart_plan={"niblit-core": 18468, "mcp-gateway": 4404},
        live_services={"niblit-core": 18468, "mcp-gateway": 99999},
        local_health={"8801": True, "8794": True},
        external_mcp_ok=False,
        external_mcp_error="CONNECTION_CLOSED",
        release_manifest=manifest,
    )
    assert drift["backend_default"] == "paper"
    assert drift["dispatched"] is False
    assert drift["excluded_position_id"] == PROTECTED_POSITION_ID
    assert drift["gates"]["external_token_and_restart"]["plan_matches_live"] is False
    assert drift["gates"]["external_token_and_restart"]["ready"] is False
    assert drift["gates"]["external_token_and_restart"]["external_diagnosis"]["category"] == "tunnel_or_origin_connection_closed"
    assert drift["gates"]["trading_order_dispatch"]["ready_live"] is False
    assert drift["gates"]["ui_launch_and_screenshot"]["ui_launch_approved"] is False
    assert drift["release_manifest_ok"] is True

    # Matching live plan unlocks restart readiness while keeping paper/dispatched=False defaults
    matched = build_end_to_end_gate_readiness(
        external_token_present=True,
        restart_approved=True,
        approved_restart_plan={"niblit-core": 18468, "mcp-gateway": 4404},
        live_services={"niblit-core": 18468, "mcp-gateway": 4404},
        local_health={"8801": True, "8794": True},
        external_mcp_ok=True,
        release_manifest=manifest,
    )
    assert matched["gates"]["external_token_and_restart"]["plan_matches_live"] is True
    assert matched["gates"]["external_token_and_restart"]["ready"] is True
    assert matched["gates"]["external_token_and_restart"]["external_diagnosis"] is None


def test_end_to_end_gate_readiness_rejects_mt5_terminal_state():
    """A local MT5 terminal is not evidence of readiness, so the API must not accept it."""
    import inspect
    from app.trading.governed_workflows import build_end_to_end_gate_readiness

    assert "mt5_installed" not in inspect.signature(build_end_to_end_gate_readiness).parameters
    with pytest.raises(TypeError):
        build_end_to_end_gate_readiness(mt5_installed=True)


def test_readiness_reports_an_unconfigured_release_manifest(monkeypatch):
    """No configured manifest path means not_configured, never a host drive lookup."""
    from app.trading.governed_workflows import build_end_to_end_gate_readiness

    monkeypatch.delenv("NIBLIT_UI_EXE", raising=False)
    result = build_end_to_end_gate_readiness()

    assert result["release_manifest_ok"] is False
    assert result["release_manifest_status"] == "not_configured"
    assert "ui_exe_path" not in result["gates"]["ui_launch_and_screenshot"]
    assert result["gates"]["ui_launch_and_screenshot"]["ui_exe_configured"] is False


def test_fastapi_router_governed_endpoints_wired(monkeypatch):
    import app.trading.governed_workflows as governed_workflows
    monkeypatch.setattr(governed_workflows, "_GOVERNED_ENGINE", governed_workflows.GovernedWorkflowEngine())
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.trading.router import router as trading_router
    from app.security import require_trading_control_access, require_trading_read_access

    app = FastAPI()
    app.include_router(trading_router)
    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None

    monkeypatch.delenv("NIBLIT_RELEASE_MANIFEST", raising=False)
    client = TestClient(app)

    r_ready = client.get("/trading/governed/readiness")
    assert r_ready.status_code == 200
    body_ready = r_ready.json()
    assert body_ready["backend_default"] == "paper"
    assert body_ready["dispatched"] is False
    assert body_ready["excluded_position_id"] == PROTECTED_POSITION_ID
    assert body_ready["release_manifest_status"] == "not_configured"
    assert body_ready["release_manifest_ok"] is False

    r_sess = client.post(
        "/trading/governed/session-3h/evaluate",
        json={
            "opened_trades_count": 1,
            "open_positions": [
                {"ticket": "622748453", "symbol": "XAUUSDm", "profit": 1.0},
                {"ticket": "920001", "symbol": "ETHUSDm", "profit": -0.40},
            ],
            "candidate_symbol": "BTCUSDm",
            "market_signals": {"pattern_adverse_shift": True, "regime_confidence": 0.45},
        },
    )
    assert r_sess.status_code == 200
    body_sess = r_sess.json()
    assert body_sess["dispatched"] is False
    assert body_sess["entry_gate"]["permitted"] is True
    assert [d["action"] for d in body_sess["loss_cut_decisions"]] == [
        "SKIP_PROTECTED",
        "CLOSE_EARLY_MINIMIZE_LOSS",
    ]

    r_disp = client.post(
        "/trading/governed/dispatch",
        json={
            "actor": "test-client",
            "environment": "live",
            "approval_id": None,
            "order_request": {"symbol": "ETHUSDm", "volume": 0.01},
        },
    )
    assert r_disp.status_code == 200
    assert r_disp.json()["dispatched"] is False
    assert r_disp.json()["receipt"]["result"] == "rejected_missing_or_mismatched_approval"

    r_audit = client.get("/trading/governed/audit")
    assert r_audit.status_code == 200
    assert r_audit.json()["count"] >= 1
    assert r_audit.json()["excluded_position_id"] == PROTECTED_POSITION_ID


def test_intraday_cognition_engine_and_fastapi_cycle():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.trading.router import router as trading_router
    from app.security import require_trading_control_access, require_trading_read_access

    bullish_bars = [
        {"open": 1650 + i, "high": 1652 + i, "low": 1649 + i, "close": 1651.5 + i}
        for i in range(10)
    ]

    app = FastAPI()
    app.include_router(trading_router)
    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None
    client = TestClient(app)

    resp = client.post(
        "/trading/governed/intraday/cycle",
        json={
            "symbol": "ETHUSDm",
            "backend_mode": "paper",
            "candles_by_tf": {"M5": bullish_bars, "M15": bullish_bars, "H1": bullish_bars},
            "opened_trades_count": 0,
            "open_positions": [{"ticket": "622748453", "symbol": "XAUUSDm", "profit": 2.0}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend_mode"] == "paper"
    assert body["dispatched"] is False
    assert body["excluded_position_id"] == PROTECTED_POSITION_ID
    assert body["gguf_team_cognition"]["consensus_side"] == "BUY"
    assert body["gguf_team_cognition"]["timeframe_alignment"] == "aligned"
    assert body["gguf_team_cognition"]["advisory_only"] is True
    assert body["session_3h_evaluation"]["entry_gate"]["permitted"] is True


def test_configurable_duration_and_session_reconnect_reconciliation(tmp_path):
    from datetime import datetime, timedelta, timezone
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.trading.router import router as trading_router
    from app.security import require_trading_control_access, require_trading_read_access
    from app.trading.session_3h_adaptive_controller import (
        ThreeHourSessionState,
        can_open_session_trade,
        reconnect_and_reconcile_session,
        save_session_state,
    )

    now = datetime(2026, 12, 2, 8, 30, tzinfo=timezone.utc)
    state_file = str(tmp_path / "session_state.json")

    # 1. Configurable session duration (e.g., 45 minutes or 6 hours = 360 minutes)
    short_state = ThreeHourSessionState.with_duration(
        duration_minutes=45,
        started_at=now.isoformat(),
        opened_trades_count=1,
        open_positions=[
            {"ticket": "622748453", "symbol": "XAUUSDm", "profit": 2.0},
            {"ticket": "930001", "symbol": "ETHUSDm", "profit": 0.15},
        ],
    )
    assert short_state.duration_minutes == 45
    assert can_open_session_trade(short_state, "BTCUSDm", now=now + timedelta(minutes=20))["permitted"] is True
    expired_gate = can_open_session_trade(short_state, "BTCUSDm", now=now + timedelta(minutes=50))
    assert expired_gate["permitted"] is False
    assert expired_gate["expired"] is True

    save_session_state(short_state, state_path=state_file)

    # 2. Reconnect & reconcile after restart / boot / timeout, excluding 622748453
    rec = reconnect_and_reconcile_session(
        reason="timeout",
        state_path=state_file,
        live_positions=[
            {"ticket": "622748453", "symbol": "XAUUSDm", "profit": 2.0},
            {"ticket": "930001", "symbol": "ETHUSDm", "profit": 0.25},
            {"ticket": "930002", "symbol": "BTCUSDm", "profit": -0.05},
        ],
        new_duration_minutes=360,
        now=now + timedelta(minutes=10),
    )
    assert rec["reconnected"] is True
    assert rec["restored_from_disk"] is True
    assert rec["reconcile_reason"] == "timeout"
    assert rec["duration_minutes"] == 360
    assert rec["active_open_trades"] == 2
    assert rec["opened_trades_count"] == 2
    assert rec["dispatched"] is False
    assert rec["excluded_position_id"] == PROTECTED_POSITION_ID

    # 3. FastAPI router endpoints support duration_hours and /governed/session/reconnect
    app = FastAPI()
    app.include_router(trading_router)
    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None
    client = TestClient(app)

    r_eval = client.post(
        "/trading/governed/session-3h/evaluate",
        json={"duration_hours": 6.0, "candidate_symbol": "ETHUSDm"},
    )
    assert r_eval.status_code == 200
    assert r_eval.json()["duration_minutes"] == 360

    r_rec = client.post(
        "/trading/governed/session/reconnect",
        json={
            "reason": "boot",
            "state_path": state_file,
            "live_positions": [{"ticket": "930001", "symbol": "ETHUSDm", "profit": 0.1}],
        },
    )
    assert r_rec.status_code == 200
    assert r_rec.json()["reconnected"] is True
    assert r_rec.json()["reconcile_reason"] == "boot"
    assert r_rec.json()["active_open_trades"] == 1


def test_edge_and_tunnel_readiness_endpoint():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.trading.router import router as trading_router
    from app.security import require_trading_read_access

    app = FastAPI()
    app.include_router(trading_router)
    app.dependency_overrides[require_trading_read_access] = lambda: None
    client = TestClient(app)

    r = client.get("/trading/governed/edge-readiness")
    assert r.status_code == 200
    body = r.json()
    assert body["backend_default"] == "paper"
    assert body["dispatched"] is False
    assert body["excluded_position_id"] == PROTECTED_POSITION_ID
    assert body["restart_allowed"] is False
    assert body["auto_restart"] is False
    assert "niblit_core" in body["local_listeners"]
    assert "gemini_mcp_edge" in body["local_listeners"]
