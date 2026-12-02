"""Concurrency, durable audit-chain, OAuth handshake, and tunnel posture regressions."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from app.trading.governed_workflows import (
    ActionScope,
    GovernedWorkflowEngine,
    build_restart_plan_manifest,
    classify_tunnel_posture,
    verify_authenticated_mcp_handshake,
)


def test_single_use_approval_is_consumed_once_under_concurrent_callers():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:gemini-mcp",
        environment="infra",
        approver="operator",
        now=now,
    )

    def attempt(_index):
        return engine.provision_external_token(
            actor="freebuff",
            approval_id=approval.approval_id,
            service_identity="gemini-mcp",
            token_present_fn=lambda _identity: True,
            now=now,
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(attempt, range(48)))
    assert sum(result["provisioned"] for result in results) == 1
    assert sum(result["receipt"]["result"] == "rejected_missing_or_invalid_approval" for result in results) == 47
    assert engine.verify_audit_chain()["valid"] is True
    assert len(engine.audit_log) == 48


def test_hash_chain_detects_in_memory_receipt_tampering():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:unit-test",
        environment="infra",
        approver="operator",
        now=now,
    )
    engine.provision_external_token(
        actor="test", approval_id=approval.approval_id,
        service_identity="unit-test", token_present_fn=lambda _identity: True, now=now,
    )
    assert engine.verify_audit_chain()["valid"] is True
    engine._audit_log[0]["result"] = "tampered"
    assert engine.verify_audit_chain()["valid"] is False
    assert engine.verify_audit_chain()["failed_sequence"] == 1


def test_durable_approval_and_hash_chained_audit_survive_engine_reopen(tmp_path):
    database = tmp_path / "governed-ledger.sqlite3"
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    engine = GovernedWorkflowEngine(storage_path=database)
    approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:durable-test",
        environment="infra",
        approver="operator",
        now=now,
    )
    result = engine.provision_external_token(
        actor="test", approval_id=approval.approval_id,
        service_identity="durable-test", token_present_fn=lambda _identity: True, now=now,
    )
    assert result["provisioned"] is True
    assert result["receipt"]["entry_hash"]
    assert engine.verify_audit_chain()["valid"] is True
    engine._ledger.close()

    reopened = GovernedWorkflowEngine(storage_path=database)
    assert reopened.verify_audit_chain()["valid"] is True
    assert reopened.verify_audit_chain()["records"] == 1
    replay = reopened.provision_external_token(
        actor="test", approval_id=approval.approval_id,
        service_identity="durable-test", token_present_fn=lambda _identity: True, now=now,
    )
    assert replay["provisioned"] is False
    assert replay["receipt"]["result"] == "rejected_missing_or_invalid_approval"
    assert reopened.verify_audit_chain()["valid"] is True
    reopened._ledger.close()


def test_authenticated_mcp_handshake_is_distinct_from_unauthenticated_401():
    pending = verify_authenticated_mcp_handshake(
        endpoint_url="https://mcp.example.test/mcp",
        public_health_status=200,
        unauthenticated_mcp_status=401,
        www_authenticate='Bearer resource_metadata="https://mcp.example.test/.well-known/oauth-protected-resource"',
    )
    assert pending["status"] == "oauth_handshake_pending"
    assert pending["public_endpoint_reachable"] is True
    assert pending["oauth_challenge_observed"] is True
    assert pending["protected_resource_metadata_advertised"] is True
    verified = verify_authenticated_mcp_handshake(
        endpoint_url="https://mcp.example.test/mcp",
        public_health_status=200,
        unauthenticated_mcp_status=401,
        authenticated_probe=lambda: {
            "authenticated": True,
            "tools": [{"name": "niblit_system_status"}],
            "system_status": {"status": "ok"},
        },
    )
    assert verified["status"] == "authenticated_mcp_verified"
    assert verified["tools_list_verified"] is True
    assert verified["system_status_verified"] is True
    assert verified["tool_count"] == 1


def test_named_tunnel_and_quick_tunnel_posture():
    quick = classify_tunnel_posture(endpoint_url="https://random.trycloudflare.com/mcp")
    assert quick["tunnel_type"] == "quick"
    assert quick["ephemeral_hostname"] is True
    assert quick["named_tunnel_recommended"] is True
    named = classify_tunnel_posture(
        endpoint_url="https://mcp.example.test/mcp",
        named_tunnel_config={
            "tunnel": "12345678-1234-5678-1234-567812345678",
            "credentials-file": r"D:\NiblitAIOS\secrets\cloudflared\12345678-1234-5678-1234-567812345678.json",
            "ingress": [
                {"hostname": "mcp.example.test", "service": "http://127.0.0.1:8795"},
                {"service": "http_status:404"},
            ],
        },
    )
    assert named["tunnel_type"] == "named"
    assert named["named_tunnel_configured"] is True
    assert named["ingress_matches_gemini_origin"] is True
    assert named["catch_all_ingress_configured"] is True
    assert named["credentials_file_configured"] is True
    assert named["cloudflared_modified"] is False

    placeholder = classify_tunnel_posture(
        endpoint_url="https://mcp.example.invalid/mcp",
        named_tunnel_config={
            "tunnel": "REPLACE-WITH-CLOUDFLARE-TUNNEL-UUID",
            "credentials-file": r"D:\NiblitAIOS\secrets\cloudflared\REPLACE.json",
            "ingress": [
                {"hostname": "mcp.example.invalid", "service": "http://127.0.0.1:8795"},
                {"service": "http_status:404"},
            ],
        },
    )
    assert placeholder["named_tunnel_configured"] is False
    assert placeholder["tunnel_id_configured"] is False
    assert placeholder["ingress_matches_gemini_origin"] is True
    assert placeholder["catch_all_ingress_configured"] is True

    bad_route = classify_tunnel_posture(
        endpoint_url="https://mcp.example.test/mcp",
        named_tunnel_config={
            "tunnel": "12345678-1234-5678-1234-567812345678",
            "credentials-file": r"D:\NiblitAIOS\secrets\cloudflared\tunnel.json",
            "ingress": [
                {"hostname": "mcp.example.test", "service": "http://127.0.0.1:8796"},
                {"service": "http_status:503"},
            ],
        },
    )
    assert bad_route["named_tunnel_configured"] is False
    assert bad_route["ingress_matches_gemini_origin"] is False
    assert bad_route["catch_all_ingress_configured"] is False


def test_durable_single_use_consumption_is_atomic_across_engine_instances(tmp_path):
    database = tmp_path / "shared-governed-ledger.sqlite3"
    first = GovernedWorkflowEngine(storage_path=database)
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    approval = first.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:shared-test",
        environment="infra",
        approver="operator",
        now=now,
    )
    second = GovernedWorkflowEngine(storage_path=database)
    engines = [first, second] * 12

    def attempt(engine):
        return engine.provision_external_token(
            actor="freebuff",
            approval_id=approval.approval_id,
            service_identity="shared-test",
            token_present_fn=lambda _identity: True,
            now=now,
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(attempt, engines))
    assert sum(result["provisioned"] for result in results) == 1
    assert first.verify_audit_chain()["valid"] is True
    assert first.verify_audit_chain()["records"] == 24
    first._ledger.close()
    second._ledger.close()


def test_audit_receipts_redact_bearer_and_key_value_credential_forms():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:redaction-test",
        environment="infra",
        approver="operator",
        now=now,
    )
    result = engine.provision_external_token(
        actor="Bearer super-secret-token",
        approval_id=approval.approval_id,
        service_identity="redaction-test",
        token_present_fn=lambda _identity: True,
        now=now,
    )
    assert result["receipt"]["actor"] == "Bearer [REDACTED]"
    assert "super-secret-token" not in repr(engine.audit_log)
    assert engine.verify_audit_chain()["valid"] is True


def test_issued_approval_object_and_nested_binding_are_detached():
    engine = GovernedWorkflowEngine()
    binding = {"order": {"symbol": "ETHUSDm", "volume": 0.01}}
    approval = engine.issue_approval(
        action=ActionScope.TRADING_DEMO_DISPATCH,
        scope="demo-order",
        environment="demo",
        approver="operator",
        binding=binding,
    )
    binding["order"]["volume"] = 99
    approval.binding["order"]["volume"] = 88
    result = engine.execute_order_dispatch(
        actor="test",
        environment="demo",
        approval_id=approval.approval_id,
        order_request={"order": {"symbol": "ETHUSDm", "volume": 0.01}},
        precheck_fn=lambda _request: True,
        dispatch_fn=lambda _request: {"ok": True},
        reconcile_fn=lambda _correlation_id: {"executed": False},
    )
    assert result["dispatched"] is True


def _expected_restart_snapshot():
    return {
        "niblit-core": {"port": 8801, "pid": 18468},
        "niblit-mcp-gateway": {"port": 8794, "pid": 4404},
    }


def test_restart_plan_manifest_requires_exact_service_set_ports_and_pids():
    valid = build_restart_plan_manifest(
        observed_services=_expected_restart_snapshot(),
        change_id="NIBLIT-RESTART-CUTOVER-001",
    )
    assert valid["manifest_valid"] is True
    assert valid["service_set_matches"] is True
    assert valid["pid_port_set_matches"] is True
    assert valid["execution_authorized"] is False
    assert valid["restart_allowed"] is False

    wrong_pid = _expected_restart_snapshot()
    wrong_pid["niblit-core"]["pid"] = 18469
    rejected_pid = build_restart_plan_manifest(
        observed_services=wrong_pid, change_id="NIBLIT-RESTART-CUTOVER-001"
    )
    assert rejected_pid["manifest_valid"] is False

    extra_service = _expected_restart_snapshot()
    extra_service["unexpected-service"] = {"port": 9999, "pid": 9999}
    rejected_set = build_restart_plan_manifest(
        observed_services=extra_service, change_id="NIBLIT-RESTART-CUTOVER-001"
    )
    assert rejected_set["service_set_matches"] is False
    assert rejected_set["manifest_valid"] is False


def test_service_restart_refuses_unapproved_plan_and_live_pid_mismatch():
    engine = GovernedWorkflowEngine()
    snapshot = _expected_restart_snapshot()
    plan = build_restart_plan_manifest(
        observed_services=snapshot, change_id="NIBLIT-RESTART-CUTOVER-001"
    )
    approval = engine.issue_approval(
        action=ActionScope.SERVICE_RESTART,
        scope="core-and-mcp-gateway",
        environment="infra",
        approver="operator",
        binding=plan,
    )
    calls = []
    refused = engine.execute_service_restart(
        actor="test", approval_id=approval.approval_id,
        approved_plan=plan,
        actual_services={name: row["pid"] for name, row in snapshot.items()},
        actual_service_ports={name: row["port"] for name, row in snapshot.items()},
        restart_fn=lambda _plan: calls.append("restart") or True,
    )
    assert refused["restarted"] is False
    assert calls == []

    authorized_plan = dict(plan)
    authorized_plan["execution_authorized"] = True
    authorized_plan["restart_allowed"] = True
    second_approval = engine.issue_approval(
        action=ActionScope.SERVICE_RESTART,
        scope="core-and-mcp-gateway",
        environment="infra",
        approver="operator",
        binding=authorized_plan,
    )
    changed_pids = {"niblit-core": 18469, "niblit-mcp-gateway": 4404}
    mismatch = engine.execute_service_restart(
        actor="test", approval_id=second_approval.approval_id,
        approved_plan=authorized_plan, actual_services=changed_pids,
        actual_service_ports={name: row["port"] for name, row in snapshot.items()},
        restart_fn=lambda _plan: calls.append("restart") or True,
    )
    assert mismatch["restarted"] is False
    assert calls == []

    wrong_ports = {"niblit-core": 8801, "niblit-mcp-gateway": 8793}
    port_mismatch = engine.execute_service_restart(
        actor="test", approval_id=second_approval.approval_id,
        approved_plan=authorized_plan,
        actual_services={name: row["pid"] for name, row in snapshot.items()},
        actual_service_ports=wrong_ports,
        restart_fn=lambda _plan: calls.append("restart") or True,
    )
    assert port_mismatch["restarted"] is False
    assert port_mismatch["receipt"]["result"] == "rejected_service_state_mismatch"
    assert calls == []
