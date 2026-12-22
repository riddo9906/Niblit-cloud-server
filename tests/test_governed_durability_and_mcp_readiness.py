"""Concurrency, durable audit-chain, OAuth handshake, and tunnel posture regressions."""
from datetime import datetime, timezone

import pytest

from app.trading.governed_workflows import (
    ActionScope,
    GovernedWorkflowEngine,
    build_restart_plan_manifest,
    classify_tunnel_posture,
    verify_authenticated_mcp_handshake,
)


def test_non_broker_workflows_fail_closed_and_keep_audit_chain():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    result = engine.provision_external_token(
        actor="freebuff", approval_id="core-only", service_identity="gemini-mcp",
        token_present_fn=lambda _identity: pytest.fail("probe must not run"),
        now=now,
    )
    assert result["provisioned"] is False
    assert result["receipt"]["result"] == "cloud_approval_authority_removed"
    assert engine.verify_audit_chain()["valid"] is True
    assert len(engine.audit_log) == 1


def test_hash_chain_detects_in_memory_receipt_tampering():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    engine._record_audit(
        actor="test", action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:unit-test", approval_reference="core-only",
        result="refused", correlation_id="corr-1", now=now,
    )
    assert engine.verify_audit_chain()["valid"] is True
    engine._audit_log[0]["result"] = "tampered"
    assert engine.verify_audit_chain()["valid"] is False
    assert engine.verify_audit_chain()["failed_sequence"] == 1


def test_durable_audit_survives_engine_reopen_without_approvals_table(tmp_path):
    database = tmp_path / "governed-ledger.sqlite3"
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    engine = GovernedWorkflowEngine(storage_path=database)
    result = engine.provision_external_token(
        actor="test", approval_id="core-only", service_identity="durable-test",
        token_present_fn=lambda _identity: True, now=now,
    )
    assert result["receipt"]["entry_hash"]
    assert engine.verify_audit_chain()["valid"] is True
    with pytest.raises(RuntimeError, match="cloud_approval_authority_removed"):
        engine._ledger.load_approvals()
    engine._ledger.close()

    reopened = GovernedWorkflowEngine(storage_path=database)
    assert reopened.verify_audit_chain()["valid"] is True
    assert reopened.verify_audit_chain()["records"] == 1
    assert reopened.audit_log[0]["result"] == "cloud_approval_authority_removed"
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


def test_audit_receipts_redact_bearer_and_key_value_credential_forms():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    engine._record_audit(
        actor="Bearer super-secret-token", action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:redaction-test", approval_reference="core-only",
        result="refused", correlation_id="corr-1", now=now,
    )
    assert engine.audit_log[0]["actor"] == "Bearer [REDACTED]"
    assert "super-secret-token" not in repr(engine.audit_log)
    assert engine.verify_audit_chain()["valid"] is True


def test_cloud_engine_has_no_local_approval_store():
    engine = GovernedWorkflowEngine()
    assert not hasattr(engine, "_approvals")
    with pytest.raises(RuntimeError, match="cloud_approval_authority_removed"):
        engine.issue_approval(
            action=ActionScope.SERVICE_RESTART, scope="service-restart",
            environment="infra", approver="operator",
        )
    with pytest.raises(RuntimeError, match="cloud_approval_authority_removed"):
        engine._consume_approval(object())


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
    assert build_restart_plan_manifest(
        observed_services=wrong_pid, change_id="NIBLIT-RESTART-CUTOVER-001"
    )["manifest_valid"] is False
    extra_service = _expected_restart_snapshot()
    extra_service["unexpected-service"] = {"port": 9999, "pid": 9999}
    rejected_set = build_restart_plan_manifest(
        observed_services=extra_service, change_id="NIBLIT-RESTART-CUTOVER-001"
    )
    assert rejected_set["service_set_matches"] is False
    assert rejected_set["manifest_valid"] is False


def test_service_restart_fails_closed_and_never_restarts():
    engine = GovernedWorkflowEngine()
    snapshot = _expected_restart_snapshot()
    plan = build_restart_plan_manifest(
        observed_services=snapshot, change_id="NIBLIT-RESTART-CUTOVER-001"
    )
    plan["execution_authorized"] = True
    plan["restart_allowed"] = True
    calls = []
    refused = engine.execute_service_restart(
        actor="test", approval_id="core-only", approved_plan=plan,
        actual_services={name: row["pid"] for name, row in snapshot.items()},
        actual_service_ports={name: row["port"] for name, row in snapshot.items()},
        restart_fn=lambda _plan: calls.append("restart") or True,
    )
    assert refused["restarted"] is False
    assert refused["receipt"]["result"] == "cloud_approval_authority_removed"
    assert calls == []
