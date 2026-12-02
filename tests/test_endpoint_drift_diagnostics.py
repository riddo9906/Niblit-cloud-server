"""Regression tests for endpoint drift classification and protected workflow defaults."""

from datetime import datetime, timezone

from app.trading.governed_workflows import (
    ActionScope,
    GovernedWorkflowEngine,
    PROTECTED_POSITION_ID,
    build_end_to_end_gate_readiness,
    diagnose_external_mcp_endpoint,
)


HEALTHY_LOCAL = {"8801": True, "8794": True, "8795": True}


def test_expired_quick_tunnel_dns_is_distinct_from_local_health():
    result = diagnose_external_mcp_endpoint(
        endpoint_url="https://sufficient-legislation-issued-icq.trycloudflare.com/mcp",
        dns_resolved=False,
        local_health=HEALTHY_LOCAL,
        transport_error="ERR_NAME_NOT_RESOLVED",
    )
    assert result["category"] == "dns_resolution_failed"
    assert result["local_origin_healthy"] is True
    assert result["named_tunnel_recommended"] is True
    assert result["auto_restart"] is False


def test_unauthenticated_401_is_expected_when_local_origin_is_healthy():
    result = diagnose_external_mcp_endpoint(
        endpoint_url="https://impact-seq-clinton-debian.trycloudflare.com/mcp",
        dns_resolved=True,
        local_health=HEALTHY_LOCAL,
        public_http_status=401,
    )
    assert result["category"] == "expected_oauth_challenge"
    assert result["unauthenticated_401_is_expected"] is True
    assert result["named_tunnel_recommended"] is True
    assert result["auto_restart"] is False


def test_local_origin_failure_takes_precedence_over_public_401():
    result = diagnose_external_mcp_endpoint(
        endpoint_url="https://mcp.example.test/mcp",
        dns_resolved=True,
        local_health={"8801": True, "8794": False, "8795": True},
        public_http_status=401,
    )
    assert result["category"] == "local_origin_unhealthy"
    assert result["unhealthy_ports"] == ["8794"]
    assert result["named_tunnel_recommended"] is True  # custom hostname is not proven to be a named tunnel without config


def test_connection_closed_is_transport_failure_not_restart_instruction():
    result = diagnose_external_mcp_endpoint(
        endpoint_url="https://mcp.example.test/mcp",
        dns_resolved=True,
        local_health=HEALTHY_LOCAL,
        transport_error="CONNECTION_CLOSED",
    )
    assert result["category"] == "tunnel_or_transport_closed"
    assert result["auto_restart"] is False


def test_readiness_exposes_endpoint_diagnosis_and_keeps_paper_defaults():
    result = build_end_to_end_gate_readiness(
        local_health=HEALTHY_LOCAL,
        external_endpoint_url="https://impact-seq-clinton-debian.trycloudflare.com/mcp",
        external_dns_resolved=True,
        external_http_status=401,
        mt5_installed=False,
    )
    gate = result["gates"]["external_token_and_restart"]
    assert gate["external_diagnosis"]["category"] == "expected_oauth_challenge"
    assert gate["named_tunnel_recommended"] is True
    assert gate["auto_restart"] is False
    assert result["backend_default"] == "paper"
    assert result["dispatched"] is False
    assert result["excluded_position_id"] == PROTECTED_POSITION_ID


def test_audit_receipts_are_detached_from_caller_mutation():
    engine = GovernedWorkflowEngine()
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:gemini-mcp",
        environment="infra",
        approver="operator",
        now=now,
    )
    result = engine.provision_external_token(
        actor="freebuff",
        approval_id=approval.approval_id,
        service_identity="gemini-mcp",
        token_present_fn=lambda _identity: True,
        now=now,
    )
    result["receipt"]["result"] = "tampered"
    exposed = engine.audit_log
    exposed[0]["result"] = "tampered_again"
    stored = engine.audit_log[0]
    assert stored["result"] == "verified_present"
    assert {"actor", "action", "scope", "approval_reference", "timestamp", "result", "correlation_id"}.issubset(stored)
