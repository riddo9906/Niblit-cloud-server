"""Safe, local demonstration of endpoint diagnosis and fail-closed operator gates.

This script uses synthetic approval and token-presence callbacks. It never reads a
credential, restarts a service, launches the UI, captures a screenshot, or sends an order.
Run from any directory with the cloud-server virtual environment's Python executable.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.trading.governed_workflows import (  # noqa: E402
    ActionScope,
    GovernedWorkflowEngine,
    PROTECTED_POSITION_ID,
    build_end_to_end_gate_readiness,
    diagnose_external_mcp_endpoint,
)


def main() -> None:
    healthy_local = {"8801": True, "8794": True, "8795": True}
    expired = diagnose_external_mcp_endpoint(
        endpoint_url="https://sufficient-legislation-issued-icq.trycloudflare.com/mcp",
        dns_resolved=False,
        local_health=healthy_local,
        transport_error="ERR_NAME_NOT_RESOLVED",
    )
    active_unauthenticated = diagnose_external_mcp_endpoint(
        endpoint_url="https://impact-seq-clinton-debian.trycloudflare.com/mcp",
        dns_resolved=True,
        local_health=healthy_local,
        public_http_status=401,
    )

    engine = GovernedWorkflowEngine()
    now = datetime.now(timezone.utc)
    token_approval = engine.issue_approval(
        action=ActionScope.EXTERNAL_TOKEN_PROVISION,
        scope="token:gemini-mcp",
        environment="infra",
        approver="operator-demo",
        ttl_seconds=60,
        single_use=True,
        now=now,
    )
    # Synthetic presence callback: returns a boolean only and handles no token value.
    token_check = engine.provision_external_token(
        actor="freebuff-demo",
        approval_id=token_approval.approval_id,
        service_identity="gemini-mcp",
        token_present_fn=lambda _identity: True,
        now=now,
    )
    token_replay = engine.provision_external_token(
        actor="freebuff-demo",
        approval_id=token_approval.approval_id,
        service_identity="gemini-mcp",
        token_present_fn=lambda _identity: True,
        now=now,
    )

    order = {"symbol": "ETHUSDm", "side": "BUY", "volume": 0.01, "request_id": "demo-only-no-dispatch"}
    demo_approval = engine.issue_approval(
        action=ActionScope.TRADING_DEMO_DISPATCH,
        scope="Demo order dispatch",
        environment="demo",
        approver="operator-demo",
        ttl_seconds=60,
        single_use=True,
        binding=order,
        now=now,
    )
    dispatch_calls: list[dict] = []
    cross_environment_attempt = engine.execute_order_dispatch(
        actor="strategy-demo",
        environment="live",  # Deliberate mismatch: demo approval cannot authorize live.
        approval_id=demo_approval.approval_id,
        order_request=order,
        precheck_fn=lambda _request: True,
        dispatch_fn=lambda request: dispatch_calls.append(request) or {"simulated": True},
        reconcile_fn=lambda _correlation_id: {"executed": False, "status": "not_dispatched"},
        now=now,
    )

    release_manifest_path = Path(r"D:\NiblitAIOS\integrations\freebuff\build-artifacts\repackaged-release\RELEASE-MANIFEST.json")
    release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8")) if release_manifest_path.is_file() else None
    readiness = build_end_to_end_gate_readiness(
        local_health=healthy_local, release_manifest=release_manifest,
        external_endpoint_url="https://impact-seq-clinton-debian.trycloudflare.com/mcp",
        external_dns_resolved=True,
        external_http_status=401,
        mt5_installed=False,
    )
    assert expired["category"] == "dns_resolution_failed"
    assert active_unauthenticated["category"] == "expected_oauth_challenge"
    assert token_check["provisioned"] is True
    assert token_replay["provisioned"] is False
    assert cross_environment_attempt["dispatched"] is False
    assert dispatch_calls == []
    assert readiness["backend_default"] == "paper"
    assert readiness["dispatched"] is False
    assert readiness["excluded_position_id"] == PROTECTED_POSITION_ID
    assert readiness["release_manifest_ok"] is True

    print(json.dumps({
        "expired_endpoint": expired,
        "active_unauthenticated_endpoint": active_unauthenticated,
        "token_presence_check": token_check["receipt"],
        "single_use_replay": token_replay["receipt"]["result"],
        "cross_environment_order_attempt": cross_environment_attempt["receipt"],
        "dispatch_callback_invocations": len(dispatch_calls),
        "readiness": readiness,
        "audit_receipt_count": len(engine.audit_log),
        "backend_default": "paper",
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
    }, indent=2))


if __name__ == "__main__":
    main()
