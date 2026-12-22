"""Cloud has no broker approval authority; Core owns approvals and leases."""
from __future__ import annotations

import json
import sqlite3

import pytest

from app.trading.executor_core_client import (
    CoreExecutionGrant,
    CoreExecutorClient,
    CoreExecutorRefused,
    core_execution_grant_error,
)
from app.trading.governed_ledger import DurableGovernedLedger, archive_cloud_approvals
from app.trading.governed_workflows import (
    ActionScope,
    GovernedWorkflowEngine,
)


def test_cloud_ledger_creates_audit_only_and_removed_approval_methods_raise(tmp_path):
    database = tmp_path / "ledger.sqlite3"
    ledger = DurableGovernedLedger(str(database))
    try:
        tables = {
            row[0] for row in ledger._db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "audit" in tables
        assert "approvals" not in tables
        for method, args in (
            ("load_approvals", ()),
            ("save_approval", ({"approval_id": "apr"},)),
            ("create_approval", ({"approval_id": "apr"},)),
            ("consume_approval", ("apr",)),
        ):
            with pytest.raises(RuntimeError, match="cloud_approval_authority_removed"):
                getattr(ledger, method)(*args)
    finally:
        ledger.close()


def test_archive_approvals_verifies_count_before_dropping_and_keeps_audit_chain(tmp_path):
    database = tmp_path / "ledger.sqlite3"
    ledger = DurableGovernedLedger(str(database))
    ledger.append_audit({"actor": "test", "action": "x", "result": "ok"})
    ledger._db.execute(
        "CREATE TABLE approvals (approval_id TEXT PRIMARY KEY, payload TEXT NOT NULL, consumed INTEGER NOT NULL DEFAULT 0)"
    )
    ledger._db.execute(
        "INSERT INTO approvals(approval_id,payload,consumed) VALUES(?,?,?)",
        ("apr-1", json.dumps({"approval_id": "apr-1", "scope": "a"}), 0),
    )
    ledger._db.execute(
        "INSERT INTO approvals(approval_id,payload,consumed) VALUES(?,?,?)",
        ("apr-2", json.dumps({"approval_id": "apr-2", "scope": "b"}), 1),
    )
    chain_before = ledger.verify_audit_chain()
    ledger.close()

    archive = tmp_path / "approvals.json"
    result = archive_cloud_approvals(database, archive)
    assert result["dropped"] is True
    assert result["source_rows"] == 2
    assert result["archived_rows"] == 2
    document = json.loads(archive.read_text(encoding="utf-8"))
    assert document["source_rows"] == 2
    assert len(document["rows"]) == 2

    con = sqlite3.connect(str(database))
    try:
        tables = {
            row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "approvals" not in tables
        assert "audit" in tables
        audit_count = con.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
    finally:
        con.close()
    assert audit_count == chain_before["records"] == 1

    reopened = DurableGovernedLedger(str(database))
    try:
        assert reopened.verify_audit_chain()["valid"] is True
        assert reopened.verify_audit_chain()["head_hash"] == chain_before["head_hash"]
    finally:
        reopened.close()


def test_non_broker_workflows_fail_closed_with_cloud_approval_authority_removed():
    engine = GovernedWorkflowEngine()
    token = engine.provision_external_token(
        actor="test", approval_id="core-only", service_identity="svc",
        token_present_fn=lambda _: pytest.fail("must not probe"),
    )
    restart = engine.execute_service_restart(
        actor="test", approval_id="core-only", approved_plan={},
        actual_services={}, actual_service_ports={},
        restart_fn=lambda _: pytest.fail("must not restart"),
    )
    mcp = engine.verify_mcp_connectivity(
        actor="test", approval_id="core-only",
        local_health_fn=lambda: pytest.fail("must not probe"),
        external_probe_fn=lambda: pytest.fail("must not probe"),
    )
    shot = engine.execute_screenshot_capture(
        actor="test", approval_id="core-only", capture_request={},
        capture_fn=lambda _: pytest.fail("must not capture"),
    )
    for result in (token, restart, mcp, shot):
        assert result["receipt"]["result"] == "cloud_approval_authority_removed"
    assert token["provisioned"] is False
    assert restart["restarted"] is False
    assert mcp["external_ok"] is False
    assert shot["captured"] is False
    with pytest.raises(RuntimeError, match="cloud_approval_authority_removed"):
        engine.execute_order_dispatch(
            actor="test", environment="demo", approval_id="core-only",
            order_request={"symbol": "ETHUSDm"}, precheck_fn=lambda _: True,
            dispatch_fn=lambda _: pytest.fail("must not dispatch"),
            reconcile_fn=lambda _: {},
        )
    assert engine.verify_audit_chain()["valid"] is True


def test_core_client_fails_closed_without_lease_or_approval():
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    with pytest.raises(CoreExecutorRefused) as error:
        client.acquire(trace_id="t", owner_identity="o", approval_id="")
    assert error.value.code == "approval_required"
    with pytest.raises(CoreExecutorRefused) as error:
        client.consume(
            approval_id="a", ticket={}, trace_id="t", lease_id="",
            owner_identity="o", mutation="demo.order.submit",
        )
    assert error.value.code == "lease_required"


def test_core_grant_requires_exact_trace_mutation_binding_and_expiry():
    import time

    valid = CoreExecutionGrant(
        approval_id="apr", lease_id="lease", trace_id="trace",
        mutation="demo.order.submit", owner_identity="owner",
        binding_digest="a" * 64, expires_at=time.time() + 60,
        _seal=__import__("app.trading.executor_core_client", fromlist=["_GRANT_SEAL"])._GRANT_SEAL,
    )
    assert core_execution_grant_error(
        valid, trace_id="trace", mutation="demo.order.submit"
    ) == ""
    assert core_execution_grant_error(
        valid, trace_id="other", mutation="demo.order.submit"
    ) == "lease_trace_mismatch"
    assert core_execution_grant_error(
        valid, trace_id="trace", mutation="demo.position.close"
    ) == "lease_mutation_mismatch"
    expired = CoreExecutionGrant(
        **{**valid.__dict__, "expires_at": time.time() - 1}
    )
    assert core_execution_grant_error(
        expired, trace_id="trace", mutation="demo.order.submit"
    ) == "lease_expired"
    assert core_execution_grant_error(None, trace_id="trace", mutation="demo.order.submit") == "core_execution_grant_required"
