"""Contract tests for the dispatch path `gated_order_check_and_send` actually ships.

Complements tests/test_phase6_consolidated_trading.py, which covers both blocked
branches (unapproved plan, rejected order_check) but never a successful dispatch.
These use a call log because the guarantee is about what the gate does *not*
call, not only about the dict it returns.
"""
import time
from types import SimpleNamespace

from app.trading.mt5_official_order_control import (
    gated_order_check_and_send,
    preflight_order_check,
)
from app.trading.executor_core_client import CoreExecutorClient
from app.trading.mt5_governance import HARD_MAX_POSITIONS, HARD_MAX_VOLUME


def _grant():
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    expiry = time.time() + 60
    binding = "a" * 64

    def fake_post(path, body):
        if path.endswith("/consume"):
            return {
                "consumed": True, "approval_id": "apr", "trace_id": "trace",
                "lease_id": body["lease_id"], "lease_consumed": True,
                "mutation": "demo.order.submit", "binding_digest": binding,
                "lease_expires_at": expiry,
            }
        return {
            "lease_id": "lease", "approval_id": "apr", "trace_id": "trace",
            "mutation": "demo.order.submit", "owner_identity": "test",
            "binding_digest": binding, "expires_at": expiry,
        }

    client._post = fake_post
    lease = client.acquire(
        trace_id="trace", owner_identity="test", approval_id="apr",
        mutation="demo.order.submit",
    )
    consumed = client.consume(
        approval_id="apr", ticket={}, trace_id="trace", lease_id="lease",
        owner_identity="test", mutation="demo.order.submit",
    )
    return client.execution_grant(consumed, lease, "trace")

REQUEST = {"symbol": "EURUSDm", "volume": 0.01}


def _broker(calls, positions=None):
    snapshot = [] if positions is None else positions
    return SimpleNamespace(
        positions_get=lambda: snapshot,
        order_check=lambda req: calls.append("order_check") or SimpleNamespace(retcode=0),
        order_send=lambda req: calls.append("order_send") or SimpleNamespace(retcode=10009),
    )


def test_blocked_dispatch_checks_first_and_never_sends():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls), REQUEST, core_approved=True, execute_send=True
    )

    assert calls == []
    assert result["dispatched"] is False
    assert result["blocked_reason"] == "core_approval_and_lease_required"


def test_legacy_gated_helper_is_precheck_only_even_with_core_grant():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls), REQUEST, core_approved=True, execute_send=True, core_grant=_grant()
    )

    assert calls == ["order_check"]
    assert result["dispatched"] is False
    assert result["blocked_reason"] == "centralized_cloud_dispatch_required"
    assert "order_send" not in result


def test_read_only_preflight_checks_with_no_grant_and_never_sends():
    calls = []
    result = preflight_order_check(
        _broker(calls), REQUEST, trace_id="trace-preflight-1", symbol="EURUSDm"
    )

    assert calls == ["order_check"]
    assert result["preflight"] is True
    assert result["read_only"] is True
    assert result["dispatched"] is False
    assert result["ok"] is True
    assert result["trace_id"] == "trace-preflight-1"
    assert result["audit"]["recorded"] is True


def test_read_only_preflight_is_bounded_and_fails_closed_on_timeout():
    import time

    class _SlowBroker:
        def order_check(self, request):
            time.sleep(0.5)
            return SimpleNamespace(retcode=0)

    result = preflight_order_check(
        _SlowBroker(), REQUEST, trace_id="trace-preflight-slow", timeout_seconds=0.05
    )
    assert result["ok"] is False
    assert result["reason"] == "preflight_timeout"
    assert result["dispatched"] is False


def test_gated_path_refuses_volume_cap_before_broker_send():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls), {"symbol": "EURUSDm", "volume": HARD_MAX_VOLUME + 0.01},
        core_approved=True, execute_send=True, core_grant=_grant(),
    )
    assert result["dispatched"] is False
    assert result["blocked_reason"] == "operator_cap_max_volume"
    assert f"max_volume={HARD_MAX_VOLUME:.2f}" in result["detail"]
    assert calls == []


def test_gated_path_refuses_open_position_cap_from_live_snapshot():
    calls = []
    result = gated_order_check_and_send(
        _broker(calls, positions=[object() for _ in range(HARD_MAX_POSITIONS)]), REQUEST,
        core_approved=True, execute_send=True, core_grant=_grant(),
    )
    assert result["dispatched"] is False
    assert result["blocked_reason"] == "operator_cap_max_positions"
    assert f"max_positions={HARD_MAX_POSITIONS}" in result["detail"]
    assert calls == []


def test_gated_path_fails_closed_when_live_position_snapshot_unavailable():
    calls = []
    # None is distinct from a readable empty position list.
    broker = _broker(calls)
    broker.positions_get = lambda: None
    result = gated_order_check_and_send(
        broker, REQUEST, core_approved=True, execute_send=True, core_grant=_grant(),
    )
    assert result["dispatched"] is False
    assert result["blocked_reason"] == "operator_cap_max_positions_unverifiable"
    assert f"max_positions={HARD_MAX_POSITIONS}" in result["detail"]
    assert calls == []
