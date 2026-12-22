"""One demo position opens and flattens on a single trace, with no gap.

The opening dispatch stamps `nbl:<trace>` into the broker comment. These tests
drive the real builders and both dispatchers against a fake terminal that
records the exact request each broker call receives, so the join is proven by
what the broker saw rather than by a returned field.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from app.trading.executor_core_client import CoreExecutorClient
from app.trading.governed_workflows import ActionScope
from app.trading.mt5_dispatch import DispatchRefused, build_order_request, dispatch
from app.trading.mt5_flatten import CLOSE_MUTATION, dispatch_flatten
from app.trading.mt5_official_order_control import build_mt5_close_position_request

TRACE = "trace-flatten-0001"
BUY, SELL = 0, 1


def _grant(trace: str = TRACE, mutation: str = CLOSE_MUTATION):
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    expiry = time.time() + 60
    binding = "a" * 64

    def fake_post(path, body):
        if path.endswith("/consume"):
            return {
                "consumed": True, "approval_id": "apr", "trace_id": trace,
                "lease_id": body["lease_id"], "lease_consumed": True,
                "mutation": mutation, "binding_digest": binding,
                "lease_expires_at": expiry,
            }
        return {
            "lease_id": "lease", "approval_id": "apr", "trace_id": trace,
            "mutation": mutation, "owner_identity": "test",
            "binding_digest": binding, "expires_at": expiry,
        }

    client._post = fake_post
    lease = client.acquire(
        trace_id=trace, owner_identity="test", approval_id="apr",
        mutation=mutation,
    )
    consumed = client.consume(
        approval_id="apr", ticket={}, trace_id=trace, lease_id="lease",
        owner_identity="test", mutation=mutation,
    )
    return client.execution_grant(consumed, lease, trace)


class _FakeMT5:
    """A terminal that remembers every request and mutates one position."""

    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = BUY
    ORDER_TYPE_SELL = SELL
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.positions: list[SimpleNamespace] = []

    def symbol_info(self, symbol):
        return SimpleNamespace(
            visible=True, trade_mode=4, volume_min=0.01, volume_max=100.0,
            volume_step=0.01, point=0.01, digits=2, trade_stops_level=0,
            filling_mode=1,
        )

    def symbol_select(self, symbol, enable=True):
        return True

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1668.91, ask=1669.91)

    def positions_get(self, symbol=None):
        return list(self.positions)

    def order_check(self, request):
        self.calls.append(("check", dict(request)))
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.calls.append(("send", dict(request)))
        if "position" in request:
            self.positions = [
                p for p in self.positions if int(p.ticket) != int(request["position"])
            ]
            deal = 500002
            order = 600002
        else:
            self.positions.append(
                SimpleNamespace(
                    ticket=910001, symbol=request["symbol"], type=request["type"],
                    volume=request["volume"], price_open=request["price"],
                    comment=request["comment"],
                )
            )
            deal = 500001
            order = 600001
        return SimpleNamespace(retcode=10009, order=order, deal=deal,
                               volume=request["volume"], price=request["price"],
                               comment=request["comment"])

    def shutdown(self):
        return None


def _open(fake: _FakeMT5, trace: str = TRACE):
    request = {"symbol": "ETHUSDm", "side": "buy", "volume": 0.01,
               "stop_loss": 1600.0, "take_profit": 1700.0}
    built = build_order_request(fake, request)
    return dispatch(fake, request, core_grant=_grant(trace, "demo.order.submit"), built_request=built)


def test_one_position_opens_and_flattens_on_the_same_trace():
    fake = _FakeMT5()
    opened = _open(fake)
    assert opened["trace_id"] == TRACE
    assert opened["request_comment"] == "nbl:" + TRACE[:24]
    assert [p.ticket for p in fake.positions] == [910001]
    assert fake.positions[0].comment == "nbl:" + TRACE[:24]

    close = dispatch_flatten(
        fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
        volume=0.01, trace_id=TRACE, core_grant=_grant(),
    )

    assert close["trace_id"] == TRACE
    assert close["request_comment"] == opened["request_comment"]
    assert close["position_state"] == "flat"
    assert close["closed"] is True
    assert close["positions_after_flatten"] == []
    # The broker was given the closing trace before it answered.
    kinds = [kind for kind, _ in fake.calls]
    assert kinds == ["check", "send", "check", "send"]
    close_check = fake.calls[-2][1]
    close_send = fake.calls[-1][1]
    assert close_check["comment"] == close_send["comment"] == opened["request_comment"]
    assert close_send["position"] == 910001
    assert close_send["type"] == SELL


def test_close_request_carries_the_trace_and_strips_it_from_the_broker_dict():
    fake = _FakeMT5()
    built = build_mt5_close_position_request(
        fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
        volume=0.01, trace_id=TRACE,
    )
    assert built["trace_id"] == TRACE
    assert built["comment"] == "nbl:" + TRACE[:24]
    plain = build_mt5_close_position_request(
        fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY, volume=0.01,
    )
    assert "trace_id" not in plain
    assert plain["comment"] == "niblit_early_loss_cut"


def test_flatten_refuses_a_trace_that_is_not_the_grant_trace():
    fake = _FakeMT5()
    with pytest.raises(DispatchRefused) as refused:
        dispatch_flatten(
            fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
            volume=0.01, trace_id="other-trace", core_grant=_grant(TRACE),
        )
    assert refused.value.code == "flatten_trace_mismatch"
    assert fake.calls == []


def test_flatten_requires_a_core_execution_grant():
    fake = _FakeMT5()
    with pytest.raises(DispatchRefused) as refused:
        dispatch_flatten(
            fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
            volume=0.01, trace_id=TRACE, core_grant=None,
        )
    assert refused.value.code == "core_execution_grant_required"
    assert fake.calls == []


def test_flatten_leases_its_own_core_mutation():
    bodies: list[dict] = []
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    expiry = time.time() + 60
    binding = "a" * 64
    client._post = lambda path, body: bodies.append(dict(body)) or {
        "lease_id": "lease", "approval_id": body.get("approval_id"),
        "trace_id": body["trace_id"], "mutation": body["mutation"],
        "owner_identity": body["owner_identity"], "binding_digest": binding,
        "expires_at": expiry,
    }
    client.acquire(
        trace_id=TRACE, owner_identity="terminal", approval_id="apr",
        mutation=CLOSE_MUTATION,
    )
    assert bodies[0]["mutation"] == "demo.position.close"
    assert CLOSE_MUTATION == "demo.position.close"
    assert ActionScope.TRADING_DEMO_FLATTEN.value == "trading.demo.flatten"


def test_flatten_route_records_the_receipt_against_the_trace(monkeypatch):
    import sys

    import app.trading.executor_core_client as core_client_module
    import app.trading.governed_workflows as governed_workflows
    import app.trading.trade_executor as terminal_module
    import app.trading.mt5_flatten as flatten_module
    import app.trading.router as router_module
    from app.trading.governed_workflows import GovernedWorkflowEngine

    class _Engine:
        def __init__(self):
            self._audit_log: list = []

        def _record_audit(self, **kwargs):
            self._audit_log.append(kwargs)

    engine = _Engine()
    monkeypatch.setattr(governed_workflows, "_GOVERNED_ENGINE", engine)

    fake_mt5 = _FakeMT5()
    fake_mt5.initialize = lambda *a, **k: True
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_mt5)
    monkeypatch.setattr(
        terminal_module, "initialize_trade_terminal",
        lambda environment, mt5: {"identity": "desk-proof"},
    )

    bodies: list[dict] = []
    real_client = core_client_module.CoreExecutorClient(
        token="test-cloud-executor-token-" + "x" * 40
    )

    def fake_post(path, body):
        bodies.append(dict(body))
        expiry = time.time() + 60
        binding = "a" * 64
        if path.endswith("/consume"):
            return {
                "consumed": True, "approval_id": "apr-1", "trace_id": body["trace_id"],
                "lease_id": body["lease_id"], "lease_consumed": True,
                "mutation": body["mutation"], "binding_digest": binding,
                "lease_expires_at": expiry,
            }
        if path.endswith("/leases/acquire"):
            return {
                "lease_id": "lease", "approval_id": body["approval_id"],
                "trace_id": body["trace_id"], "mutation": body["mutation"],
                "owner_identity": body["owner_identity"], "binding_digest": binding,
                "expires_at": expiry,
            }
        return {"released": True}

    real_client._post = fake_post
    monkeypatch.setattr(core_client_module, "CoreExecutorClient", lambda: real_client)

    seen: list[dict] = []

    def fake_dispatch(mt5, **kwargs):
        seen.append(kwargs)
        return {"trace_id": kwargs["trace_id"], "closed": True,
                "position_state": "flat", "positions_after_flatten": [],
                "broker_response": {"retcode": 10009}}

    monkeypatch.setattr(flatten_module, "dispatch_flatten", fake_dispatch)

    result = router_module.governed_position_flatten({
        "actor": "operator-1", "approval_id": "apr-1", "trace_id": TRACE,
        "environment": "demo", "symbol": "ETHUSDm", "position_ticket": 910001,
        "position_type": 0, "volume": 0.01,
    })

    assert seen[0]["trace_id"] == TRACE
    assert result["mutation"] == "demo.position.close"
    assert result["receipt_recorded"] is True
    assert result["lease_released"] is True
    assert bodies[0]["mutation"] == "demo.position.close"
    receipt = engine._audit_log[-1]
    assert receipt["action"] == ActionScope.TRADING_DEMO_FLATTEN.value
    assert receipt["correlation_id"] == TRACE
    assert receipt["result"] == "flattened"
    assert TRACE in receipt["detail"]


def test_flatten_is_a_separate_route_and_fails_closed_without_approval():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.security import require_trading_control_access, require_trading_read_access
    from app.trading.router import router as trading_router

    app = FastAPI()
    app.include_router(trading_router)
    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None
    response = TestClient(app).post(
        "/trading/governed/flatten",
        json={"environment": "demo", "symbol": "ETHUSDm", "position_ticket": 910001,
              "position_type": 0, "volume": 0.01},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "core_approval_and_trace_required"
    assert "/trading/governed/flatten" in {route.path for route in trading_router.routes}


@pytest.mark.parametrize("close_view", [
    {"available": True, "mcs_trace_id": "mcs-view-1",
     "mcs_correlation_id": None, "as_of_bar_close": 123.0, "fresh": True},
    {"available": False, "reason": "mcs_unreachable:ConnectError"},
])
def test_flatten_records_the_close_view_without_refusing(monkeypatch, close_view):
    """A close records the view it saw. It never refuses because of the view."""
    import json
    import sys

    import app.trading.executor_core_client as core_client_module
    import app.trading.executor_view as executor_view_module
    import app.trading.governed_workflows as governed_workflows
    import app.trading.trade_executor as terminal_module
    import app.trading.mt5_flatten as flatten_module
    import app.trading.router as router_module

    receipts: list[dict] = []

    class _Engine:
        def _record_audit(self, **kwargs):
            receipts.append(kwargs)

    monkeypatch.setattr(governed_workflows, "get_governed_workflow_engine", lambda: _Engine())
    monkeypatch.setattr(executor_view_module, "read_view_best_effort",
                        lambda *_a, **_k: dict(close_view))

    fake_mt5 = _FakeMT5()
    fake_mt5.initialize = lambda *a, **k: True
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_mt5)
    monkeypatch.setattr(terminal_module, "initialize_trade_terminal",
                        lambda environment, mt5: {"identity": "desk-proof"})

    real_client = core_client_module.CoreExecutorClient(
        token="test-cloud-executor-token-" + "x" * 40
    )

    def fake_post(path, body):
        expiry = time.time() + 60
        binding = "a" * 64
        if path.endswith("/consume"):
            return {
                "consumed": True, "approval_id": "apr-1", "trace_id": body["trace_id"],
                "lease_id": body["lease_id"], "lease_consumed": True,
                "mutation": body["mutation"], "binding_digest": binding,
                "lease_expires_at": expiry,
            }
        if path.endswith("/leases/acquire"):
            return {
                "lease_id": "lease", "approval_id": body["approval_id"],
                "trace_id": body["trace_id"], "mutation": body["mutation"],
                "owner_identity": body["owner_identity"], "binding_digest": binding,
                "expires_at": expiry,
            }
        return {"released": True}

    real_client._post = fake_post
    monkeypatch.setattr(core_client_module, "CoreExecutorClient", lambda: real_client)
    monkeypatch.setattr(
        flatten_module, "dispatch_flatten",
        lambda mt5, **kwargs: {"trace_id": kwargs["trace_id"], "closed": True,
                               "position_state": "flat",
                               "positions_after_flatten": [],
                               "broker_response": {"retcode": 10009}},
    )

    result = router_module.governed_position_flatten({
        "actor": "operator-1", "approval_id": "apr-1", "trace_id": TRACE,
        "environment": "demo", "symbol": "ETHUSDm", "position_ticket": 910001,
        "position_type": 0, "volume": 0.01, "timeframe": "1m",
    })

    assert result["closed"] is True
    detail = json.loads(receipts[-1]["detail"])
    assert detail["mcs_close_view"] == close_view


def test_flatten_uses_core_approved_ticket_price_and_rejects_stale_price():
    from app.trading.mt5_flatten import validate_flatten_ticket

    fake = _FakeMT5()
    fake.positions = [
        SimpleNamespace(ticket=910001, symbol="ETHUSDm", type=BUY, volume=0.01,
                        price_open=1668.0, comment="nbl:" + TRACE[:24])
    ]
    approved = {
        "symbol": "ETHUSDM", "side": "sell", "volume": 0.01,
        "price": 1668.91, "sl": None, "tp": None,
        "executing_identity": "mt5-trade:test",
    }
    checked = validate_flatten_ticket(
        fake, ticket=approved, symbol="ETHUSDm", position_ticket=910001,
        position_type=BUY, volume=0.01, executing_identity="mt5-trade:test",
    )
    assert checked["price"] == 1668.91
    assert checked["side"] == "sell"
    stale = {**approved, "price": 1600.0}
    with pytest.raises(DispatchRefused) as refused:
        validate_flatten_ticket(
            fake, ticket=stale, symbol="ETHUSDm", position_ticket=910001,
            position_type=BUY, volume=0.01, executing_identity="mt5-trade:test",
        )
    assert refused.value.code == "flatten_price_stale"
    wrong_side = {**approved, "side": "buy"}
    with pytest.raises(DispatchRefused) as refused:
        validate_flatten_ticket(
            fake, ticket=wrong_side, symbol="ETHUSDm", position_ticket=910001,
            position_type=BUY, volume=0.01, executing_identity="mt5-trade:test",
        )
    assert refused.value.code == "flatten_side_mismatch"
    built = build_mt5_close_position_request(
        fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
        volume=0.01, trace_id=TRACE,
    )
    built["price"] = checked["price"]
    close = dispatch_flatten(
        fake, symbol="ETHUSDm", position_ticket=910001, position_type=BUY,
        volume=0.01, trace_id=TRACE, core_grant=_grant(), built_request=built,
    )
    assert close["closed"] is True
    assert fake.calls[-1][1]["price"] == 1668.91
