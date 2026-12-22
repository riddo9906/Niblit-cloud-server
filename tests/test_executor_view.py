"""The MCS view gate on the demo executor path.

No MCS server and no terminal are touched: ``_post_view`` is replaced, and the
terminal initializer fails loudly if the view gate lets a refusal through to it.
"""

from __future__ import annotations

import time
import types

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import security
from app.trading import executor_view as view_module
from app.trading import mt5_dispatch, mt5_executor_terminal
from app.trading.executor_core_client import CoreExecutorRefused
from app.trading.router import router as trading_router

TOKEN = "e" * 48


def _payload(
    *,
    symbol: str = "US500",
    timeframe: str = "1h",
    as_of: float | None = None,
    trace_id: str = "mcs-abc123",
) -> dict:
    return {
        "trace_id": trace_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "as_of_bar_close": time.time() if as_of is None else as_of,
        "invalidation": {"price": 7210.5, "kind": "swing_low"},
        "confidence": {"band": "medium", "why": "detectors agree"},
    }


def _ticket() -> dict:
    return {
        "symbol": "US500",
        "side": "buy",
        "volume": 0.01,
        "price": 7243.6,
        "sl": None,
        "tp": None,
        "executing_identity": "mt5-demo-executor:test",
    }


@pytest.fixture(autouse=True)
def _no_production_ledger(monkeypatch):
    """No test writes to the real governed ledger.

    The dispatch route records a receipt through this engine, and the repeat
    guard reads it. A stub keeps both the write and the read inside the test.
    """
    from app.trading import governed_workflows

    class _Engine:
        audit_log: list = []

        def _record_audit(self, **_kwargs):
            return None

    monkeypatch.setattr(governed_workflows, "get_governed_workflow_engine", lambda: _Engine())


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    view_module.clear_evidence()
    monkeypatch.delenv(view_module.MCS_BASE_URL_ENV, raising=False)
    monkeypatch.delenv(view_module.MCS_MAX_VIEW_AGE_ENV, raising=False)
    # An explicit identity entry, so the route tests exercise the map lookup.
    monkeypatch.setenv(view_module.MCS_SYMBOL_MAP_ENV, "US500:US500")
    yield
    view_module.clear_evidence()


def _stub(monkeypatch, status: int, payload: object):
    def _post(body, timeout=None):  # noqa: ANN001
        data = dict(payload) if isinstance(payload, dict) else payload
        if isinstance(data, dict) and body.get("correlation_id"):
            data["correlation_id"] = body["correlation_id"]
        return status, data
    monkeypatch.setattr(view_module, "_post_view", _post)


def test_view_binds_trace_and_bar_close_into_the_digest(monkeypatch) -> None:
    payload = _payload()
    _stub(monkeypatch, 200, payload)
    result = view_module.record_approval_evidence(
        approval_id="apr-1",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    evidence = result["evidence"]
    assert evidence["mcs_trace_id"] == "mcs-abc123"
    assert evidence["cloud_trace_id"] == "trace-1"
    assert evidence["symbol"] == "US500"
    assert evidence["timeframe"] == "1h"
    assert evidence["as_of_bar_close"] == payload["as_of_bar_close"]
    assert evidence["invalidation_price"] == 7210.5
    assert evidence["confidence_band"] == "medium"
    assert evidence["mcs_base_url"] == view_module.DEFAULT_MCS_BASE_URL

    expected = view_module.action_digest(
        binding_digest="b" * 64,
        ticket=_ticket(),
        trace_id="trace-1",
        as_of_bar_close=payload["as_of_bar_close"],
        invalidation_price=7210.5,
        confidence_band="medium",
    )
    assert result["action_digest"] == expected
    # The same view with a new bar close is a different digest.
    assert expected != view_module.action_digest(
        binding_digest="b" * 64,
        ticket=_ticket(),
        trace_id="trace-1",
        as_of_bar_close=payload["as_of_bar_close"] + 60,
        invalidation_price=7210.5,
        confidence_band="medium",
    )


def test_wrong_correlation_id_is_refused(monkeypatch) -> None:
    payload = _payload(as_of=time.time() - 10)
    _stub(monkeypatch, 200, payload)
    bound = view_module.record_approval_evidence(
        approval_id="apr-corr",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )

    def _wrong(body, timeout=None):  # noqa: ANN001
        data = dict(payload)
        data["correlation_id"] = "mcs-corr-someone-else"
        return 200, data

    monkeypatch.setattr(view_module, "_post_view", _wrong)
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.require_matching_evidence(
            approval_id="apr-corr",
            action_digest_value=bound["action_digest"],
            trace_id="trace-1",
            symbol="US500",
            timeframe="1h",
        )
    assert excinfo.value.code == "approval_digest_mismatch"


def test_missing_invalidation_is_bound_as_null_without_crashing(monkeypatch) -> None:
    payload = {**_payload(), "invalidation": {"kind": "none"},
               "confidence": {"band": None}}
    _stub(monkeypatch, 200, payload)
    result = view_module.record_approval_evidence(
        approval_id="apr-none",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    assert result["evidence"]["invalidation_price"] is None
    assert result["evidence"]["confidence_band"] is None
    # The same absent values still verify.
    view_module.require_matching_evidence(
        approval_id="apr-none",
        action_digest_value=result["action_digest"],
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
    )


def test_unreachable_mcs_is_executor_view_unavailable(monkeypatch) -> None:
    def _fail(body, timeout=None):  # noqa: ANN001
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(view_module, "_post_view", _fail)
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.fetch_view("US500", "1h", trace_id="trace-1")
    assert excinfo.value.code == "executor_view_unavailable"
    assert excinfo.value.status_code == 503


def test_mcs_refusal_code_is_executor_view_refused(monkeypatch) -> None:
    _stub(monkeypatch, 409, {"refusal": "mcs_no_invalidation"})
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.fetch_view("US500", "1h", trace_id="trace-1")
    assert excinfo.value.code == "executor_view_refused"
    assert "mcs_no_invalidation" in excinfo.value.detail


def test_old_view_is_executor_view_stale(monkeypatch) -> None:
    _stub(monkeypatch, 200, _payload(as_of=time.time() - 3600))
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.fetch_view("US500", "1h", trace_id="trace-1")
    assert excinfo.value.code == "executor_view_stale"


def test_mapped_symbol_reads_the_analysis_symbol(monkeypatch) -> None:
    monkeypatch.setenv(view_module.MCS_SYMBOL_MAP_ENV, "US500m:US500")
    seen: list[str] = []

    def _post(body, timeout=None):  # noqa: ANN001
        seen.append(body["symbol"])
        data = _payload(symbol="US500")
        if body.get("correlation_id"):
            data["correlation_id"] = body["correlation_id"]
        return 200, data

    monkeypatch.setattr(view_module, "_post_view", _post)
    result = view_module.record_approval_evidence(
        approval_id="apr-map",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500m",
        timeframe="1h",
        ticket=_ticket(),
    )
    assert seen == ["US500"]
    assert result["analysis_symbol"] == "US500"
    assert result["evidence"]["symbol"] == "US500"


def test_unmapped_symbol_is_refused_before_the_terminal(monkeypatch) -> None:
    monkeypatch.setenv(view_module.MCS_SYMBOL_MAP_ENV, "US500m:US500")

    def _no_terminal(_mt5):
        raise AssertionError("the terminal was attached despite an unmapped symbol")

    monkeypatch.setattr(mt5_executor_terminal, "initialize_executor_terminal", _no_terminal)
    client = _client(monkeypatch)
    body = {**_dispatch_body(), "order_request": {"symbol": "XAUUSDm", "side": "buy",
                                                      "volume": 0.01}}
    response = client.post("/trading/governed/dispatch", json=body)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "executor_view_symbol_unmapped"
    assert detail["broker_calls"] == 0


def test_view_symbol_mismatch_is_executor_view_mismatch(monkeypatch) -> None:
    _stub(monkeypatch, 200, _payload(symbol="EURUSD"))
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.fetch_view("US500", "1h", trace_id="trace-1")
    assert excinfo.value.code == "executor_view_mismatch"


def test_changed_decision_field_with_the_same_bar_close_is_refused(monkeypatch) -> None:
    """The approval binds the view's decision fields, not only the bar close."""
    payload = _payload(as_of=time.time() - 10)
    _stub(monkeypatch, 200, payload)
    bound = view_module.record_approval_evidence(
        approval_id="apr-drift",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    # Same closed bar, different decision inputs.
    _stub(monkeypatch, 200, {**payload,
                             "invalidation": {"price": 7199.0, "kind": "swing_low"},
                             "confidence": {"band": "high", "why": "detectors agree"}})
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.require_matching_evidence(
            approval_id="apr-drift",
            action_digest_value=bound["action_digest"],
            trace_id="trace-1",
            symbol="US500",
            timeframe="1h",
        )
    assert excinfo.value.code == "approval_digest_mismatch"


def test_changed_invalidation_with_the_same_bar_close_is_refused(monkeypatch) -> None:
    payload = _payload(as_of=time.time() - 10)
    _stub(monkeypatch, 200, payload)
    bound = view_module.record_approval_evidence(
        approval_id="apr-inval",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    _stub(monkeypatch, 200, {**payload,
                             "invalidation": {"price": 7000.0, "kind": "swing_low"}})
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.require_matching_evidence(
            approval_id="apr-inval",
            action_digest_value=bound["action_digest"],
            trace_id="trace-1",
            symbol="US500",
            timeframe="1h",
        )
    assert excinfo.value.code == "approval_digest_mismatch"


def test_changed_confidence_with_the_same_bar_close_is_refused(monkeypatch) -> None:
    payload = _payload(as_of=time.time() - 10)
    _stub(monkeypatch, 200, payload)
    bound = view_module.record_approval_evidence(
        approval_id="apr-conf",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    _stub(monkeypatch, 200, {**payload,
                             "confidence": {"band": "high", "why": "detectors agree"}})
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.require_matching_evidence(
            approval_id="apr-conf",
            action_digest_value=bound["action_digest"],
            trace_id="trace-1",
            symbol="US500",
            timeframe="1h",
        )
    assert excinfo.value.code == "approval_digest_mismatch"


def test_changed_view_is_refused_as_a_digest_mismatch(monkeypatch) -> None:
    first = _payload(as_of=time.time() - 30)
    _stub(monkeypatch, 200, first)
    bound = view_module.record_approval_evidence(
        approval_id="apr-2",
        binding_digest="b" * 64,
        trace_id="trace-1",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )
    # The next read is a new bar close, so the evidence no longer matches.
    _stub(monkeypatch, 200, {**_payload(as_of=time.time() - 10),
                             "trace_id": "trace-2"})
    with pytest.raises(view_module.ExecutorViewError) as excinfo:
        view_module.require_matching_evidence(
            approval_id="apr-2",
            action_digest_value=bound["action_digest"],
            trace_id="trace-1",
            symbol="US500",
            timeframe="1h",
        )
    assert excinfo.value.code == "approval_digest_mismatch"


# ── route order: the gate runs before any terminal or broker call ────────────


def _client(monkeypatch) -> TestClient:
    # A configured Core client is required, so the view gate is what refuses.
    monkeypatch.setenv("NIBLIT_CLOUD_EXECUTOR_TOKEN", TOKEN)
    app = FastAPI()
    app.include_router(trading_router)
    from app.security import require_trading_control_access, require_trading_read_access

    app.dependency_overrides[require_trading_read_access] = lambda: None
    app.dependency_overrides[require_trading_control_access] = lambda: None
    app.dependency_overrides[security.require_trading_control_access] = lambda: None
    return TestClient(app)


def _dispatch_body() -> dict:
    return {
        "environment": "demo",
        "approval_id": "apr-route",
        "trace_id": "trace-route",
        "timeframe": "1h",
        "action_digest": "0" * 64,
        "order_request": {"symbol": "US500", "side": "buy", "volume": 0.01},
    }


@pytest.mark.parametrize(
    ("mode", "code", "http_status"),
    [
        ("down", "executor_view_unavailable", 503),
        ("refused", "executor_view_refused", 409),
        ("stale", "executor_view_stale", 409),
        ("mismatch", "executor_view_mismatch", 409),
        ("none", "executor_view_evidence_required", 422),
    ],
)
def test_dispatch_refuses_before_the_terminal(
    monkeypatch, mode, code, http_status
) -> None:
    client = _client(monkeypatch)

    def _no_terminal(_mt5):
        raise AssertionError("the terminal was attached despite a view refusal")

    monkeypatch.setattr(mt5_executor_terminal, "initialize_executor_terminal", _no_terminal)

    body = _dispatch_body()
    if mode != "none":
        # Bind good evidence first, as the caller does after Core approval.
        _stub(monkeypatch, 200, _payload())
        bound = view_module.record_approval_evidence(
            approval_id="apr-route",
            binding_digest="b" * 64,
            trace_id="trace-route",
            symbol="US500",
            timeframe="1h",
            ticket=_ticket(),
        )
        body["action_digest"] = bound["action_digest"]

    if mode == "down":
        def _fail(_body, timeout=None):  # noqa: ANN001
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(view_module, "_post_view", _fail)
    elif mode == "refused":
        _stub(monkeypatch, 409, {"refusal": "mcs_refused"})
    elif mode == "stale":
        _stub(monkeypatch, 200, _payload(as_of=time.time() - 3600))
    elif mode == "mismatch":
        _stub(monkeypatch, 200, _payload(symbol="EURUSD"))
    else:
        _stub(monkeypatch, 200, _payload())

    response = client.post("/trading/governed/dispatch", json=body)
    assert response.status_code == http_status, response.text
    assert response.json()["detail"]["code"] == code
    assert response.json()["detail"]["broker_calls"] == 0


def test_replayed_approval_is_refused_with_409(monkeypatch) -> None:
    _stub(monkeypatch, 200, _payload())
    bound = view_module.record_approval_evidence(
        approval_id="apr-route",
        binding_digest="b" * 64,
        trace_id="trace-route",
        symbol="US500",
        timeframe="1h",
        ticket=_ticket(),
    )

    class _FakeClient:
        consumed = 0

        def __init__(self, **_kwargs) -> None:
            pass

        def acquire(self, *, trace_id, owner_identity, approval_id,
                    ttl_seconds=60, mutation=None):
            return {"lease_id": "lease-1", "trace_id": trace_id,
                    "approval_id": approval_id, "mutation": mutation,
                    "owner_identity": owner_identity}

        def heartbeat(self, **_kwargs):
            return {}

        def consume(self, *, approval_id, ticket, trace_id, lease_id,
                    owner_identity, mutation="demo.order.submit"):
            if type(self).consumed:
                raise CoreExecutorRefused("already_consumed", 409)
            type(self).consumed += 1
            return {"consumed": True, "approval_id": approval_id,
                    "trace_id": trace_id, "lease_id": lease_id,
                    "lease_consumed": True, "mutation": mutation}

        def execution_grant(self, consumed, lease, trace_id):
            return object()

        def release(self, **_kwargs):
            return {}

    import app.trading.executor_core_client as core_client

    monkeypatch.setattr(core_client, "CoreExecutorClient", _FakeClient)
    monkeypatch.setattr(
        mt5_executor_terminal, "initialize_executor_terminal",
        lambda _mt5: {"identity": "mt5-demo-executor:test"},
    )
    monkeypatch.setitem(
        __import__("sys").modules, "MetaTrader5",
        types.SimpleNamespace(
            shutdown=lambda: None, history_deals_get=lambda **_k: None,
            positions_get=lambda **_k: None,
        ),
    )
    monkeypatch.setattr(
        mt5_dispatch, "build_order_request",
        lambda _mt5, _req: {"symbol": "US500", "type": 0, "volume": 0.01,
                            "price": 7243.6, "sl": 0.0, "tp": 0.0},
    )
    monkeypatch.setattr(mt5_dispatch, "enforce_operator_caps", lambda *_a, **_k: {})
    monkeypatch.setattr(mt5_dispatch, "precheck", lambda *_a, **_k: True)
    monkeypatch.setattr(
        mt5_dispatch, "dispatch",
        lambda *_a, **_k: {"ok": True, "order": 11, "deal": 12},
    )

    client = _client(monkeypatch)
    body = {**_dispatch_body(), "action_digest": bound["action_digest"]}
    first = client.post("/trading/governed/dispatch", json=body)
    assert first.status_code == 200, first.text
    assert first.json()["mcs_trace_id"] == "mcs-abc123"
    assert first.json()["mcs_correlation_id"].startswith("mcs-corr-")
    assert first.json()["cloud_trace_id"] == "trace-route"
    assert first.json()["as_of_bar_close"] is not None
    assert first.json()["receipt_recorded"] is True

    second = client.post("/trading/governed/dispatch", json=body)
    assert second.status_code == 409, second.text
    assert second.json()["detail"]["code"] == "already_consumed"
