#!/usr/bin/env python3
"""Tests for: Final UI Repackage, Regression Locks, Remote-MCP Readiness & Governed Demo Session"""

import json
import sqlite3
import sys
import datetime
from pathlib import Path

import pytest
from unittest.mock import patch, MagicMock

from app.trading.governed_workflows import (
    GovernedWorkflowEngine,
    ActionScope,
    PROTECTED_POSITION_ID,
)
from app.trading.intraday_cognition_engine import query_local_gguf_team_advisor
from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    build_mt5_sltp_modify_request,
    build_mt5_close_position_request,
    _bounded_comment,
    resolve_mt5_filling_mode,
)


class MockMT5Module:
    ORDER_FILLING_FOK = 0
    ORDER_IOC = 1
    ORDER_RETURN = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 0
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_RETURN = 2

    @staticmethod
    def symbol_info_tick(symbol):
        class _Tick:
            ask = 1.0
            bid = 0.9
        return _Tick()

    @staticmethod
    def symbol_info(symbol):
        class _Info:
            point = 0.00001
        return _Info


def test_ledger_unknown_scope_resilience(tmp_path) -> None:
    db_path = tmp_path / "governed_ledger_demo.sqlite3"
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute(
        "CREATE TABLE governed_actions "
        "(id INTEGER PRIMARY KEY, action TEXT, approval_id TEXT, correlation_id TEXT, "
        "status TEXT, created_at TEXT)"
    )
    cur.execute(
        "INSERT INTO governed_actions (action, approval_id, correlation_id, status, created_at) "
        "VALUES ('operator.command.execute', 'apr_operator_execute', 'corr1', 'executed', '2026-01-01')"
    )
    cur.execute(
        "INSERT INTO governed_actions (action, approval_id, correlation_id, status, created_at) "
        "VALUES ('legacy.unknown.scope', 'apr_legacy_unknown', 'corr2', 'unknown', '2026-01-02')"
    )
    con.commit()
    con.close()

    engine = GovernedWorkflowEngine(storage_path=str(db_path))
    assert engine is not None

    try:
        rejected = engine.execute_order_dispatch(
            actor="test",
            environment="demo",
            approval_id="apr_new_dispatch",
            order_request={"symbol": "ETHUSDm", "volume": 0.01},
            precheck_fn=lambda _request: True,
            dispatch_fn=lambda _request: {"dispatched": True},
            reconcile_fn=lambda correlation_id: {"executed": True, "correlation_id": correlation_id},
            now=datetime.datetime(2026, 1, 15),
        )
        assert True, "No AttributeError raised for fresh approval"
    except AttributeError as e:
        pytest.fail(f"AttributeError raised (the bug we're testing for): {e}")

    rejected2 = engine.execute_order_dispatch(
        actor="test",
        environment="demo",
        approval_id="apr_legacy_unknown",
        order_request={"symbol": "ETHUSDm", "volume": 0.01},
        precheck_fn=lambda _request: True,
        dispatch_fn=lambda _request: pytest.fail("a legacy approval must never dispatch"),
        reconcile_fn=lambda correlation_id: {"executed": False, "correlation_id": correlation_id},
        now=datetime.datetime(2026, 1, 15),
    )
    assert rejected2["dispatched"] is False, "Legacy unknown approval must not dispatch"
    assert rejected2["receipt"]["result"] == "rejected_missing_or_mismatched_approval", (
        "Expected rejected_missing_or_mismatched_approval, got %s" % rejected2["receipt"]["result"]
    )

    chain_result = engine.verify_audit_chain()
    assert chain_result["valid"] is True, "Audit chain invalid: %s" % chain_result


def test_mt5_filling_mode_bitmask() -> None:
    class FakeMT5:
        ORDER_FILLING_FOK = 0
        ORDER_IOC = 1
        ORDER_RETURN = 2

    result_1 = resolve_mt5_filling_mode(module=FakeMT5, filling_mode=1)
    assert result_1 == FakeMT5.ORDER_FILLING_FOK

    result_2 = resolve_mt5_filling_mode(module=FakeMT5, filling_mode=2)
    assert result_2 == FakeMT5.ORDER_IOC

    result_3 = resolve_mt5_filling_mode(module=FakeMT5, filling_mode=3)
    assert result_3 == FakeMT5.ORDER_IOC

    result_0 = resolve_mt5_filling_mode(module=FakeMT5, filling_mode=0)
    assert result_0 == FakeMT5.ORDER_RETURN

    result_missing = resolve_mt5_filling_mode(module=FakeMT5)
    assert result_missing == FakeMT5.ORDER_IOC


def test_mt5_comment_bounds() -> None:
    market_req = build_mt5_market_request(
        mt5_module=MockMT5Module, symbol="ETHUSDm", side="BUY", volume=0.1,
    )
    assert market_req["comment"] != "", "Market request comment must be non-empty"
    assert len(market_req["comment"]) <= 25

    sltp_req = build_mt5_sltp_modify_request(
        mt5_module=MockMT5Module, symbol="ETHUSDm", position_ticket=99999, sl=1.0,
    )
    assert sltp_req["comment"] != "", "SLTP modify request comment must be non-empty"
    assert len(sltp_req["comment"]) <= 25

    close_req = build_mt5_close_position_request(
        mt5_module=MockMT5Module, symbol="ETHUSDm", position_ticket=88888, position_type=0, volume=0.1,
    )
    assert close_req["comment"] != "", "Close position request comment must be non-empty"
    assert len(close_req["comment"]) <= 25


def test_advisor_primary_success() -> None:
    import urllib.request

    call_times = []

    def fake_urlopen(request, timeout=0):
        call_times.append(timeout)
        body = json.dumps({
            "choices": [{"message": {"content": json.dumps({"verdict": "SELL", "rationale": "advisory"})}}]
        }).encode("utf-8")
        class _FakeResponse:
            def __init__(self, body):
                self._body = body
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, limit=-1): return self._body[:65536]
        return _FakeResponse(body)

    import os as _os
    _orig = _os.environ.copy()
    try:
        with patch("urllib.request.urlopen", fake_urlopen):
            result = query_local_gguf_team_advisor(
                {"symbol": "ETHUSDm", "consensus": "HOLD"},
                timeout_seconds=None,
                fallback_endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
                fallback_timeout_seconds=None,
            )
        assert result["source"] == "live_gguf_http"
        assert any(t == 10.0 for t in call_times)
    finally:
        _os.environ.clear()
        _os.environ.update(_orig)


def test_advisor_primary_404_fallback() -> None:
    import urllib.request
    from urllib.error import HTTPError

    call_times = []

    def fake_urlopen(request, timeout=0):
        call_times.append(timeout)
        if "8791" in request.full_url:
            raise HTTPError(request.full_url, 404, "model not found", None, None)
        body = json.dumps({
            "choices": [{"message": {"content": json.dumps({"verdict": "BUY", "rationale": "advisory"})}}]
        }).encode("utf-8")
        class _FakeResponse:
            def __init__(self, body):
                self._body = body
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, limit=-1): return self._body[:65536]
        return _FakeResponse(body)

    with patch("urllib.request.urlopen", fake_urlopen):
        result = query_local_gguf_team_advisor(
            {"symbol": "BTCUSDm", "consensus": "HOLD"},
            timeout_seconds=None,
            fallback_endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
            fallback_timeout_seconds=None,
        )
    assert result["source"] == "live_ollama_http"
    assert any(t == 20.0 for t in call_times)


def test_advisor_explicit_override() -> None:
    import os as _os
    _orig = _os.environ.copy()
    try:
        _os.environ["NIBLIT_INTRADAY_ADVISOR_TIMEOUT_SECONDS"] = "30"
        import urllib.request

        call_times = []

        def fake_urlopen(request, timeout=0):
            call_times.append(timeout)
            body = json.dumps({
                "choices": [{"message": {"content": json.dumps({"verdict": "SELL", "rationale": "advisory"})}}]
            }).encode("utf-8")
            class _FakeResponse:
                def __init__(self, body):
                    self._body = body
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self, limit=-1): return self._body[:65536]
            return _FakeResponse(body)

        with patch("urllib.request.urlopen", fake_urlopen):
            result = query_local_gguf_team_advisor(
                {"symbol": "ETHUSDm", "consensus": "HOLD"},
                timeout_seconds=5.0,
                fallback_endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
                fallback_timeout_seconds=None,
            )
        assert result["source"] == "live_gguf_http"
        assert any(t == 5.0 for t in call_times)
    finally:
        _os.environ.clear()
        _os.environ.update(_orig)


def test_advisor_fallback_timeout_env() -> None:
    import json
    import urllib.request
    from urllib.error import HTTPError

    call_times = []

    def failing_urlopen(request, timeout=0):
        call_times.append(timeout)
        if "8791" in request.full_url:
            raise HTTPError(request.full_url, 404, "model not found", None, None)
        body = json.dumps({
            "choices": [{"message": {"content": json.dumps({"verdict": "BUY", "rationale": "advisory"})}}]
        }).encode("utf-8")
        class _FakeResponse:
            def __init__(self, body):
                self._body = body
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, limit=-1): return self._body[:65536]
        return _FakeResponse(body)

    _os = __import__("os")
    _orig = _os.environ.copy()
    try:
        _os.environ["NIBLIT_INTRADAY_ADVISOR_FALLBACK_TIMEOUT_SECONDS"] = "45"
        with patch("urllib.request.urlopen", failing_urlopen):
            result = query_local_gguf_team_advisor(
                {"symbol": "BTCUSDm", "consensus": "HOLD"},
                timeout_seconds=None,
                fallback_endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
                fallback_timeout_seconds=15.0,
            )
        assert result["source"] == "live_ollama_http"
        assert any(t == 15.0 for t in call_times)
    finally:
        _os.environ.clear()
        _os.environ.update(_orig)


def test_advisor_fallback_chain_populated() -> None:
    import json
    import urllib.request
    from urllib.error import HTTPError

    def failing_urlopen(request, timeout=0):
        if "8791" in request.full_url:
            raise HTTPError(request.full_url, 404, "model not found", None, None)
        raise HTTPError(request.full_url, 500, "server error", None, None)

    with patch("urllib.request.urlopen", failing_urlopen):
        result = query_local_gguf_team_advisor(
            {"symbol": "BTCUSDm", "consensus": "HOLD"},
            timeout_seconds=None,
            fallback_endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
            fallback_timeout_seconds=None,
        )
    assert result["source"] == "deterministic_gguf_fallback"
    assert result["fallback_reason"] is not None
    assert len(result["fallback_chain"]) > 0
    assert result["advisory_only"] is True