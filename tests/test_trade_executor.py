"""Cloud trade executor tests against a fake broker; no real live order is sent."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from app.trading.governed_workflows import ActionScope
from app.trading.executor_core_client import CoreExecutorClient, CoreExecutorRefused
from app.trading.trade_executor import TradeExecutorError, dispatch_trade


class FakeMT5:
    def __init__(self, *, login="486129611", server="Exness-MT5Trial10", trade_mode=0, positions=None):
        self.login = login
        self.server = server
        self.trade_mode = trade_mode
        self.positions = list(positions or [])
        self.sent = []
        self.initialised = False
        self.shutdown_called = False
        self._terminal_dir = ""

    def initialize(self, *, path, portable=False, timeout=None):
        self.initialised = True
        import os
        self._terminal_dir = os.path.dirname(path)
        return True

    def shutdown(self):
        self.shutdown_called = True

    def terminal_info(self):
        return SimpleNamespace(path=self._terminal_dir, data_path=self._data_path)

    def account_info(self):
        return SimpleNamespace(login=self.login, server=self.server, trade_mode=self.trade_mode)

    def symbol_info(self, symbol):
        return SimpleNamespace(
            visible=True, trade_mode=4, point=0.01, digits=2, volume_min=0.01,
            volume_max=100.0, volume_step=0.01, filling_mode=3, trade_stops_level=0,
        )

    def symbol_select(self, symbol, enable):
        return True

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=46510.2, ask=46516.6)

    def order_check(self, request):
        return SimpleNamespace(retcode=0, comment="ok")

    def order_send(self, request):
        self.sent.append(dict(request))
        position = SimpleNamespace(
            ticket=555, volume=request["volume"], price_open=request["price"],
            sl=request.get("sl", 0.0), tp=request.get("tp", 0.0),
            symbol=request["symbol"], comment=request["comment"],
        )
        self.positions.append(position)
        return SimpleNamespace(retcode=10009, order=555, deal=666, volume=request["volume"],
                               price=request["price"], comment="done")

    def positions_get(self, symbol=None):
        if symbol is None:
            return list(self.positions)
        return [p for p in self.positions if p.symbol == symbol]

    def history_deals_get(self, ticket=None, **kwargs):
        if ticket == 666:
            return [SimpleNamespace(ticket=666, order=555, volume=0.01, price=46516.6,
                                    time=1797740000, symbol="BTCUSDm", comment="nbl:trade-test")]
        return []


class FakeCoreClient:
    def __init__(self):
        self.core = CoreExecutorClient(token="x" * 40)
        self.acquired = []
        self.consumed = []
        self.released = []
        self.refuse_consume = ""
        self.seen_approvals = set()
        self.lease = None

    def acquire(self, *, trace_id, owner_identity, approval_id, ttl_seconds=60,
                mutation="demo.order.submit"):
        import time
        self.lease = {
            "lease_id": "lease-" + trace_id, "approval_id": approval_id,
            "trace_id": trace_id, "mutation": mutation, "owner_identity": owner_identity,
            "binding_digest": "a" * 64, "expires_at": time.time() + 60,
        }
        self.acquired.append(dict(self.lease))
        return dict(self.lease)

    def heartbeat(self, **kwargs):
        return {"ok": True, **kwargs}

    def consume(self, *, approval_id, ticket, trace_id, lease_id, owner_identity,
                mutation="demo.order.submit"):
        if self.refuse_consume:
            raise CoreExecutorRefused(self.refuse_consume, 409)
        if approval_id in self.seen_approvals:
            raise CoreExecutorRefused("already_consumed", 409)
        self.seen_approvals.add(approval_id)
        self.core._consumed_receipts[approval_id] = trace_id
        consumed = {
            "consumed": True, "approval_id": approval_id, "trace_id": trace_id,
            "lease_id": lease_id, "lease_consumed": True, "mutation": mutation,
            "binding_digest": "a" * 64, "ticket": dict(ticket),
            "owner_identity": owner_identity,
        }
        self.consumed.append(consumed)
        return consumed

    def execution_grant(self, consumed, lease, trace_id, *, mutation=None):
        self.core._lease_receipts[lease["lease_id"]] = trace_id
        return self.core.execution_grant(consumed, lease, trace_id, mutation=mutation)

    def release(self, *, lease_id, owner_identity, trace_id):
        self.released.append(lease_id)
        return {"released": True}


class FakeEngine:
    def __init__(self):
        self.rows = []

    def _record_audit(self, **kwargs):
        self.rows.append(kwargs)
        return True


def _identity(login, server):
    return "mt5-trade:" + hashlib.sha256(f"{server}:{login}".encode()).hexdigest()[:16]


@pytest.fixture()
def broker(tmp_path, monkeypatch):
    terminal_dir = tmp_path / "portable"
    terminal_dir.mkdir()
    terminal = terminal_dir / "terminal64.exe"
    terminal.write_bytes(b"fake")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("NIBLIT_EXECUTOR_MT5_TERMINAL_PATH", str(terminal))
    monkeypatch.setenv("NIBLIT_EXECUTOR_MT5_DATA_PATH", str(data_dir))
    monkeypatch.setenv("NIBLIT_EXECUTOR_MT5_EXPECTED_LOGIN", "486129611")
    monkeypatch.setenv("NIBLIT_EXECUTOR_MT5_EXPECTED_SERVER", "Exness-MT5Trial10")
    monkeypatch.setenv("NIBLIT_LIVE_EXECUTOR_MT5_TERMINAL_PATH", str(terminal))
    monkeypatch.setenv("NIBLIT_LIVE_EXECUTOR_MT5_DATA_PATH", str(data_dir))
    monkeypatch.setenv("NIBLIT_LIVE_MT5_EXPECTED_LOGIN", "201150968")
    monkeypatch.setenv("NIBLIT_LIVE_MT5_EXPECTED_SERVER", "Headway-Real")
    mt5 = FakeMT5()
    mt5._data_path = str(data_dir)
    client = FakeCoreClient()
    engine = FakeEngine()
    return SimpleNamespace(mt5=mt5, client=client, engine=engine, terminal=terminal, data=data_dir)


def _payload(environment="demo", *, login="486129611", server="Exness-MT5Trial10",
             volume=0.01, price=46516.6, side="buy", symbol="BTCUSDm",
             sl=46366.6, tp=46816.6):
    ticket = {
        "symbol": symbol, "side": side, "volume": volume, "price": price,
        "sl": sl, "tp": tp, "executing_identity": _identity(login, server),
    }
    order_request = {"symbol": symbol, "side": side, "volume": volume, "price": price, "deviation": 200}
    if sl is not None:
        order_request["stop_loss"] = sl
    if tp is not None:
        order_request["take_profit"] = tp
    return {
        "environment": environment, "approval_id": "niblit-exec-apr-test1",
        "trace_id": "trade-test-0001", "order_request": order_request,
        "ticket": ticket, "actor": "Riyaad",
    }


def _live_broker(broker):
    live = FakeMT5(login="201150968", server="Headway-Real", trade_mode=2)
    live._data_path = str(broker.data)
    return live


def _live_payload(volume=0.01):
    return _payload("live", login="201150968", server="Headway-Real", volume=volume)


def test_demo_dispatch_with_fake_broker_reads_back_fill_and_audit(broker):
    result = dispatch_trade(_payload("demo"), mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert result["dispatched"] is True
    assert result["fill"]["ticket"] == 666
    assert result["fill"]["order"] == 555
    assert result["position"]["ticket"] == 555
    assert result["positions_after"][0]["ticket"] == 555
    assert result["mutation"] == "demo.order.submit"
    assert result["executor_identity"] == _identity("486129611", "Exness-MT5Trial10")
    assert result["lease_consumed"] is True
    assert result["lease_released"] is False
    assert broker.client.acquired[0]["mutation"] == "demo.order.submit"
    assert broker.client.consumed[0]["mutation"] == "demo.order.submit"
    assert broker.client.released == []
    assert broker.mt5.sent[0]["comment"] == "nbl:trade-test-0001"
    assert broker.mt5.sent[0]["volume"] == 0.01
    # Adapter translation: ticket/order_request stop_loss/take_profit reach order_send.
    assert broker.mt5.sent[0]["sl"] == 46366.6
    assert broker.mt5.sent[0]["tp"] == 46816.6
    assert result["protection"]["verified_on_position"] is True
    assert result["position"]["sl"] == 46366.6
    assert result["position"]["tp"] == 46816.6
    assert len(broker.engine.rows) == 1
    assert broker.engine.rows[0]["action"] == ActionScope.TRADING_DEMO_DISPATCH
    assert broker.engine.rows[0]["result"] == "dispatched"
    assert broker.engine.rows[0]["approval_reference"] == "niblit-exec-apr-test1"


def test_live_dispatch_with_fake_broker_uses_live_lease_and_switch(broker):
    live = _live_broker(broker)
    result = dispatch_trade(_live_payload(), mt5=live, client=broker.client, engine=broker.engine,
                            switch_enabled=lambda: True)
    assert result["dispatched"] is True
    assert result["mutation"] == "live.order.submit"
    assert result["executor_identity"] == _identity("201150968", "Headway-Real")
    assert result["fill"]["ticket"] == 666
    assert broker.client.acquired[0]["mutation"] == "live.order.submit"
    assert broker.client.consumed[0]["mutation"] == "live.order.submit"
    assert broker.engine.rows[0]["action"] == ActionScope.TRADING_LIVE_DISPATCH
    assert broker.engine.rows[0]["scope"] == "live:BTCUSDM"
    # No real live order: the broker here is the in-memory fake above.


def test_live_switch_off_refuses_before_terminal_or_lease(broker):
    live = _live_broker(broker)
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(_live_payload(), mt5=live, client=broker.client, engine=broker.engine,
                       switch_enabled=lambda: False)
    assert exc.value.code == "live_disabled"
    assert live.initialised is False
    assert live.sent == []
    assert broker.client.acquired == []
    assert broker.engine.rows[0]["result"] == "refused"
    assert broker.engine.rows[0]["action"] == ActionScope.TRADING_LIVE_DISPATCH


def test_missing_sl_or_tp_refused_before_terminal_or_lease(broker):
    for kwargs in ({"sl": None}, {"tp": None}, {"sl": None, "tp": None}):
        with pytest.raises(TradeExecutorError) as exc:
            dispatch_trade(_payload("demo", **kwargs), mt5=broker.mt5,
                           client=broker.client, engine=broker.engine)
        assert exc.value.code == "protection_required"
        assert broker.mt5.initialised is False
        assert broker.mt5.sent == []
        assert broker.client.acquired == []


def test_order_request_without_protection_refused_before_terminal(broker):
    payload = _payload("demo")
    payload["order_request"].pop("stop_loss")
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "protection_required"
    assert broker.mt5.sent == []


def test_protection_not_matching_approved_ticket_refused_before_send(broker):
    payload = _payload("demo")
    payload["order_request"]["stop_loss"] = 46000.0
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "protection_binding_mismatch"
    assert broker.mt5.sent == []


def test_live_switch_reads_descriptor_when_env_is_unset(broker, tmp_path, monkeypatch):
    switch = tmp_path / "switch.json"
    switch.write_text('{"enabled": true}', encoding="utf-8")
    descriptor = tmp_path / "runtime.json"
    descriptor.write_text(
        '{"cloud": {"env": {"NIBLIT_TRADE_LIVE_SWITCH_FILE": "' +
        switch.as_posix() + '"}}}', encoding="utf-8")
    monkeypatch.delenv("NIBLIT_TRADE_LIVE_SWITCH_FILE", raising=False)
    monkeypatch.setenv("NIBLIT_RUNTIME_CONFIG", str(descriptor))
    from app.trading import trade_executor
    assert trade_executor.live_switch_enabled() is True
    switch.write_text('{"enabled": false}', encoding="utf-8")
    assert trade_executor.live_switch_enabled() is False
    # Explicit env still overrides the descriptor.
    other = tmp_path / "other.json"
    other.write_text('{"enabled": true}', encoding="utf-8")
    monkeypatch.setenv("NIBLIT_TRADE_LIVE_SWITCH_FILE", str(other))
    assert trade_executor.live_switch_enabled() is True


def test_over_cap_lots_refused_before_send(broker):
    payload = _payload("demo", volume=0.02)
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "max_lots_cap"
    assert broker.mt5.sent == []
    assert broker.engine.rows[0]["result"] == "refused"
    assert broker.engine.rows[0]["detail"].find("max_lots_cap") >= 0


def test_open_position_cap_refused_before_send(broker):
    broker.mt5.positions.append(SimpleNamespace(ticket=777, symbol="BTCUSDm", volume=0.01))
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(_payload("demo"), mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "max_open_positions_cap"
    assert broker.mt5.sent == []


def test_missing_core_approval_refused_before_terminal(broker):
    payload = _payload("demo")
    payload["approval_id"] = ""
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "core_approval_and_trace_required"
    assert broker.mt5.initialised is False
    # Core refused consumption (for example missing approval) also stops before send.
    payload = _payload("demo")
    broker.client.refuse_consume = "approval_digest_mismatch"
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "approval_digest_mismatch"
    assert broker.mt5.sent == []


def test_reused_core_approval_refused_before_send(broker):
    broker.client.refuse_consume = "already_consumed"
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(_payload("demo"), mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "already_consumed"
    assert broker.mt5.sent == []
    assert broker.engine.rows[0]["result"] == "refused"


def test_replay_second_dispatch_with_same_trace_is_refused(broker):
    payload = _payload("demo")
    first = dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert first["dispatched"] is True
    # Clear the fake open position so replay reaches Core consumption again.
    broker.mt5.positions.clear()
    with pytest.raises(TradeExecutorError) as exc:
        dispatch_trade(payload, mt5=broker.mt5, client=broker.client, engine=broker.engine)
    assert exc.value.code == "already_consumed"
    assert len(broker.mt5.sent) == 1
