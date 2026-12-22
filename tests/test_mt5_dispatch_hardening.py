from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.trading import mt5_dispatch as md
from app.trading.executor_core_client import CoreExecutorClient, CoreExecutorRefused
from app.trading.mt5_governance import HARD_MAX_POSITIONS, HARD_MAX_VOLUME


def _core_grant(mutation: str = "demo.order.submit"):
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    expiry = time.time() + 60
    binding = "a" * 64

    def fake_post(path, body):
        if path.endswith("/consume"):
            return {
                "consumed": True, "approval_id": "core-approved",
                "trace_id": "trace-1", "lease_id": body["lease_id"],
                "lease_consumed": True, "mutation": mutation,
                "binding_digest": binding, "lease_expires_at": expiry,
            }
        return {
            "lease_id": "core-lease", "approval_id": "core-approved",
            "trace_id": "trace-1", "mutation": mutation,
            "owner_identity": "test", "binding_digest": binding,
            "expires_at": expiry,
        }

    client._post = fake_post
    lease = client.acquire(
        trace_id="trace-1", owner_identity="test", approval_id="core-approved",
        mutation=mutation,
    )
    consumed = client.consume(
        approval_id="core-approved", ticket={}, trace_id="trace-1",
        lease_id="core-lease", owner_identity="test", mutation=mutation,
    )
    return client.execution_grant(consumed, lease, "trace-1")


class FakeMT5:
    def __init__(self, *, retcode: int = 10009, trade_mode: int = 4):
        self.retcode = retcode
        self.trade_mode = trade_mode
        self.sent: list[dict] = []
        self.checked: list[dict] = []
        self.selected: list[str] = []

    def symbol_info(self, symbol):
        if symbol != "ETHUSDm":
            return None
        return SimpleNamespace(
            visible=True,
            trade_mode=self.trade_mode,
            volume_step=0.01,
            volume_min=0.01,
            volume_max=50.0,
            point=0.01,
            digits=2,
            trade_stops_level=0,
            filling_mode=1,
        )

    def symbol_select(self, symbol, enable):
        self.selected.append(symbol)
        return True

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(ask=2500.10, bid=2500.00)

    def positions_get(self):
        return []

    def order_check(self, request):
        self.checked.append(dict(request))
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent.append(dict(request))
        return SimpleNamespace(
            retcode=self.retcode,
            order=11,
            deal=12,
            volume=request["volume"],
            price=request["price"],
            comment="ok" if self.retcode in md.ALLOWED_RETCODES else "rejected",
        )


def base_request(**overrides):
    request = {
        "symbol": "ETHUSDm",
        "side": "buy",
        "volume": 0.02,
        "stop_loss": 2490.00,
        "take_profit": 2520.00,
        "deviation": 20,
    }
    request.update(overrides)
    return request


def test_builds_a_broker_request_from_terminal_state():
    built = md.build_order_request(FakeMT5(), base_request())
    assert built["symbol"] == "ETHUSDm"
    assert built["volume"] == 0.02
    assert built["type"] == md.ORDER_TYPE_BUY
    assert built["price"] == 2500.10
    assert built["sl"] == 2490.00
    assert built["tp"] == 2520.00
    assert built["deviation"] == 20
    assert built["type_filling"] == 1
    assert built["comment"] == "niblit-governed"


def test_missing_stop_loss_is_refused():
    request = base_request()
    request.pop("stop_loss")
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), request)
    assert exc.value.code == "stop_loss_required"


def test_missing_take_profit_is_refused():
    request = base_request()
    request.pop("take_profit")
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), request)
    assert exc.value.code == "take_profit_required"


def test_take_profit_must_be_on_the_winning_side():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(take_profit=2400.0))
    assert exc.value.code == "take_profit_wrong_side"


def test_pinned_price_inside_deviation_is_used():
    built = md.build_order_request(FakeMT5(), base_request(price=2500.20))
    assert built["price"] == 2500.20


def test_pinned_price_outside_deviation_is_refused():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(price=2501.00))
    assert exc.value.code == "order_price_out_of_range"


def test_protected_ticket_is_refused_before_the_terminal():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(position_id="622748453"))
    assert exc.value.code == "protected_position"


def test_unknown_symbol_is_refused():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(symbol="UNKNOWN"))
    assert exc.value.code == "symbol_unknown"


def test_volume_must_be_on_the_broker_step():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(volume=0.023))
    assert exc.value.code == "volume_not_on_step"


def test_stop_must_be_on_the_losing_side():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(stop_loss=2600.0))
    assert exc.value.code == "stop_loss_wrong_side"


def test_stop_must_clear_the_spread():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(stop_loss=2500.08))
    assert exc.value.code == "stop_loss_too_close"


def test_deviation_is_bounded():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(), base_request(deviation=10000))
    assert exc.value.code == "deviation_out_of_range"


def test_non_full_trade_mode_is_refused():
    with pytest.raises(md.DispatchRefused) as exc:
        md.build_order_request(FakeMT5(trade_mode=0), base_request())
    assert exc.value.code == "symbol_not_fully_tradable"


def test_precheck_validates_without_sending():
    fake = FakeMT5()
    assert md.precheck(fake, base_request()) is True
    assert fake.sent == []


def test_dispatch_without_core_authority_is_refused_before_broker_call():
    fake = FakeMT5()
    with pytest.raises(md.DispatchRefused) as exc:
        md.dispatch(fake, base_request())
    assert exc.value.code == "core_execution_grant_required"
    assert fake.checked == []
    assert fake.sent == []


def test_dispatch_reports_a_refused_retcode():
    with pytest.raises(md.DispatchRefused) as exc:
        md.dispatch(FakeMT5(retcode=10016), base_request(), core_grant=_core_grant())
    assert exc.value.code == "order_send_refused:10016"


def test_dispatch_returns_a_sanitized_result_for_an_allowed_retcode():
    result = md.dispatch(FakeMT5(retcode=10009), base_request(), core_grant=_core_grant())
    assert result["ok"] is True
    assert result["retcode"] == 10009
    assert result["order"] == 11
    assert result["trace_id"] == "trace-1"
    assert result["core_approval_id"] == "core-approved"
    assert result["core_lease_id"] == "core-lease"


def test_operator_volume_cap_is_enforced():
    fake = FakeMT5()
    with pytest.raises(md.DispatchRefused) as exc:
        md.precheck(fake, base_request(volume=HARD_MAX_VOLUME + 0.01))
    assert exc.value.code == "operator_cap_max_volume"
    assert f"max_volume={HARD_MAX_VOLUME:.2f}" in exc.value.detail
    assert fake.sent == []


def test_operator_position_cap_uses_live_broker_state():
    fake = FakeMT5()
    fake.positions_get = lambda: [object() for _ in range(HARD_MAX_POSITIONS)]
    with pytest.raises(md.DispatchRefused) as exc:
        md.precheck(fake, base_request())
    assert exc.value.code == "operator_cap_max_positions"
    assert f"max_positions={HARD_MAX_POSITIONS}" in exc.value.detail


def test_unreadable_broker_position_state_fails_closed():
    fake = FakeMT5()
    fake.positions_get = lambda: None
    with pytest.raises(md.DispatchRefused) as exc:
        md.precheck(fake, base_request())
    assert exc.value.code == "operator_cap_max_positions_unverifiable"
    assert f"max_positions={HARD_MAX_POSITIONS}" in exc.value.detail


def test_core_grant_cannot_be_forged_from_unverified_response_dicts():
    client = CoreExecutorClient(token="test-cloud-executor-token-" + "x" * 40)
    with pytest.raises(CoreExecutorRefused, match="core_execution_grant_invalid"):
        client.execution_grant(
            {"consumed": True, "approval_id": "fake", "trace_id": "trace"},
            {"lease_id": "fake-lease", "trace_id": "trace"},
            "trace",
        )


def test_expired_core_grant_is_refused_before_broker_call():
    fake = FakeMT5()
    grant = replace(_core_grant(), expires_at=time.time() - 1)
    with pytest.raises(md.DispatchRefused) as exc:
        md.dispatch(fake, base_request(), core_grant=grant)
    assert exc.value.code == "lease_expired"
    assert fake.checked == []
    assert fake.sent == []


def test_core_grant_for_another_mutation_is_refused_before_broker_call():
    fake = FakeMT5()
    grant = replace(_core_grant(), mutation="demo.position.close")
    with pytest.raises(md.DispatchRefused) as exc:
        md.dispatch(fake, base_request(), core_grant=grant)
    assert exc.value.code == "lease_mutation_mismatch"
    assert fake.checked == []
    assert fake.sent == []
