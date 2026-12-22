"""R16.2 Stage II-F — cost completeness policy and USDJPY tick reconciliation.

Two questions are pinned here.

1. **Costs.** Cloud has no authoritative source for commission per lot or
   financing per lot per day: the demo gateway's symbol record carries swap
   rates but no commission schedule, and MT5 does not publish one through the
   read-only APIs already used. The risk policy is therefore explicit: the cost
   record stays ``incomplete`` and names the missing inputs, values are never
   assumed to be zero, and an operator-supplied schedule is used only when it
   carries a source label.

2. **The two USDJPY tick values.** ``0.6280224`` and ``0.6281446491498062`` are
   not competing readings of the same instant. Both are the same formula
   (``contract_size * tick_size / quote_price``) at two USDJPY prices, 159.230
   and 159.199. The reconciliation records the implied price of each instead of
   choosing one; a gateway readback that carries its own tick time is required
   to settle which observation is current.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.execution.local_simulator import reset_local_simulator
from app.execution.sim_instruments import (
    TICK_VALUE_FORMULA,
    implied_quote_price,
    simulate_spec,
    tick_value_evidence,
)
from app.main import create_app
from app.trading import auth
from app.trading.pretrade_risk import reset_pretrade_risk_engine

TOKEN = "c" * 48
HEADERS = {"Authorization": "Bearer " + TOKEN}
USDJPY_CONTRACT = 100_000.0
USDJPY_TICK = 0.001

TICK_VALUE_R16_1 = 0.6280224
TICK_VALUE_STAGE_I = 0.6281446491498062


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(auth.TRADING_TOKEN_ENV, TOKEN)
    reset_local_simulator()
    reset_pretrade_risk_engine()
    yield TestClient(create_app())
    reset_local_simulator()
    reset_pretrade_risk_engine()


def permit(client, *, stop_loss=1.08600):
    quote = client.post(
        "/trading/sim/quote",
        headers=HEADERS,
        json={"symbol": "EURUSDm", "bid": 1.08692, "ask": 1.08700},
    )
    assert quote.status_code == 200
    response = client.post(
        "/trading/sim/pretrade",
        headers=HEADERS,
        json={"symbol": "EURUSDm", "side": "long", "volume": 0.02, "stop_loss": stop_loss,
              "volatility_atr_price": 0.00018, "volatility_measure": "atr14_5m",
              "volatility_source": "test_bars", "volatility_observed_at": time.time()},
    )
    return response.json()["permit"]


class TestCostPolicy:
    def test_default_cost_record_is_incomplete_and_never_zero_commission(self, client):
        record = permit(client)["costs"]
        assert record["status"] == "incomplete"
        assert "commission_per_lot" in record["missing"]
        assert "financing_per_lot_per_day" in record["missing"]
        assert record["commission_cost"] is None
        assert record["financing_cost"] is None
        # The spread is known and is still reported; only the unknown parts are absent.
        assert record["spread_cost"] > 0

    def test_operator_schedule_without_a_source_label_is_ignored(self, client, monkeypatch):
        monkeypatch.setenv("NIBLIT_SIM_COMMISSION_PER_LOT", "3.5")
        monkeypatch.setenv("NIBLIT_SIM_FINANCING_PER_LOT_PER_DAY", "0.25")
        record = permit(client)["costs"]
        assert record["status"] == "incomplete"
        assert record["commission_cost"] is None

    def test_labelled_schedule_is_used_and_recorded_complete(self, client, monkeypatch):
        monkeypatch.setenv("NIBLIT_SIM_COST_SOURCE", "operator:exness-demo-commission-schedule")
        monkeypatch.setenv("NIBLIT_SIM_COMMISSION_PER_LOT", "3.5")
        monkeypatch.setenv("NIBLIT_SIM_FINANCING_PER_LOT_PER_DAY", "0.25")
        record = permit(client)["costs"]
        assert record["status"] == "complete"
        assert record["commission_cost"] == pytest.approx(0.07)  # 3.5 * 0.02 lots
        assert record["financing_cost"] == pytest.approx(0.005)  # 0.25 * 0.02 lots
        assert record["missing"] == []

    def test_complete_cost_requirement_blocks_the_permit(self, client, monkeypatch):
        monkeypatch.setenv("NIBLIT_SIM_REQUIRE_COMPLETE_COSTS", "1")
        record = permit(client)
        assert record["permitted"] is False
        assert record["reason"] == "cost_input_unavailable"
        assert record["execution_authorized"] is False

    def test_complete_cost_requirement_passes_with_a_labelled_schedule(self, client, monkeypatch):
        monkeypatch.setenv("NIBLIT_SIM_REQUIRE_COMPLETE_COSTS", "1")
        monkeypatch.setenv("NIBLIT_SIM_COST_SOURCE", "operator:exness-demo-commission-schedule")
        monkeypatch.setenv("NIBLIT_SIM_COMMISSION_PER_LOT", "3.5")
        monkeypatch.setenv("NIBLIT_SIM_FINANCING_PER_LOT_PER_DAY", "0.25")
        assert permit(client)["permitted"] is True

    def test_negative_schedule_value_is_refused_not_absolutised(self, client, monkeypatch):
        monkeypatch.setenv("NIBLIT_SIM_COST_SOURCE", "operator:bad-schedule")
        monkeypatch.setenv("NIBLIT_SIM_COMMISSION_PER_LOT", "-3.5")
        record = permit(client)["costs"]
        assert record["commission_cost"] is None
        assert "commission_per_lot" in record["missing"]


class TestUsdjpyTickReconciliation:
    def test_both_values_are_the_same_formula_at_different_prices(self):
        first = implied_quote_price(
            TICK_VALUE_R16_1, contract_size=USDJPY_CONTRACT, tick_size=USDJPY_TICK
        )
        second = implied_quote_price(
            TICK_VALUE_STAGE_I, contract_size=USDJPY_CONTRACT, tick_size=USDJPY_TICK
        )
        assert first == pytest.approx(159.230, abs=0.001)
        assert second == pytest.approx(159.199, abs=0.001)
        # Same instrument, same contract: a price-basis difference, not identity.
        assert abs(second - first) < 1.0

    def test_recorded_value_reproduces_at_its_own_price(self):
        spec = simulate_spec("USDJPYm")
        assert spec.contract_size == USDJPY_CONTRACT
        assert spec.tick_size == USDJPY_TICK
        price = implied_quote_price(
            spec.tick_value, contract_size=spec.contract_size, tick_size=spec.tick_size
        )
        assert spec.contract_size * spec.tick_size / price == pytest.approx(spec.tick_value)

    def test_evidence_block_names_the_formula_and_provenance(self):
        evidence = tick_value_evidence(
            TICK_VALUE_STAGE_I, contract_size=USDJPY_CONTRACT, tick_size=USDJPY_TICK
        )
        assert evidence["formula"] == TICK_VALUE_FORMULA
        assert evidence["implied_quote_price"] == pytest.approx(159.199, abs=0.001)
        assert evidence["source"].startswith("r16.1:metatrader5")
        assert evidence["observed_at"] > 0

    def test_non_positive_readings_are_refused(self):
        with pytest.raises(ValueError):
            implied_quote_price(0.0, contract_size=USDJPY_CONTRACT, tick_size=USDJPY_TICK)
