from __future__ import annotations

import json

import pytest

from app.persistence.journal_store import JournalError, JournalStore
from app.trading.governed_pipeline import (
    Candle,
    EvidenceRejected,
    EvidenceSignalStage,
    GovernedTradingPipeline,
    PaperBrokerAdapter,
    RiskArmingGate,
    RiskPolicy,
    RiskSnapshot,
    TIMEFRAME_ORDER,
    TIMEFRAME_SECONDS,
    canonical_symbol,
)


NOW = 10_000.0


def candles(*, age: float = 2.0, direction: str = "long", symbol: str = "BTC/USDT"):
    result = []
    for timeframe in TIMEFRAME_ORDER:
        duration = TIMEFRAME_SECONDS[timeframe]
        opened_at = NOW - age - duration
        closed_at = NOW - age
        open_price = 100.0
        close_price = 101.0 if direction == "long" else 99.0
        result.append(Candle(
            symbol=symbol,
            timeframe=timeframe,
            opened_at=opened_at,
            closed_at=closed_at,
            open=open_price,
            high=max(open_price, close_price) + 1.0,
            low=min(open_price, close_price) - 1.0,
            close=close_price,
            volume=10.0,
            is_closed=True,
        ))
    return result


def policy(**overrides):
    values = {"allowed_symbols": ("BTCUSDT",)}
    values.update(overrides)
    return RiskPolicy(**values)


def snapshot(**overrides):
    values = {
        "equity": 10_000.0,
        "daily_pnl": 0.0,
        "open_positions": 0,
        "aggregate_risk_fraction": 0.005,
    }
    values.update(overrides)
    return RiskSnapshot(**values)


def test_canonical_symbol_normalises_fx_and_crypto_separators():
    assert canonical_symbol("eur/usd") == "EURUSD"
    assert canonical_symbol("btc_usdt") == "BTCUSDT"
    assert canonical_symbol("BTC-USDT") == "BTCUSDT"


def test_signal_requires_all_five_closed_timeframes_and_is_deterministic():
    stage = EvidenceSignalStage()
    supplied = candles()
    first = stage.evaluate(supplied, now=NOW)
    second = stage.evaluate(supplied, now=NOW)

    assert first.direction == "long"
    assert first.symbol == "BTCUSDT"
    assert first.algorithm_version == "niblit.closed-ohlcv-signal/1"
    assert first.dataset_digest == second.dataset_digest
    assert first.feature_digest == second.feature_digest
    assert first.signal_id == second.signal_id
    assert set(first.features) == set(TIMEFRAME_ORDER)


def test_stale_closed_candle_is_rejected():
    stage = EvidenceSignalStage()
    supplied = candles(age=2.0)
    supplied[0] = Candle(**{
        **supplied[0].__dict__,
        "opened_at": NOW - 120.0 - TIMEFRAME_SECONDS["1m"],
        "closed_at": NOW - 120.0,
    })

    with pytest.raises(EvidenceRejected) as caught:
        stage.evaluate(supplied, now=NOW)

    assert caught.value.code == "candle_stale"
    assert "1m" in caught.value.detail


def test_open_candle_is_rejected():
    supplied = candles()
    supplied[0] = Candle(**{**supplied[0].__dict__, "is_closed": False})

    with pytest.raises(EvidenceRejected, match="candle_not_closed"):
        EvidenceSignalStage().evaluate(supplied, now=NOW)


def test_missing_timeframe_is_rejected():
    with pytest.raises(EvidenceRejected, match="timeframes_missing"):
        EvidenceSignalStage().evaluate(candles()[:-1], now=NOW)


@pytest.mark.parametrize(
    ("risk", "state", "expected"),
    [
        (0.01, snapshot(), "per_trade_risk_limit_exceeded"),
        (0.004, snapshot(aggregate_risk_fraction=0.018), "aggregate_risk_limit_exceeded"),
        (0.001, snapshot(daily_pnl=-250.0), "daily_loss_circuit_breaker"),
        (0.001, snapshot(open_positions=3), "max_positions_reached"),
        (0.001, snapshot(), "symbol_not_allowlisted"),
    ],
)
def test_risk_gate_enforces_trade_aggregate_daily_positions_and_allowlist(risk, state, expected):
    signal = EvidenceSignalStage().evaluate(candles(), now=NOW)
    active_policy = policy()
    if expected == "symbol_not_allowlisted":
        signal = EvidenceSignalStage().evaluate(candles(symbol="ETH/USDT"), now=NOW)

    decision = RiskArmingGate().evaluate(
        signal, state, active_policy,
        requested_risk_fraction=risk, now=NOW,
    )

    assert decision.approved is False
    assert expected in decision.reasons


def test_paper_pipeline_emits_signal_risk_intent_and_outcome_to_hash_chain(tmp_path):
    journal = JournalStore(tmp_path / "paper-ledger")
    pipeline = GovernedTradingPipeline(journal)
    result = pipeline.run(
        candles(),
        snapshot(),
        policy(),
        quantity=0.1,
        requested_risk_fraction=0.003,
        now=NOW,
    )

    assert result.signal is not None
    assert result.risk_decision is not None and result.risk_decision.approved
    assert result.intent is not None and result.intent.execution_mode == "paper"
    assert result.outcome.status == "paper_filled"
    assert result.outcome.paper is True
    assert result.outcome.filled_quantity == pytest.approx(0.1)
    assert journal.verify()["valid"] is True

    records = [json.loads(line) for line in journal.journal_path.read_text(encoding="utf-8").splitlines()]
    assert [record["kind"] for record in records] == [
        "trading.signal",
        "trading.risk_decision",
        "trading.order_intent",
        "trading.outcome",
    ]
    assert all(records[index]["prev_hash"] == records[index - 1]["record_hash"] for index in range(1, len(records)))


def test_stale_evidence_is_audited_and_never_reaches_risk_or_execution(tmp_path):
    journal = JournalStore(tmp_path / "stale-ledger")
    result = GovernedTradingPipeline(journal).run(
        candles(age=120.0),
        snapshot(),
        policy(),
        quantity=0.1,
        requested_risk_fraction=0.003,
        now=NOW,
    )

    assert result.signal is None
    assert result.risk_decision is None
    assert result.intent is None
    assert result.outcome.status == "evidence_rejected"
    assert result.outcome.reason == "candle_stale"
    records = [json.loads(line) for line in journal.journal_path.read_text(encoding="utf-8").splitlines()]
    assert [record["kind"] for record in records] == ["trading.evidence_rejected", "trading.outcome"]


class FakeLiveAdapter:
    is_live = True

    def __init__(self):
        self.calls = 0

    def submit(self, intent):
        self.calls += 1
        return {"status": "test_live_adapter_called", "paper": False, "order_id": "fake-live"}


def test_live_mode_is_blocked_without_explicit_arming_even_with_adapter(tmp_path):
    adapter = FakeLiveAdapter()
    result = GovernedTradingPipeline(JournalStore(tmp_path / "live-unarmed"), broker=adapter).run(
        candles(),
        snapshot(),
        policy(execution_mode="live", live_armed=False, live_permitted=True),
        quantity=0.1,
        requested_risk_fraction=0.003,
        now=NOW,
    )

    assert result.risk_decision is not None and not result.risk_decision.approved
    assert "live_not_armed_and_permitted" in result.risk_decision.reasons
    assert result.intent is None
    assert adapter.calls == 0


def test_live_mode_stays_blocked_without_a_live_adapter_even_if_flags_are_set(tmp_path):
    result = GovernedTradingPipeline(JournalStore(tmp_path / "live-no-adapter")).run(
        candles(),
        snapshot(),
        policy(execution_mode="live", live_armed=True, live_permitted=True),
        quantity=0.1,
        requested_risk_fraction=0.003,
        now=NOW,
    )

    assert result.risk_decision is not None and not result.risk_decision.approved
    assert "live_executor_unavailable" in result.risk_decision.reasons
    assert result.intent is None
    assert result.outcome.status == "risk_rejected"


def test_paper_adapter_refuses_live_order_intent():
    from app.trading.governed_pipeline import OrderIntent

    intent = OrderIntent(
        client_order_id="x", signal_id="s", symbol="BTCUSDT", side="long",
        quantity=0.1, reference_price=100.0, requested_risk_fraction=0.001,
        execution_mode="live",
    )
    with pytest.raises(ValueError, match="refuses non-paper"):
        PaperBrokerAdapter().submit(intent)


def test_tampered_audit_chain_fails_closed_before_new_signal(tmp_path):
    journal = JournalStore(tmp_path / "tampered-ledger")
    journal.append("test.seed", {"value": 1})
    journal.journal_path.write_text(
        journal.journal_path.read_text(encoding="utf-8").replace('"value":1', '"value":2'),
        encoding="utf-8",
    )

    with pytest.raises(JournalError, match="trading_audit_integrity_failure"):
        GovernedTradingPipeline(journal).run(
            candles(),
            snapshot(),
            policy(),
            quantity=0.1,
            requested_risk_fraction=0.003,
            now=NOW,
        )
