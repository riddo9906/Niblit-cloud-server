"""R16 Phase 1 — GGUF validation must fail closed.

Every failure mode is expected to produce ``approved=False`` with an explicit
``status``: missing model, missing evidence, malformed or unrecognised
responses, inference errors and timeouts.
"""

from __future__ import annotations

import json
import time
import types

import pytest

from app.trading import gguf_validator as gv
from app.trading.gguf_validator import GGUFValidator
from app.trading.models import (
    Candle,
    MarketSnapshot,
    MarketState,
    PortfolioState,
    RiskAssessment,
    TradeProposal,
)


# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def proposal() -> TradeProposal:
    return TradeProposal(
        symbol="BTC/USDT",
        side="long",
        entry_price=50000.0,
        stop_loss=49000.0,
        take_profit=55000.0,
        expected_risk_reward=2.0,
        confidence=0.75,
    )


@pytest.fixture
def snapshot() -> MarketSnapshot:
    return MarketSnapshot(
        symbol="BTC/USDT",
        timeframe="1h",
        candles=(Candle(1000.0, 49500.0, 50500.0, 49000.0, 50000.0, 1200.0),),
        bid_ask_spread=2.0,
        atr=400.0,
    )


@pytest.fixture
def state() -> MarketState:
    return MarketState(symbol="BTC/USDT", regime="trending", trend="bullish", confidence=0.7)


@pytest.fixture
def portfolio() -> PortfolioState:
    return PortfolioState(total_equity=10000.0, available_capital=8000.0, daily_pnl=50.0)


class _Response:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModel:
    """Minimal stand-in for ModelManager."""

    def __init__(self, behaviour=None, delay: float = 0.0) -> None:
        self._behaviour = behaviour
        self._delay = delay
        self.calls = 0

    def get_active_model_id(self):
        return "fake-gguf-model"

    def chat(self, **kwargs):
        self.calls += 1
        if self._delay:
            time.sleep(self._delay)
        if isinstance(self._behaviour, Exception):
            raise self._behaviour
        if callable(self._behaviour):
            return self._behaviour()
        if self._behaviour is None:
            return _Response("{}")
        return _Response(str(self._behaviour))


def _validator(model=None) -> GGUFValidator:
    validator = GGUFValidator()
    validator._model_manager = model
    return validator


def _json(**fields) -> str:
    return json.dumps(fields)


def _valid_payload(**overrides) -> dict:
    payload = {
        "approve": True,
        "confidence": 0.8,
        "risk_level": "low",
        "warnings": [],
        "reason": "aligned with trend",
    }
    payload.update(overrides)
    return payload


# ── unavailable model ────────────────────────────────────────────────────────


def test_unavailable_model_manager_rejects(proposal, snapshot, state, portfolio):
    validator = _validator()
    validator._get_model = lambda: None  # type: ignore[method-assign]

    result = validator.validate(proposal, snapshot, state, portfolio)

    assert result.approved is False
    assert result.status == gv.STATUS_MODEL_UNAVAILABLE
    assert "local_model_unavailable" in result.warnings


def test_unresolvable_active_model_rejects(proposal, snapshot, state, portfolio):
    class Broken(_FakeModel):
        def get_active_model_id(self):
            raise RuntimeError("model registry offline")

    result = _validator(Broken()).validate(proposal, snapshot, state, portfolio)

    assert result.approved is False
    assert result.status == gv.STATUS_MODEL_UNAVAILABLE
    assert "active_model_unresolved" in result.warnings


def test_no_active_model_rejects(proposal, snapshot, state, portfolio):
    class NoModel(_FakeModel):
        def get_active_model_id(self):
            return None

    result = _validator(NoModel()).validate(proposal, snapshot, state, portfolio)

    assert result.approved is False
    assert result.status == gv.STATUS_MODEL_UNAVAILABLE
    assert "no_active_model" in result.warnings


# ── missing evidence ─────────────────────────────────────────────────────────


def test_missing_snapshot_rejects_without_inference(proposal, state, portfolio):
    model = _FakeModel(_json(**_valid_payload()))
    result = _validator(model).validate(proposal, None, state, portfolio)

    assert result.approved is False
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:market_snapshot" in result.warnings
    assert model.calls == 0


def test_missing_state_rejects(proposal, snapshot, portfolio):
    result = _validator(_FakeModel()).validate(proposal, snapshot, None, portfolio)
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:market_state" in result.warnings


def test_missing_portfolio_rejects(proposal, snapshot, state):
    result = _validator(_FakeModel()).validate(proposal, snapshot, state, None)
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:portfolio_state" in result.warnings


def test_zero_equity_portfolio_is_missing_evidence(proposal, snapshot, state):
    result = _validator(_FakeModel()).validate(
        proposal, snapshot, state, PortfolioState(total_equity=0.0)
    )
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:portfolio_state.total_equity" in result.warnings


def test_snapshot_without_candles_rejects(proposal, state, portfolio):
    empty = MarketSnapshot(symbol="BTC/USDT", timeframe="1h")
    result = _validator(_FakeModel()).validate(proposal, empty, state, portfolio)
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:market_snapshot.candles" in result.warnings


def test_invalid_proposal_is_missing_evidence(snapshot, state, portfolio):
    broken = TradeProposal(
        symbol="", side="sideways", entry_price=0.0, stop_loss=0.0, take_profit=0.0
    )
    result = _validator(_FakeModel()).validate(broken, snapshot, state, portfolio)
    assert result.status == gv.STATUS_MISSING_EVIDENCE
    assert any(w.startswith("missing:trade_proposal") for w in result.warnings)


# ── malformed / unrecognised responses ───────────────────────────────────────


def test_malformed_json_rejects(proposal, snapshot, state, portfolio):
    result = _validator(_FakeModel("approve: yes!")).validate(proposal, snapshot, state, portfolio)
    assert result.approved is False
    assert result.status == gv.STATUS_PARSE_ERROR
    assert "validation_parse_error" in result.warnings


def test_non_object_json_rejects(proposal, snapshot, state, portfolio):
    result = _validator(_FakeModel("[1, 2, 3]")).validate(proposal, snapshot, state, portfolio)
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "response_not_object" in result.warnings


def test_missing_approve_field_rejects(proposal, snapshot, state, portfolio):
    result = _validator(_FakeModel(_json(confidence=0.9, risk_level="low"))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "approve_not_boolean" in result.warnings


@pytest.mark.parametrize("bad_approve", ["yes", 1, None, "true"])
def test_non_boolean_approve_rejects(proposal, snapshot, state, portfolio, bad_approve):
    payload = _valid_payload(approve=bad_approve)
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "approve_not_boolean" in result.warnings


@pytest.mark.parametrize("bad_confidence", [-0.1, 1.5, "0.9", None, True])
def test_invalid_confidence_rejects(proposal, snapshot, state, portfolio, bad_confidence):
    payload = _valid_payload(confidence=bad_confidence)
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "confidence_invalid" in result.warnings


def test_unrecognised_risk_level_rejects(proposal, snapshot, state, portfolio):
    payload = _valid_payload(risk_level="catastrophic")
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "risk_level_unrecognised" in result.warnings


def test_non_list_warnings_rejects(proposal, snapshot, state, portfolio):
    payload = _valid_payload(warnings="looks fine")
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "warnings_not_list" in result.warnings


def test_non_string_reason_rejects(proposal, snapshot, state, portfolio):
    payload = _valid_payload(reason=42)
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "reason_not_string" in result.warnings


def test_response_without_text_rejects(proposal, snapshot, state, portfolio):
    result = _validator(_FakeModel(lambda: types.SimpleNamespace(text=None))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.status == gv.STATUS_INVALID_RESPONSE
    assert "response_content_not_text" in result.warnings


# ── inference failure and timeout ────────────────────────────────────────────


def test_inference_exception_rejects(proposal, snapshot, state, portfolio):
    result = _validator(_FakeModel(RuntimeError("llama_decode returned -1"))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.approved is False
    assert result.status == gv.STATUS_INFERENCE_ERROR
    assert "validation_inference_error" in result.warnings
    assert "RuntimeError" in result.warnings


def test_timeout_rejects(proposal, snapshot, state, portfolio, monkeypatch):
    monkeypatch.setattr(gv, "_inference_timeout", lambda: 0.05)
    result = _validator(_FakeModel(_json(**_valid_payload()), delay=0.4)).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.approved is False
    assert result.status == gv.STATUS_TIMEOUT
    assert "validation_timeout" in result.warnings


# ── valid responses ──────────────────────────────────────────────────────────


def test_valid_approval_is_accepted_and_traceable(proposal, snapshot, state, portfolio):
    model = _FakeModel(_json(**_valid_payload()))
    result = _validator(model).validate(proposal, snapshot, state, portfolio)

    assert model.calls == 1
    assert result.approved is True
    assert result.status == gv.STATUS_APPROVED
    assert result.model_id == "fake-gguf-model"
    assert result.evidence == (
        "market_snapshot",
        "market_state",
        "portfolio_state",
        "trade_proposal",
    )
    assert result.confidence == pytest.approx(0.8)


def test_fenced_json_approval_is_accepted(proposal, snapshot, state, portfolio):
    fenced = "```json\n" + _json(**_valid_payload()) + "\n```"
    result = _validator(_FakeModel(fenced)).validate(proposal, snapshot, state, portfolio)
    assert result.approved is True


def test_model_rejection_is_respected(proposal, snapshot, state, portfolio):
    payload = _valid_payload(approve=False, confidence=0.7, reason="regime conflict")
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.approved is False
    assert result.status == gv.STATUS_MODEL_REJECTED
    assert result.reason == "regime conflict"


def test_low_confidence_approval_is_rejected(proposal, snapshot, state, portfolio):
    payload = _valid_payload(confidence=0.35)
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.approved is False
    assert result.status == gv.STATUS_CONFIDENCE_TOO_LOW
    assert "approval_confidence_below_threshold" in result.warnings


def test_critical_risk_approval_is_rejected(proposal, snapshot, state, portfolio):
    payload = _valid_payload(risk_level="critical")
    result = _validator(_FakeModel(json.dumps(payload))).validate(
        proposal, snapshot, state, portfolio
    )
    assert result.approved is False
    assert result.status == gv.STATUS_CRITICAL_RISK
    assert result.risk_level == "critical"


def test_every_outcome_is_recorded_in_history(proposal, snapshot, state, portfolio):
    validator = _validator(_FakeModel("not json"))
    validator.validate(proposal, snapshot, state, portfolio)
    history = validator.get_history()
    assert history[-1].status == gv.STATUS_PARSE_ERROR
    assert history[-1].approved is False


# ── pipeline integration: a failed validator cannot create an approved intent ─


def test_pipeline_blocks_intent_when_validation_stage_fails(monkeypatch, proposal):
    from app.trading import lean_bridge, market_adapter, market_intelligence, risk_engine
    from app.trading.pipeline import TradingPipeline

    candles = tuple(
        Candle(1000.0 + i * 3600, 100.0, 105.0, 99.0, 102.0, 1000.0) for i in range(105)
    )
    snapshot = MarketSnapshot(symbol="TEST/USDT", timeframe="1h", candles=candles)

    monkeypatch.setattr(
        market_adapter,
        "get_market_data_adapter",
        lambda: types.SimpleNamespace(get_snapshot=lambda symbol, timeframe: snapshot),
    )
    monkeypatch.setattr(
        market_intelligence,
        "get_market_intelligence",
        lambda: types.SimpleNamespace(analyze=lambda snap: MarketState(symbol="TEST/USDT")),
    )
    monkeypatch.setattr(
        lean_bridge,
        "get_lean_bridge",
        lambda: types.SimpleNamespace(evaluate=lambda snap, st: [proposal]),
    )

    class FailingValidator:
        def validate(self, *args, **kwargs):
            raise RuntimeError("validator offline")

    monkeypatch.setattr(gv, "get_gguf_validator", lambda: FailingValidator())
    monkeypatch.setattr(
        risk_engine,
        "get_risk_engine",
        lambda: types.SimpleNamespace(
            get_portfolio=lambda: PortfolioState(total_equity=10000.0, available_capital=8000.0),
            assess=lambda p, port: RiskAssessment(allowed=True, recommended_stake=250.0),
        ),
    )

    result = TradingPipeline().run_cycle("TEST/USDT", "1h")

    assert result["stages"]["gguf_validation"]["status"] == "error"
    assert result["stages"]["trade_intent"]["status"] == "blocked"
    assert result["stages"]["trade_intent"]["approved"] is False
    assert result["stages"]["freqtrade"]["status"] == "skipped"


def test_pipeline_blocks_intent_when_risk_stage_fails(monkeypatch, proposal, snapshot, state):
    from app.trading import gguf_validator as validator_module
    from app.trading import lean_bridge, market_adapter, market_intelligence, risk_engine
    from app.trading.pipeline import TradingPipeline

    monkeypatch.setattr(
        market_adapter,
        "get_market_data_adapter",
        lambda: types.SimpleNamespace(get_snapshot=lambda symbol, timeframe: snapshot),
    )
    monkeypatch.setattr(
        market_intelligence,
        "get_market_intelligence",
        lambda: types.SimpleNamespace(analyze=lambda snap: state),
    )
    monkeypatch.setattr(
        lean_bridge,
        "get_lean_bridge",
        lambda: types.SimpleNamespace(evaluate=lambda snap, st: [proposal]),
    )

    class ApprovingValidator:
        def validate(self, *args, **kwargs):
            from app.trading.models import GGUFValidation
            return GGUFValidation(approved=True, confidence=0.9, status="approved")

    monkeypatch.setattr(validator_module, "get_gguf_validator", lambda: ApprovingValidator())

    def broken_risk():
        raise RuntimeError("risk engine offline")

    monkeypatch.setattr(risk_engine, "get_risk_engine", broken_risk)

    result = TradingPipeline().run_cycle("TEST/USDT", "1h")

    assert result["stages"]["risk_engine"]["status"] == "error"
    assert result["stages"]["trade_intent"]["status"] == "blocked"
    assert result["stages"]["trade_intent"]["approved"] is False
