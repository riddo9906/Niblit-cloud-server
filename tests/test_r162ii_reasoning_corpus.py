"""R16.2 Stage II-E — market-cognition corpus and claim-validation tests.

The corpus is fixed (``tests/corpus/r16_2ii_market_cognition.json``) and the
clock is injected, so every result is reproducible. The known 3B error — an RSI
of 58.2 described as "below 50" — is a permanent regression case.

These tests prove the validator's limits honestly: it checks stated facts and
comparisons against recorded evidence, it does not measure general model
reliability, and it never authorises execution or changes a deterministic risk
decision.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.trading.evidence_claims import (
    VERDICT_ABSTAINED,
    VERDICT_REJECTED,
    VERDICT_SUPPORTED,
    evaluate_case,
    run_corpus,
    validate_market_claims,
)
from app.trading.instrument_spec import InstrumentSpec
from app.trading.pretrade_risk import (
    CostInputs,
    PreTradeRequest,
    PreTradeRiskEngine,
    RiskLimits,
)

NOW = 1_800_000_000.0
CORPUS_PATH = Path(__file__).with_name("corpus") / "r16_2ii_market_cognition.json"


def load_corpus() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def resolve(case: dict) -> dict:
    """Turn offsets into the absolute observation time the validator sees."""
    evidence = dict(case["evidence"])
    if "observed_at_offset" in evidence:
        evidence["observed_at"] = NOW + float(evidence.pop("observed_at_offset"))
    return {**case, "evidence": evidence}


@pytest.mark.parametrize("case", load_corpus()["cases"], ids=lambda c: c["id"])
def test_corpus_case_matches_its_recorded_expectation(case):
    result = evaluate_case(resolve(case), now=NOW)
    assert result["verdict"] == case["expected_verdict"], result["issues"]
    for expected in case["expected_issues"]:
        assert any(issue.startswith(expected) for issue in result["issues"]), result["issues"]
    assert result["advisory_only"] is True
    assert result["execution_authorized"] is False


def test_corpus_is_reproducible():
    first = run_corpus(load_corpus(), now=NOW)
    second = run_corpus(load_corpus(), now=NOW)
    assert first["verdicts"] == second["verdicts"]
    assert [r["issues"] for r in first["results"]] == [r["issues"] for r in second["results"]]


def test_known_3b_error_is_rejected_with_both_claims_named():
    case = next(c for c in load_corpus()["cases"] if c["id"] == "rsi-58-2-not-below-50")
    result = evaluate_case(resolve(case), now=NOW)
    contradicted = [i for i in result["issues"] if i.startswith("claim_contradicted_by_evidence")]
    # The comparison (58.2 below 50) and the oversold label are both false.
    assert len(contradicted) == 2
    assert any("58.2_not_below_50" in issue for issue in contradicted)
    assert any("58.2_not_oversold" in issue for issue in contradicted)


def test_corpus_covers_every_required_category():
    categories = {case["category"] for case in load_corpus()["cases"]}
    assert {
        "correct_evidence_interpretation",
        "contradictory_evidence",
        "rsi_threshold_interpretation",
        "missing_indicators",
        "stale_observations",
        "incomplete_timeframes",
        "conflicting_market_regimes",
        "invalid_structured_output",
        "model_abstention",
        "unsupported_conclusions",
        "known_model_error_regression",
    } <= categories


def test_abstention_is_accepted_but_never_a_recommendation():
    case = next(c for c in load_corpus()["cases"] if c["id"] == "model-abstention")
    result = evaluate_case(resolve(case), now=NOW)
    assert result["verdict"] == VERDICT_ABSTAINED
    assert result["structured_status"] == "abstained"


def test_unknown_indicator_never_becomes_a_default():
    result = validate_market_claims(
        {"symbol": "EURUSDm", "observed_at": NOW, "indicators": {"rsi": 51.0}},
        "ATR is 0.0004 and expanding.",
        now=NOW,
    )
    assert result["verdict"] == VERDICT_REJECTED
    assert any(issue.startswith("indicator_missing:atr") for issue in result["issues"])


def test_stale_evidence_leaves_every_claim_unverified():
    result = validate_market_claims(
        {"symbol": "EURUSDm", "observed_at": NOW - 600.0, "indicators": {"rsi": 58.2}},
        "RSI is 58.2 and above 50.",
        now=NOW,
    )
    assert result["verdict"] == VERDICT_REJECTED
    assert "evidence_stale" in result["issues"]
    assert "evidence_stale_unverified:rsi" in result["issues"]


def test_evidence_without_time_is_refused_when_required():
    result = validate_market_claims({"indicators": {"rsi": 50.0}}, "RSI is 50.0.", now=NOW)
    assert "evidence_time_missing" in result["issues"]


def test_empty_evidence_is_insufficient_not_supported():
    result = validate_market_claims({}, "No direction is justified.", now=NOW)
    assert result["verdict"] == VERDICT_REJECTED
    assert "evidence_insufficient" in result["issues"]


def test_correct_statement_in_neutral_evidence_is_supported():
    result = validate_market_claims(
        {"observed_at": NOW, "indicators": {"rsi": 50.0}},
        "RSI is 50.0, which is neutral.",
        now=NOW,
    )
    assert result["verdict"] == VERDICT_SUPPORTED
    assert result["claims"]


def _spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="EURUSDm",
        base_currency="EUR",
        quote_currency="USD",
        margin_currency="USD",
        contract_size=100_000.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        tick_size=0.00001,
        tick_value=1.0,
        digits=5,
        point=0.00001,
        trade_mode=4,
        trade_calc_mode=0,
        stops_level_points=0,
        observed_at=NOW,
        source="test:broker_evidence",
    )


def _request():
    hour = int((NOW % 86400) // 3600)
    return PreTradeRequest(
        symbol="EURUSDm", side="long", volume=0.02, entry_price=1.08700, stop_loss=1.08600,
        instrument=_spec(), account_currency="USD", account_equity=10_000.0, balance=10_000.0,
        day_start_equity=10_000.0, peak_equity=10_000.0, bid=1.08692, ask=1.08700,
        point=0.00001, quote_observed_at=NOW, quote_source="test:broker_quote",
        session_hour_utc=hour, limits=RiskLimits(permit_ttl_seconds=30.0), costs=CostInputs(),
    )


def test_validation_cannot_change_the_deterministic_risk_decision():
    """The model's prose is evidence-checked; the permit arithmetic is untouched."""
    engine = PreTradeRiskEngine()
    before = engine.issue(_request(), now=NOW)
    assert before.permitted is True
    assert before.permit_id
    failing = next(c for c in load_corpus()["cases"] if c["id"] == "rsi-58-2-not-below-50")
    outcome = evaluate_case(resolve(failing), now=NOW)
    assert outcome["verdict"] == VERDICT_REJECTED
    after = engine.issue(_request(), now=NOW)
    assert after.permit_id == before.permit_id
    assert after.max_loss_at_stop == before.max_loss_at_stop
    assert after.risk_fraction == before.risk_fraction
    assert after.permitted is True


def test_evaluation_record_carries_model_and_prompt_identity():
    case = next(c for c in load_corpus()["cases"] if c["id"] == "rsi-58-2-not-below-50")
    result = evaluate_case(resolve(case), now=NOW)
    assert result["model"]["id"] == "qwen2.5-coder-3b-instruct-q4_k_m"
    assert result["model"]["version"] == "gguf-q4_k_m"
    assert result["prompt_version"] == "r16.2-market-cognition/1"
    assert result["evidence_refs"] == ["evidence:quote:EURUSDm", "evidence:frame:M5"]
    assert result["output_schema"] == "niblit.market-reasoning-proposal/1"
