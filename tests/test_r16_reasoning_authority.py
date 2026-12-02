"""Tests for the R16 Phase 1 advisory reasoning contract and decision authority.

Covers the contract itself (``niblit.market-reasoning-proposal/1``), the
authority separation, and the boundary that no model output can authorise
execution. No GGUF inference and no broker is exercised here; those are covered
separately and are not evidence of a live integration.
"""

from __future__ import annotations

import json
import time

import pytest

from app.trading import reasoning_proposal as rp
from app.trading.authority import (
    STATUS_APPROVED,
    STATUS_NOT_APPLICABLE,
    STATUS_NOT_EVALUATED,
    STATUS_REJECTED,
    authorization_from_verdicts,
    evaluate_execution_authorization,
)
from app.trading.models import (
    GGUFValidation,
    PortfolioState,
    RiskAssessment,
    TradeProposal,
)

NOW = 1_800_000_000.0


def _payload(**overrides) -> dict:
    payload = {
        "schema_version": rp.SCHEMA_VERSION,
        "proposal_id": "prop-001",
        "source_decision_id": "cycle-7",
        "model": {"id": "local-gguf", "version": "q4_k_m/2026-11"},
        "evidence_refs": ["market_snapshot", "cycle-7"],
        "reasoning_summary": "trend continuation with acceptable spread",
        "recommendations": [
            {
                "action": "support_entry",
                "symbol": "BTC/USDT",
                "rationale": "higher highs",
                "confidence": 0.72,
            }
        ],
        "confidence": 0.72,
        "abstained": False,
        "issued_at": NOW,
        "expires_at": NOW + 60,
        "provenance": {"producer": "gguf_validator", "trace_id": "cycle-7"},
    }
    payload.update(overrides)
    return payload


def _parse(**overrides) -> rp.ProposalResult:
    return rp.parse_reasoning_proposal(_payload(**overrides), now=NOW)


# ── the contract accepts well-formed advisory proposals ─────────────────────


def test_valid_proposal_is_accepted_and_round_trips():
    result = _parse()

    assert result.status == rp.STATUS_VALID
    assert result.accepted is True
    assert result.advisory_only is True
    proposal = result.proposal
    assert proposal is not None
    assert proposal.model.model_id == "local-gguf"
    assert proposal.model.model_version == "q4_k_m/2026-11"
    assert proposal.evidence_refs == ("market_snapshot", "cycle-7")
    assert proposal.provenance.trace_id == "cycle-7"
    assert proposal.to_dict()["schema_version"] == rp.SCHEMA_VERSION
    # Re-parsing the serialised form yields the same substance.
    again = rp.parse_reasoning_proposal(proposal.to_dict(), now=NOW)
    assert again.accepted
    assert again.proposal.content_hash == proposal.content_hash


def test_proposal_is_advisory_and_never_authorises():
    result = _parse()

    assert result.advisory_only is True
    assert "execution_authorized" not in result.to_dict()
    assert "approved" not in result.to_dict()


def test_abstention_is_accepted_but_recommends_nothing():
    result = _parse(
        abstained=True,
        abstention_reason="regime unclear",
        recommendations=[],
        confidence=0.0,
    )

    assert result.status == rp.STATUS_ABSTAINED
    assert result.accepted is True
    assert result.proposal.abstained is True
    assert rp.proposal_recommends_entry(result) is False


def test_abstention_requires_a_reason():
    result = _parse(abstained=True, recommendations=[], abstention_reason="")

    assert result.accepted is False
    assert "abstention_reason_required" in result.issues


# ── the contract rejects authority-bearing payloads ─────────────────────────


@pytest.mark.parametrize(
    "field", ["approved", "execution_authorized", "governance_approved", "risk_approved"]
)
def test_authority_fields_are_rejected(field):
    result = _parse(**{field: True})

    assert result.status == rp.STATUS_AUTHORITY_FIELD_REJECTED
    assert any(item.startswith("authority_field:") for item in result.issues)


def test_authority_field_inside_recommendation_is_rejected():
    result = _parse(
        recommendations=[
            {"action": "support_entry", "symbol": "BTC/USDT", "approved": True}
        ]
    )

    assert result.status == rp.STATUS_AUTHORITY_FIELD_REJECTED
    assert "authority_field:recommendations[].approved" in result.issues


def test_authority_rejection_precedes_schema_checks():
    result = rp.parse_reasoning_proposal(
        {"schema_version": "wrong", "approved": True}, now=NOW
    )

    assert result.status == rp.STATUS_AUTHORITY_FIELD_REJECTED


# ── malformed input is rejected explicitly ──────────────────────────────────


@pytest.mark.parametrize("payload", [None, [], "text", 42])
def test_non_object_payload_is_malformed(payload):
    result = rp.parse_reasoning_proposal(payload, now=NOW)
    assert result.status == rp.STATUS_MALFORMED
    assert "payload_not_object" in result.issues


@pytest.mark.parametrize("version", ["niblit.market-reasoning-proposal/2", None, 1])
def test_unsupported_schema_is_rejected(version):
    result = _parse(schema_version=version)
    assert result.status == rp.STATUS_UNSUPPORTED_SCHEMA


def test_unknown_fields_are_rejected_not_ignored():
    result = _parse(edge="definitely-not-in-the-schema")

    assert result.status == rp.STATUS_UNKNOWN_FIELDS
    assert "unknown_field:edge" in result.issues


def test_missing_required_field_is_malformed():
    payload = _payload()
    payload.pop("source_decision_id")

    result = rp.parse_reasoning_proposal(payload, now=NOW)
    assert result.status == rp.STATUS_MALFORMED
    assert "missing:source_decision_id" in result.issues


@pytest.mark.parametrize("bad", ["0.9", True, None, float("nan"), 1.5, -0.1])
def test_invalid_confidence_is_rejected(bad):
    result = _parse(confidence=bad)
    assert result.accepted is False
    assert "confidence_invalid" in result.issues


def test_missing_evidence_refs_is_rejected():
    result = _parse(evidence_refs=[])
    assert result.status == rp.STATUS_INVALID_EVIDENCE_REFS
    assert "evidence_refs_missing" in result.issues


def test_invalid_evidence_reference_is_rejected():
    result = _parse(evidence_refs=["market snapshot!"])
    assert result.status == rp.STATUS_INVALID_EVIDENCE_REFS
    assert "evidence_ref_invalid" in result.issues


def test_missing_provenance_is_rejected():
    result = _parse(provenance={"producer": "gguf_validator"})
    assert result.status == rp.STATUS_INVALID_PROVENANCE
    assert "provenance_trace_id_missing" in result.issues


def test_missing_model_identity_is_rejected():
    result = _parse(model={"id": "local-gguf"})
    assert result.accepted is False
    assert "model_version_invalid" in result.issues


def test_issued_at_in_the_future_is_rejected():
    result = _parse(issued_at=NOW + 3600, expires_at=NOW + 7200)
    assert result.status == rp.STATUS_INVALID_PROVENANCE
    assert "issued_at_in_future" in result.issues


# ── expiry ──────────────────────────────────────────────────────────────────


def test_expired_proposal_is_rejected():
    result = _parse(issued_at=NOW - 600, expires_at=NOW - 1)

    assert result.status == rp.STATUS_EXPIRED
    assert "proposal_expired" in result.issues
    assert result.proposal is None


def test_proposal_expires_over_time():
    result = _parse()
    assert result.accepted
    later = rp.parse_reasoning_proposal(_payload(), now=NOW + 120)
    assert later.status == rp.STATUS_EXPIRED


# ── duplicate and replay detection ──────────────────────────────────────────


def test_registry_accepts_then_flags_duplicate():
    registry = rp.ProposalRegistry()
    proposal = _parse().proposal

    assert registry.register(proposal) == rp.ProposalRegistry.ACCEPTED
    assert registry.register(proposal) == rp.ProposalRegistry.DUPLICATE


def test_registry_flags_replay_of_a_reused_id():
    registry = rp.ProposalRegistry()
    first = _parse().proposal
    second = _parse(confidence=0.65).proposal

    assert first.proposal_id == second.proposal_id
    assert registry.register(first) == rp.ProposalRegistry.ACCEPTED
    assert registry.register(second) == rp.ProposalRegistry.REPLAY


# ── bridge from the existing GGUF verdict ───────────────────────────────────


def _validation(**overrides) -> GGUFValidation:
    base = dict(
        approved=True,
        confidence=0.8,
        risk_level="low",
        reason="aligned with trend",
        status="approved",
        model_id="fake-gguf-model",
        evidence=("market_snapshot", "market_state", "portfolio_state", "trade_proposal"),
        timestamp=NOW,
    )
    base.update(overrides)
    return GGUFValidation(**base)


def test_approved_validation_becomes_a_valid_proposal():
    result = rp.proposal_from_validation(
        _validation(), source_decision_id="cycle-1", symbol="BTC/USDT", now=NOW
    )

    assert result.status == rp.STATUS_VALID
    assert rp.proposal_recommends_entry(result) is True
    assert result.proposal.model.model_id == "fake-gguf-model"


def test_rejected_validation_becomes_a_declining_proposal():
    result = rp.proposal_from_validation(
        _validation(approved=False, status="model_rejected"),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )

    assert result.status == rp.STATUS_VALID
    assert result.proposal.recommendations[0].action == "decline_entry"
    assert rp.proposal_recommends_entry(result) is False


def test_unavailable_model_becomes_an_abstention_without_confidence():
    result = rp.proposal_from_validation(
        _validation(approved=False, confidence=0.0, status="model_unavailable", model_id=""),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )

    assert result.status == rp.STATUS_ABSTAINED
    assert result.proposal.confidence == 0.0
    assert result.proposal.abstained is True
    assert rp.proposal_recommends_entry(result) is False


def test_unusable_model_output_produces_no_proposal():
    result = rp.proposal_from_validation(
        _validation(approved=False, status="parse_error"),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )

    assert result.status == rp.STATUS_MALFORMED
    assert "validation:parse_error" in result.issues
    assert result.proposal is None


def test_validation_without_evidence_gets_an_explicit_reference():
    """A verdict with no evidence list is still traceable, never evidence-free."""
    result = rp.proposal_from_validation(
        _validation(evidence=()),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )

    assert result.accepted
    assert result.proposal.evidence_refs == ("gguf_validation",)


def test_deterministic_without_a_model():
    """The contract needs no model, so it behaves identically without GGUF."""
    first = rp.proposal_from_validation(
        _validation(approved=False, status="model_unavailable", model_id=""),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )
    second = rp.proposal_from_validation(
        _validation(approved=False, status="model_unavailable", model_id=""),
        source_decision_id="cycle-1",
        symbol="BTC/USDT",
        now=NOW,
    )

    assert first.status == second.status == rp.STATUS_ABSTAINED
    assert first.proposal.confidence == second.proposal.confidence == 0.0


# ── authority separation ────────────────────────────────────────────────────


def test_reasoning_and_risk_approval_authorises_execution():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_APPROVED,
    )

    assert authorization.execution_authorized is True
    assert authorization.reason == "reasoning_and_risk_approved"
    assert authorization.governance_status == STATUS_NOT_APPLICABLE
    assert authorization.status_of("governance") == STATUS_NOT_APPLICABLE
    # Authorisation is not broker confirmation.
    assert authorization.broker_status == "not_attempted"
    assert authorization.reconciliation_status == "not_attempted"


def test_positive_reasoning_alone_does_not_authorise():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_NOT_EVALUATED,
    )

    assert authorization.execution_authorized is False
    assert authorization.reason == "risk_not_approved"
    assert authorization.authorization_status == STATUS_REJECTED


def test_risk_approval_alone_does_not_authorise():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_REJECTED,
        risk_status=STATUS_APPROVED,
    )

    assert authorization.execution_authorized is False
    assert authorization.reason == "reasoning_not_approved"


def test_explicit_governance_rejection_blocks():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_APPROVED,
        governance_status=STATUS_REJECTED,
    )

    assert authorization.execution_authorized is False
    assert authorization.reason == "governance_rejected"


def test_unevaluated_governance_blocks_when_a_governance_stage_exists():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_APPROVED,
        governance_status=STATUS_NOT_EVALUATED,
    )

    assert authorization.execution_authorized is False
    assert authorization.reason == "governance_not_evaluated"


def test_abstained_proposal_blocks_execution():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_APPROVED,
        proposal_status="abstained",
    )

    assert authorization.execution_authorized is False
    assert authorization.reason == "reasoning_proposal_not_accepted"


def test_expired_proposal_blocks_execution():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED,
        risk_status=STATUS_APPROVED,
        proposal_status="expired",
    )

    assert authorization.execution_authorized is False


def test_every_stage_is_reported_independently():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED, risk_status=STATUS_APPROVED
    )
    payload = authorization.to_dict()

    for key in (
        "reasoning_status",
        "governance_status",
        "risk_status",
        "authorization_status",
        "broker_status",
        "reconciliation_status",
    ):
        assert key in payload
    stages = {item["stage"] for item in payload["stages"]}
    assert {"reasoning", "proposal", "governance", "risk", "authorization"} <= stages


def test_missing_verdicts_are_not_approved():
    authorization = authorization_from_verdicts(validation=None, risk=None)

    assert authorization.execution_authorized is False
    assert authorization.reasoning_status == STATUS_NOT_EVALUATED
    assert authorization.risk_status == STATUS_NOT_EVALUATED


def test_authorization_from_real_verdict_objects():
    validation = _validation()
    risk = RiskAssessment(allowed=True, violations=(), recommended_stake=250.0)

    authorization = authorization_from_verdicts(validation=validation, risk=risk)
    assert authorization.execution_authorized is True

    rejected = authorization_from_verdicts(
        validation=validation, risk=RiskAssessment(allowed=False)
    )
    assert rejected.execution_authorized is False
    assert rejected.reason == "risk_not_approved"


# ── existing execution safety is unchanged ─────────────────────────────────


def test_execution_adapter_still_blocks_without_a_core_ticket():
    from app.trading.freqtrade_adapter import get_freqtrade_adapter, TradeIntent

    intent = TradeIntent(
        symbol="BTC/USDT",
        side="long",
        quantity=0.1,
        entry_price=50000.0,
        stop_loss=49000.0,
        take_profit=55000.0,
        confidence=0.8,
        approved=True,
        execution_authorized=True,
    )
    result = get_freqtrade_adapter().execute(intent)

    assert result["status"] == "execution_blocked"
    assert result["execution_authorized"] is False


def test_risk_engine_still_gates_a_proposal():
    from app.trading.risk_engine import get_risk_engine

    engine = get_risk_engine()
    portfolio = PortfolioState(total_equity=10000.0, available_capital=8000.0)
    proposal = TradeProposal(
        symbol="BTC/USDT",
        side="long",
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=110.0,
        expected_risk_reward=5.0,
        confidence=0.75,
    )

    assert engine.assess(proposal, portfolio).allowed is True
    over_drawn = engine.assess(proposal, PortfolioState(total_equity=10000.0, daily_pnl=-900.0))
    assert over_drawn.allowed is False


def test_authority_never_sets_a_broker_status():
    authorization = evaluate_execution_authorization(
        reasoning_status=STATUS_APPROVED, risk_status=STATUS_APPROVED
    )
    assert authorization.to_dict()["broker_status"] == "not_attempted"
