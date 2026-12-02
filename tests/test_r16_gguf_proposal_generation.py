"""R16 Phase B — proposals must come from inference, not from Lean.

These tests inject a fake *transport* (the HTTP call) but never a fake
proposal: the payload the contract validates is produced by the module from the
model's own output plus runtime-owned provenance, exactly as in production.

The final test talks to a real llama.cpp server and is skipped unless one is
configured, so a passing unit suite is never mistaken for real GGUF evidence.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from app.trading import gguf_proposal as gp
from app.trading import gguf_validator as gv
from app.trading.models import (
    Candle,
    MarketSnapshot,
    MarketState,
    PortfolioState,
    TradeProposal,
)

NOW = 1_800_000_000.0


def _snapshot() -> MarketSnapshot:
    candles = tuple(
        Candle(1000.0 + i * 3600, 1.08, 1.09, 1.07, 1.085, 1000.0) for i in range(120)
    )
    return MarketSnapshot(
        symbol="EURUSD",
        timeframe="1h",
        candles=candles,
        bid_ask_spread=0.0002,
        atr=0.0012,
        timestamp=1_700_000_000.0,
    )


def _state() -> MarketState:
    return MarketState(
        symbol="EURUSD",
        regime="ranging",
        trend="neutral",
        confidence=0.6,
        timestamp=1_700_000_000.0,
    )


def _portfolio() -> PortfolioState:
    return PortfolioState(total_equity=10000.0, available_capital=8000.0)


def _candidate() -> TradeProposal:
    return TradeProposal(
        symbol="EURUSD",
        side="long",
        entry_price=1.0850,
        stop_loss=1.0820,
        take_profit=1.0930,
        expected_risk_reward=2.67,
        confidence=0.7,
        rationale="lean trend candidate",
        algorithm="lean",
    )


def _runtime() -> gp.ModelRuntime:
    return gp.ModelRuntime(
        transport=gp.TRANSPORT_SERVER,
        model_id="fake-gguf-3b",
        model_version="sha256:deadbeefdeadbeef",
        endpoint="http://127.0.0.1:8000",
    )


class _Inference:
    def __init__(self, text=None, *, error=None, delay=0.0, ref_picker=None):
        self.text = text
        self.error = error
        self.delay = delay
        self.ref_picker = ref_picker
        self.prompts: list[str] = []

    def __call__(self, runtime, prompt, timeout=None):
        self.prompts.append(prompt)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.text


def _generator(inference=None, *, runtime=None, timeout=None, monkeypatch=None):
    generator = gp.GGUFProposalGenerator()
    monkeypatch.setattr(gp, "resolve_runtime", lambda: runtime or _runtime())
    if timeout is not None:
        monkeypatch.setattr(gp, "_inference_timeout", lambda: timeout)
    if inference is not None:
        monkeypatch.setattr(gp, "_chat_server", inference)
    return generator


def _refs(monkeypatch) -> list[str]:
    """The reference ids a model would legitimately see for this evidence."""
    _, refs = gp.build_evidence_bundle(
        snapshot=_snapshot(), state=_state(), portfolio=_portfolio(), candidates=[_candidate()]
    )
    return refs


_MODEL_KEYS = (
    '"action": "support_entry", "confidence": 0.9, "rationale": "evidence supports it", '
    '"evidence_used": %s, "abstained": false'
)


def _payload(refs, **overrides) -> str:
    body = {
        "action": "support_entry",
        "confidence": 0.9,
        "rationale": "evidence supports it",
        "evidence_used": refs,
        "abstained": False,
    }
    body.update(overrides)
    return json.dumps(body)


def _generate(generator, **overrides):
    kwargs = dict(
        symbol="EURUSD",
        timeframe="1h",
        snapshot=_snapshot(),
        state=_state(),
        portfolio=_portfolio(),
        candidates=[_candidate()],
        source_decision_id="cycle-42",
        now=NOW,
    )
    kwargs.update(overrides)
    return generator.generate(**kwargs)


# ── the model produces the proposal ─────────────────────────────────────────


def test_inference_output_becomes_a_contract_valid_proposal(monkeypatch):
    refs = _refs(monkeypatch)
    inference = _Inference(_payload(refs))
    generation = _generate(_generator(inference, monkeypatch=monkeypatch))

    assert generation.status == "valid"
    assert generation.accepted is True
    assert generation.recommends_entry is True
    proposal = generation.proposal.proposal
    assert proposal.schema_version == "niblit.market-reasoning-proposal/1"
    assert proposal.source_decision_id == "cycle-42"
    assert proposal.provenance.trace_id == "cycle-42"
    assert proposal.recommendations[0].action == "support_entry"
    assert set(proposal.evidence_refs) <= set(refs)
    # Identity comes from the runtime, not from the model.
    assert proposal.model.model_id == "fake-gguf-3b"
    assert proposal.model.model_version == "sha256:deadbeefdeadbeef"
    assert len(inference.prompts) == 1


def test_prompt_exposes_only_bundle_reference_ids(monkeypatch):
    refs = _refs(monkeypatch)
    inference = _Inference(_payload(refs))
    _generate(_generator(inference, monkeypatch=monkeypatch))

    prompt = inference.prompts[0]
    for ref in refs:
        assert ref in prompt
    assert "support_entry" in prompt
    assert "approve" not in prompt.lower()


def test_reasoning_verdict_is_derived_from_the_proposal(monkeypatch):
    refs = _refs(monkeypatch)
    generation = _generate(
        _generator(_Inference(_payload(refs)), monkeypatch=monkeypatch)
    )

    assert generation.validation.approved is True
    assert generation.validation.status == gv.STATUS_APPROVED
    assert generation.validation.evidence == tuple(generation.proposal.proposal.evidence_refs)
    assert generation.validation.model_id == "fake-gguf-3b"


def test_fenced_json_from_a_chat_template_is_still_parsed(monkeypatch):
    refs = _refs(monkeypatch)
    fenced = "```json\n" + _payload(refs) + "\n```"
    generation = _generate(_generator(_Inference(fenced), monkeypatch=monkeypatch))

    assert generation.status == "valid"


# ── abstention, decline and thresholds ──────────────────────────────────────


def test_abstention_is_accepted_and_authorises_nothing(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(
        refs,
        action="abstain",
        abstained=True,
        confidence=0.1,
        abstention_reason="regime unclear",
        **{},
    )
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == "abstained"
    assert generation.accepted is True
    assert generation.abstained is True
    assert generation.recommends_entry is False
    assert generation.validation.approved is False
    assert generation.validation.status == "abstained"


def test_abstention_without_a_reason_is_rejected(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, action="abstain", abstained=True, confidence=0.0)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.accepted is False
    assert "abstention_reason_required" in generation.issues


def test_action_and_abstention_must_agree(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, abstained=True)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_ABSTENTION_INCONSISTENT
    assert generation.proposal is None


def test_decline_is_a_valid_proposal_that_does_not_support_entry(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, action="decline_entry", confidence=0.8)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == "valid"
    assert generation.recommends_entry is False
    assert generation.validation.approved is False
    assert generation.validation.status == gv.STATUS_MODEL_REJECTED


def test_support_below_threshold_is_not_a_positive_reasoning_verdict(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, confidence=0.2)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.accepted is True
    assert generation.validation.approved is False
    assert generation.validation.status == gv.STATUS_CONFIDENCE_TOO_LOW


# ── missing inference ───────────────────────────────────────────────────────


def test_absent_runtime_reports_no_transport_and_never_infers(monkeypatch):
    inference = _Inference(_payload([]))
    generator = gp.GGUFProposalGenerator()
    monkeypatch.setattr(gp, "_chat_server", inference)

    def unavailable():
        raise gp.ProposalRuntimeError(gp.STATUS_NO_TRANSPORT, "gguf_server_url_not_configured")

    monkeypatch.setattr(gp, "resolve_runtime", unavailable)
    generation = _generate(generator)

    assert generation.status == gp.STATUS_NO_TRANSPORT
    assert generation.proposal is None
    assert generation.validation.approved is False
    assert inference.prompts == []


def test_timeout_is_explicit_and_not_an_approval(monkeypatch):
    refs = _refs(monkeypatch)
    generator = _generator(
        _Inference(_payload(refs), delay=0.5), timeout=0.05, monkeypatch=monkeypatch
    )
    generation = _generate(generator)

    assert generation.status == gv.STATUS_TIMEOUT
    assert generation.validation.approved is False
    assert generation.proposal is None


def test_inference_error_is_explicit(monkeypatch):
    generator = _generator(
        _Inference(error=RuntimeError("llama_decode returned -1")), monkeypatch=monkeypatch
    )
    generation = _generate(generator)

    assert generation.status == gv.STATUS_INFERENCE_ERROR
    assert "RuntimeError" in generation.issues
    assert generation.validation.approved is False


def test_missing_evidence_blocks_before_inference(monkeypatch):
    inference = _Inference("{}")
    generator = _generator(inference, monkeypatch=monkeypatch)
    generation = _generate(generator, snapshot=None)

    assert generation.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:market_snapshot" in generation.issues
    assert inference.prompts == []


def test_zero_equity_portfolio_is_missing_evidence(monkeypatch):
    generator = _generator(_Inference("{}"), monkeypatch=monkeypatch)
    generation = _generate(generator, portfolio=PortfolioState(total_equity=0.0))

    assert generation.status == gv.STATUS_MISSING_EVIDENCE
    assert "missing:portfolio_state.total_equity" in generation.issues


# ── invalid proposals ──────────────────────────────────────────────────────


def test_non_json_output_is_rejected(monkeypatch):
    generation = _generate(_generator(_Inference("I think it looks fine."), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_RESPONSE_NOT_JSON
    assert generation.proposal is None


def test_unrecognised_action_is_rejected(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, action="buy_now")
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gv.STATUS_INVALID_RESPONSE
    assert "action_unrecognised" in generation.issues


def test_model_cannot_claim_authority(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, approved=True)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == "authority_field_rejected"
    assert generation.validation.approved is False


def test_model_cannot_claim_provenance(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, model={"id": "gpt-4", "version": "x"})
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_RESERVED_FIELD_CLAIMED
    assert "model_claimed:model" in generation.issues


def test_model_cannot_claim_timestamps(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, expires_at=NOW + 99999)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_RESERVED_FIELD_CLAIMED


def test_model_cannot_cite_evidence_outside_the_bundle(monkeypatch):
    payload = _payload(["snap-imaginary"])
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_EVIDENCE_OUTSIDE_BUNDLE
    assert "evidence_outside_bundle:snap-imaginary" in generation.issues


def test_model_must_cite_evidence(monkeypatch):
    payload = _payload([])
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gp.STATUS_EVIDENCE_OUTSIDE_BUNDLE
    assert "evidence_not_provided" in generation.issues


def test_unknown_model_field_is_rejected_not_ignored(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, secret_score=0.99)
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == "unknown_fields"
    assert "unknown_field:secret_score" in generation.issues


def test_non_boolean_abstained_is_rejected(monkeypatch):
    refs = _refs(monkeypatch)
    payload = _payload(refs, abstained="no")
    generation = _generate(_generator(_Inference(payload), monkeypatch=monkeypatch))

    assert generation.status == gv.STATUS_INVALID_RESPONSE


# ── audit ──────────────────────────────────────────────────────────────────


def test_every_attempt_is_recorded(monkeypatch):
    generator = _generator(_Inference("not json"), monkeypatch=monkeypatch)
    _generate(generator)
    _generate(generator)

    history = generator.get_history()
    assert len(history) == 2
    assert all(item.validation.approved is False for item in history)
    assert generator.get_last() is history[-1]
    assert generator.status()["generation_count"] == 2


def test_evidence_bundle_ids_are_content_addressed(monkeypatch):
    entries_a, refs_a = gp.build_evidence_bundle(
        snapshot=_snapshot(), state=_state(), portfolio=_portfolio(), candidates=[_candidate()]
    )
    entries_b, refs_b = gp.build_evidence_bundle(
        snapshot=_snapshot(), state=_state(), portfolio=_portfolio(), candidates=[_candidate()]
    )
    assert refs_a == refs_b
    assert len(set(refs_a)) == len(refs_a)
    assert {item["kind"] for item in entries_a} == {
        "market_snapshot",
        "market_state",
        "portfolio_state",
        "lean_candidate",
    }


# ── real inference (skipped unless a server is configured) ──────────────────


_LIVE_URL = (os.getenv("NIBLIT_GGUF_SERVER_URL") or "").strip()


@pytest.mark.skipif(not _LIVE_URL, reason="no GGUF inference server configured")
def test_real_gguf_server_produces_a_proposal(monkeypatch):
    """End-to-end reasoning against the real runtime, when one is available."""
    monkeypatch.setenv("NIBLIT_GGUF_TRANSPORT", "server")
    monkeypatch.delenv("NIBLIT_GGUF_MODEL_ID", raising=False)

    runtime = gp.resolve_runtime()
    assert runtime.model_id
    assert runtime.model_version

    generation = gp.GGUFProposalGenerator().generate(
        symbol="EURUSD",
        timeframe="1h",
        snapshot=_snapshot(),
        state=_state(),
        portfolio=_portfolio(),
        candidates=[_candidate()],
        source_decision_id="live-cycle-1",
    )

    assert generation.transport == "server"
    assert generation.model_id == runtime.model_id
    assert generation.status in {"valid", "abstained"}
    assert generation.latency_ms > 0
