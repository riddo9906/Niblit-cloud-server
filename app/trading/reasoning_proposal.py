"""R16 Phase 1 — advisory market-reasoning proposal contract.

Contract identifier: ``niblit.market-reasoning-proposal/1``

Authority model
---------------
::

    Evidence → Context construction → Model reasoning → Advisory proposal
        → Deterministic governance → Independent risk evaluation
        → Execution authorization → Execution adapter → Broker reconciliation

A proposal is a **reasoning result**, never permission to execute. This module
therefore rejects any payload that carries an execution, governance or risk
approval: those decisions belong to the deterministic stages that follow, not
to the model.

The contract is deliberately strict and deterministic:

* a proposal must declare its schema version, provenance, model identity and
  the evidence it reasoned over;
* unknown fields are rejected, not ignored, so a schema change cannot slip
  through unvalidated;
* an expired, malformed, untraceable or authority-bearing proposal is rejected
  with a machine-readable status;
* an abstention is a first-class, accepted outcome that recommends nothing;
* duplicate and replay submissions are detected by the registry.

Nothing in this module calls a model, so its behaviour is identical whether or
not a GGUF model is available.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "niblit.market-reasoning-proposal/1"

# ── statuses ─────────────────────────────────────────────────────────────────

STATUS_VALID = "valid"
STATUS_ABSTAINED = "abstained"
STATUS_MALFORMED = "malformed"
STATUS_UNSUPPORTED_SCHEMA = "unsupported_schema"
STATUS_UNKNOWN_FIELDS = "unknown_fields"
STATUS_AUTHORITY_FIELD_REJECTED = "authority_field_rejected"
STATUS_INVALID_PROVENANCE = "invalid_provenance"
STATUS_INVALID_EVIDENCE_REFS = "invalid_evidence_refs"
STATUS_EXPIRED = "expired"
STATUS_DUPLICATE = "duplicate"
STATUS_REPLAY = "replay"

# A proposal that is structurally sound. Abstention is accepted but authorises
# nothing, because a proposal never authorises anything.
ACCEPTED_STATUSES = frozenset({STATUS_VALID, STATUS_ABSTAINED})

REQUIRED_FIELDS = (
    "schema_version",
    "proposal_id",
    "source_decision_id",
    "model",
    "evidence_refs",
    "recommendations",
    "confidence",
    "abstained",
    "issued_at",
    "expires_at",
    "provenance",
)

OPTIONAL_FIELDS = (
    "reasoning_summary",
    "uncertainty",
    "abstention_reason",
)

KNOWN_FIELDS = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS)

# Fields that would constitute an authoritative decision. A reasoning proposal
# must never carry one; deterministic governance, risk and execution stages own
# those decisions.
AUTHORITY_FIELDS = frozenset(
    {
        "approved",
        "authorized",
        "authorised",
        "execution_authorized",
        "execution_authorised",
        "authorization",
        "authorisation",
        "execution_approval",
        "execution_permission",
        "permission",
        "order_authorized",
        "allow_execution",
        "execute",
        "risk_approved",
        "risk_accepted",
        "governance_approved",
        "governance_verdict",
        "broker_confirmed",
    }
)

RECOMMENDATION_FIELDS = frozenset(
    {"action", "symbol", "rationale", "confidence", "timeframe"}
)

_REFERENCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$")
_MAX_ISSUED_CLOCK_SKEW_SECONDS = 5.0
_DEFAULT_TTL_SECONDS = 120.0


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _is_score(value: Any) -> bool:
    return _is_finite_number(value) and 0.0 <= float(value) <= 1.0


def _is_reference(value: Any) -> bool:
    return isinstance(value, str) and bool(_REFERENCE_RE.match(value.strip()))


# ── value objects ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelIdentity:
    """Which model produced the reasoning, and which version of it."""

    model_id: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.model_id, "version": self.model_version}


@dataclass(frozen=True)
class Provenance:
    """Where the proposal came from and which trace it belongs to."""

    producer: str
    trace_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"producer": self.producer, "trace_id": self.trace_id}


@dataclass(frozen=True)
class Recommendation:
    """A structured, non-authoritative suggestion."""

    action: str
    symbol: str
    rationale: str = ""
    confidence: float | None = None
    timeframe: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "symbol": self.symbol,
            "rationale": self.rationale,
        }
        if self.confidence is not None:
            payload["confidence"] = round(self.confidence, 6)
        if self.timeframe:
            payload["timeframe"] = self.timeframe
        return payload


@dataclass(frozen=True)
class ReasoningProposal:
    """A validated, advisory ``niblit.market-reasoning-proposal/1`` record."""

    schema_version: str
    proposal_id: str
    source_decision_id: str
    model: ModelIdentity
    evidence_refs: tuple[str, ...]
    recommendations: tuple[Recommendation, ...]
    confidence: float
    uncertainty: float
    abstained: bool
    abstention_reason: str
    issued_at: float
    expires_at: float
    provenance: Provenance
    reasoning_summary: str = ""

    @property
    def content_hash(self) -> str:
        """Stable hash of the proposal's substance, used for replay detection."""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def is_expired(self, now: float | None = None) -> bool:
        return float(self.expires_at) <= (time.time() if now is None else float(now))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "source_decision_id": self.source_decision_id,
            "model": self.model.to_dict(),
            "evidence_refs": list(self.evidence_refs),
            "reasoning_summary": self.reasoning_summary,
            "recommendations": [item.to_dict() for item in self.recommendations],
            "confidence": round(self.confidence, 6),
            "uncertainty": round(self.uncertainty, 6),
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class ProposalResult:
    """Outcome of parsing a proposal payload.

    ``status`` is the machine-readable result. ``accepted`` means the proposal
    is structurally sound; it does not mean anything is authorised.
    """

    status: str
    issues: tuple[str, ...] = ()
    proposal: ReasoningProposal | None = None

    @property
    def accepted(self) -> bool:
        return self.status in ACCEPTED_STATUSES

    @property
    def advisory_only(self) -> bool:
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "accepted": self.accepted,
            "advisory_only": True,
            "issues": list(self.issues),
            "proposal": self.proposal.to_dict() if self.proposal else None,
        }


def _fail(status: str, *issues: str) -> ProposalResult:
    return ProposalResult(status=status, issues=tuple(issues), proposal=None)


# ── parsing ──────────────────────────────────────────────────────────────────


def parse_reasoning_proposal(
    payload: Any,
    *,
    now: float | None = None,
) -> ProposalResult:
    """Validate an untrusted payload against the v1 contract.

    Validation order is deterministic: authority fields, schema version, unknown
    fields, required fields, field types, then validity window. The first
    failing stage determines ``status``; every detected issue is reported.
    """
    if not isinstance(payload, Mapping):
        return _fail(STATUS_MALFORMED, "payload_not_object")

    # 1. A proposal must not carry an authoritative decision.
    authority = sorted(set(payload) & AUTHORITY_FIELDS)
    for raw in payload.get("recommendations") or ():
        if isinstance(raw, Mapping):
            authority.extend(
                f"recommendations[].{name}" for name in sorted(set(raw) & AUTHORITY_FIELDS)
            )
    if authority:
        return _fail(
            STATUS_AUTHORITY_FIELD_REJECTED,
            *(f"authority_field:{name}" for name in authority),
        )

    # 2. Schema version.
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        return _fail(
            STATUS_UNSUPPORTED_SCHEMA,
            "schema_version_unsupported",
            f"expected:{SCHEMA_VERSION}",
        )

    # 3. Unknown fields are rejected so a schema change cannot pass unvalidated.
    unknown = sorted(set(payload) - KNOWN_FIELDS)
    if unknown:
        return _fail(STATUS_UNKNOWN_FIELDS, *(f"unknown_field:{name}" for name in unknown))

    # 4. Required fields.
    missing = [name for name in REQUIRED_FIELDS if name not in payload]
    if missing:
        return _fail(STATUS_MALFORMED, *(f"missing:{name}" for name in missing))

    issues: list[str] = []

    proposal_id = payload.get("proposal_id")
    if not _is_reference(proposal_id):
        issues.append("proposal_id_invalid")

    source_decision_id = payload.get("source_decision_id")
    if not _is_reference(source_decision_id):
        issues.append("source_decision_id_invalid")

    model = payload.get("model")
    model_id = model_version = ""
    if not isinstance(model, Mapping):
        issues.append("model_invalid")
    else:
        extra = sorted(set(model) - {"id", "version"})
        if extra:
            issues.append("model_unknown_fields")
        raw_id = model.get("id")
        raw_version = model.get("version")
        if not isinstance(raw_id, str) or not raw_id.strip():
            issues.append("model_id_invalid")
        else:
            model_id = raw_id.strip()
        if not isinstance(raw_version, str) or not raw_version.strip():
            issues.append("model_version_invalid")
        else:
            model_version = raw_version.strip()

    prose = payload.get("reasoning_summary", "")
    if not isinstance(prose, str):
        issues.append("reasoning_summary_invalid")
        prose = ""

    confidence = payload.get("confidence")
    if not _is_score(confidence):
        issues.append("confidence_invalid")

    uncertainty = payload.get("uncertainty")
    if uncertainty is not None and not _is_score(uncertainty):
        issues.append("uncertainty_invalid")

    abstained = payload.get("abstained")
    if not isinstance(abstained, bool):
        issues.append("abstained_not_boolean")

    abstention_reason = payload.get("abstention_reason", "")
    if not isinstance(abstention_reason, str):
        issues.append("abstention_reason_invalid")
        abstention_reason = ""

    issued_at = payload.get("issued_at")
    expires_at = payload.get("expires_at")
    if not _is_finite_number(issued_at):
        issues.append("issued_at_invalid")
    if not _is_finite_number(expires_at):
        issues.append("expires_at_invalid")

    if isinstance(abstained, bool) and abstained and not abstention_reason.strip():
        issues.append("abstention_reason_required")

    # 5. Evidence references: a proposal must be traceable to its evidence.
    evidence_refs_raw = payload.get("evidence_refs")
    evidence_refs: tuple[str, ...] = ()
    if not isinstance(evidence_refs_raw, (list, tuple)) or not evidence_refs_raw:
        issues.append("evidence_refs_missing")
    else:
        invalid_refs = [
            str(item) for item in evidence_refs_raw if not _is_reference(item)
        ]
        if invalid_refs:
            issues.append("evidence_ref_invalid")
        evidence_refs = tuple(
            str(item).strip() for item in evidence_refs_raw if _is_reference(item)
        )
        if len(set(evidence_refs)) != len(evidence_refs):
            issues.append("evidence_ref_duplicated")

    # 6. Structured recommendations. Only an abstention may recommend nothing.
    recommendations_raw = payload.get("recommendations")
    recommendations: list[Recommendation] = []
    if not isinstance(recommendations_raw, (list, tuple)):
        issues.append("recommendations_not_list")
    else:
        for index, raw in enumerate(recommendations_raw):
            if not isinstance(raw, Mapping):
                issues.append(f"recommendation[{index}]:not_object")
                continue
            extra = sorted(set(raw) - RECOMMENDATION_FIELDS)
            if extra:
                issues.append(f"recommendation[{index}]:unknown_field")
            action = raw.get("action")
            symbol = raw.get("symbol")
            if not isinstance(action, str) or not action.strip():
                issues.append(f"recommendation[{index}]:action_invalid")
            if not isinstance(symbol, str) or not symbol.strip():
                issues.append(f"recommendation[{index}]:symbol_invalid")
            rationale = raw.get("rationale", "")
            if not isinstance(rationale, str):
                issues.append(f"recommendation[{index}]:rationale_invalid")
                rationale = ""
            timeframe = raw.get("timeframe", "")
            if not isinstance(timeframe, str):
                issues.append(f"recommendation[{index}]:timeframe_invalid")
                timeframe = ""
            rec_confidence = raw.get("confidence")
            if rec_confidence is not None and not _is_score(rec_confidence):
                issues.append(f"recommendation[{index}]:confidence_invalid")
                rec_confidence = None
            if isinstance(action, str) and action.strip() and isinstance(symbol, str) and symbol.strip():
                recommendations.append(
                    Recommendation(
                        action=action.strip(),
                        symbol=symbol.strip(),
                        rationale=rationale,
                        confidence=float(rec_confidence) if rec_confidence is not None else None,
                        timeframe=timeframe.strip(),
                    )
                )
        if not abstained and not recommendations and not issues:
            issues.append("recommendations_empty_without_abstention")

    # 7. Provenance.
    provenance = payload.get("provenance")
    producer = trace_id = ""
    if not isinstance(provenance, Mapping):
        issues.append("provenance_invalid")
    else:
        extra = sorted(set(provenance) - {"producer", "trace_id"})
        if extra:
            issues.append("provenance_unknown_fields")
        raw_producer = provenance.get("producer")
        raw_trace = provenance.get("trace_id")
        if not isinstance(raw_producer, str) or not raw_producer.strip():
            issues.append("provenance_producer_invalid")
        else:
            producer = raw_producer.strip()
        if not isinstance(raw_trace, str) or not raw_trace.strip():
            issues.append("provenance_trace_id_missing")
        else:
            trace_id = raw_trace.strip()

    if issues:
        provenance_invalid = any(item.startswith("provenance") for item in issues)
        evidence_invalid = any(item.startswith("evidence_ref") for item in issues)
        status = (
            STATUS_INVALID_PROVENANCE
            if provenance_invalid
            else STATUS_INVALID_EVIDENCE_REFS
            if evidence_invalid
            else STATUS_MALFORMED
        )
        return ProposalResult(status=status, issues=tuple(issues), proposal=None)

    # 8. Validity window.
    current = time.time() if now is None else float(now)
    issued = float(issued_at)
    expires = float(expires_at)
    window_issues: list[str] = []
    if issued > current + _MAX_ISSUED_CLOCK_SKEW_SECONDS:
        window_issues.append("issued_at_in_future")
    if expires <= issued:
        window_issues.append("expires_at_not_after_issued_at")
    if window_issues:
        return _fail(STATUS_INVALID_PROVENANCE, *window_issues)
    if expires <= current:
        return _fail(STATUS_EXPIRED, "proposal_expired")

    proposal = ReasoningProposal(
        schema_version=SCHEMA_VERSION,
        proposal_id=str(proposal_id),
        source_decision_id=str(source_decision_id),
        model=ModelIdentity(model_id=model_id, model_version=model_version),
        evidence_refs=evidence_refs,
        recommendations=tuple(recommendations),
        confidence=float(confidence),
        uncertainty=(
            float(uncertainty) if uncertainty is not None else round(1.0 - float(confidence), 6)
        ),
        abstained=bool(abstained),
        abstention_reason=abstention_reason.strip(),
        issued_at=issued,
        expires_at=expires,
        provenance=Provenance(producer=producer, trace_id=trace_id),
        reasoning_summary=prose.strip(),
    )
    return ProposalResult(
        status=STATUS_ABSTAINED if proposal.abstained else STATUS_VALID,
        issues=(),
        proposal=proposal,
    )


# ── duplicate / replay registry ──────────────────────────────────────────────


class ProposalRegistry:
    """Bounded registry detecting duplicate and replayed proposals.

    ``duplicate`` — the same proposal id with identical content was submitted
    again. ``replay`` — the same proposal id was submitted with *different*
    content, which means the id is no longer a trustworthy identity.
    """

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    REPLAY = "replay"

    def __init__(self, max_entries: int = 2048) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, str] = {}
        self._max_entries = max(1, int(max_entries))

    def register(self, proposal: ReasoningProposal) -> str:
        content = proposal.content_hash
        with self._lock:
            previous = self._seen.get(proposal.proposal_id)
            if previous is None:
                self._seen[proposal.proposal_id] = content
                while len(self._seen) > self._max_entries:
                    self._seen.pop(next(iter(self._seen)))
                return self.ACCEPTED
            return self.DUPLICATE if previous == content else self.REPLAY

    def contains(self, proposal_id: str) -> bool:
        with self._lock:
            return proposal_id in self._seen

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"registered": len(self._seen), "max_entries": self._max_entries}


_registry: ProposalRegistry | None = None
_registry_lock = threading.Lock()


def get_proposal_registry() -> ProposalRegistry:
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = ProposalRegistry()
    return _registry


# ── bridge from an existing structured verdict ───────────────────────────────


# Validation statuses that mean "no usable reasoning was produced". They become
# an abstention rather than a silent approval or a fabricated recommendation.
_ABSTAINING_VALIDATION_STATUSES = frozenset(
    {"model_unavailable", "timeout", "inference_error"}
)

# Validation statuses that mean the model produced unusable output. There is no
# proposal to construct.
_MALFORMED_VALIDATION_STATUSES = frozenset(
    {"parse_error", "invalid_response", "missing_evidence"}
)


def proposal_from_validation(
    validation: Any,
    *,
    source_decision_id: str,
    symbol: str,
    model_version: str = "unknown",
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    now: float | None = None,
    producer: str = "niblit.cloud.trading.gguf_validator",
) -> ProposalResult:
    """Build a v1 advisory proposal from an existing structured verdict.

    This extends the existing GGUF validation result into the versioned contract
    instead of introducing a second, competing verdict type: the verdict stays
    the internal gate, and the proposal is the traceable external record.

    ``validation`` may be any object exposing ``approved``, ``status``,
    ``confidence``, ``reason``, ``model_id`` and ``evidence`` (a
    :class:`app.trading.models.GGUFValidation`).
    """
    status = str(getattr(validation, "status", "") or "unknown")
    reason = str(getattr(validation, "reason", "") or "")
    evidence = tuple(str(item) for item in (getattr(validation, "evidence", ()) or ()))

    if status in _MALFORMED_VALIDATION_STATUSES:
        return _fail(STATUS_MALFORMED, f"validation:{status}")

    abstained = status in _ABSTAINING_VALIDATION_STATUSES
    approved = bool(getattr(validation, "approved", False)) and not abstained
    confidence = float(getattr(validation, "confidence", 0.0) or 0.0)
    if abstained:
        confidence = 0.0

    timestamp = float(getattr(validation, "timestamp", 0.0) or (time.time() if now is None else now))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "proposal_id": uuid.uuid4().hex,
        "source_decision_id": source_decision_id,
        "model": {
            "id": str(getattr(validation, "model_id", "") or "unavailable"),
            "version": model_version,
        },
        "evidence_refs": list(evidence) or ["gguf_validation"],
        "reasoning_summary": reason,
        "recommendations": (
            []
            if abstained
            else [
                {
                    "action": "support_entry" if approved else "decline_entry",
                    "symbol": symbol,
                    "rationale": reason,
                    "confidence": confidence,
                }
            ]
        ),
        "confidence": confidence,
        "abstained": abstained,
        "issued_at": timestamp,
        "expires_at": timestamp + float(ttl_seconds),
        "provenance": {"producer": producer, "trace_id": source_decision_id},
    }
    if abstained:
        payload["abstention_reason"] = f"model produced no verdict: {status}"

    return parse_reasoning_proposal(payload, now=now)


def proposal_recommends_entry(result: ProposalResult) -> bool:
    """True only for an accepted, non-abstained proposal supporting an entry.

    This is an *advisory* read of the proposal. It is never an authorisation and
    must be combined with deterministic governance and risk evaluation.
    """
    if not result.accepted or result.proposal is None:
        return False
    if result.proposal.abstained:
        return False
    return any(
        item.action == "support_entry" for item in result.proposal.recommendations
    )


def iter_reference_ids(result: ProposalResult) -> Iterable[str]:
    """Yield the evidence references of an accepted proposal."""
    if result.proposal is None:
        return ()
    return result.proposal.evidence_refs
