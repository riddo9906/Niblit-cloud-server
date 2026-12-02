"""R16 Phase 1 — explicit decision authority.

The pipeline previously reduced five unrelated responsibilities to one boolean:
``TradeIntent.approved``. That boolean conflated the model's advisory opinion,
the deterministic governance state, the independent risk evaluation, the
execution authorisation and the broker outcome.

This module represents them independently and derives execution authorisation
from them. The derivation is total and deterministic:

* a model's positive verdict is **not** an authorisation;
* a governance verdict is **not** a substitute for risk evaluation;
* execution authorisation is **not** broker confirmation;
* a missing or unevaluated stage never authorises.

Ownership of each responsibility (see
``docs/INTERFACE_AND_AUTHORITY_GOVERNANCE.md``):

===============  ============================================================
Stage            Authoritative owner
===============  ============================================================
Evidence         ``market_adapter`` / ``market_intelligence``
Reasoning        ``gguf_validator`` (advisory only)
Proposal         ``reasoning_proposal`` (versioned contract, advisory)
Governance       Niblit core constitutional layer (not Cloud)
Risk             ``risk_engine`` (deterministic)
Authorisation    ``authority.evaluate_execution_authorization``
Execution        ``freqtrade_adapter`` (delegates to the Core human ticket)
Reconciliation   ``freqtrade_adapter`` / ``execution_feedback``
===============  ============================================================
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# ── canonical cross-repository record ────────────────────────────────────────
#
# ``niblit.authority-record/1`` is owned by Niblit Core and implemented here
# with identical semantics. The record is a wire format: Cloud may not import
# Core's package, so the cross-repository conformance tests assert that this
# implementation produces and accepts exactly the same records.

AUTHORITY_RECORD_SCHEMA = "niblit.authority-record/1"

# ── stage statuses ───────────────────────────────────────────────────────────
#
# Defined before ``PROPOSAL_STATUSES`` because that frozenset is built from
# them; keeping the definitions last made this module raise ``NameError`` on
# import, which silently disabled every authority derivation in Cloud.

STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_NOT_EVALUATED = "not_evaluated"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_ERROR = "error"
STATUS_NOT_ATTEMPTED = "not_attempted"

STAGE_OWNERS = {
    "evidence": "evidence_source",
    "context": "context_builder",
    "reasoning": "model_runtime",
    "proposal": "reasoning_proposal_contract",
    "governance": "niblit_core.constitutional_layer",
    "risk": "risk_engine",
    "authorization": "authority_contract",
    "execution": "execution_adapter",
    "reconciliation": "execution_feedback",
}

AUTHORITY_STAGES = (
    "evidence",
    "context",
    "reasoning",
    "proposal",
    "governance",
    "risk",
    "authorization",
    "execution",
    "reconciliation",
)

REQUIRED_STAGES = ("reasoning", "risk")

PROPOSAL_STATUSES = frozenset(
    {
        "valid",
        "abstained",
        "malformed",
        "unsupported_schema",
        "unknown_fields",
        "authority_field_rejected",
        "invalid_provenance",
        "invalid_evidence_refs",
        "expired",
        "duplicate",
        "replay",
        STATUS_NOT_APPLICABLE,
        STATUS_NOT_EVALUATED,
        STATUS_REJECTED,
        STATUS_ERROR,
    }
)

REASON_AUTHORIZED = "reasoning_and_risk_approved"
REASON_MISSING_STAGE = "missing_required_stage"
REASON_AUTHORITY_CLAIM_REJECTED = "authority_claim_rejected"

STAGES = (
    "reasoning",
    "proposal",
    "governance",
    "risk",
    "authorization",
    "execution",
    "reconciliation",
)

# Reasons that are stable enough to assert on.
REASON_REASONING_NOT_APPROVED = "reasoning_not_approved"
REASON_RISK_NOT_APPROVED = "risk_not_approved"
REASON_SIZING_NOT_APPROVED = "sizing_not_approved"
REASON_GOVERNANCE_REJECTED = "governance_rejected"
REASON_GOVERNANCE_UNEVALUATED = "governance_not_evaluated"
REASON_PROPOSAL_NOT_ACCEPTED = "reasoning_proposal_not_accepted"
REASON_STAGE_ERROR = "stage_error"


@dataclass(frozen=True)
class StageAuthority:
    """One stage's independent authority state."""

    stage: str
    status: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "status": self.status, "reason": self.reason}


@dataclass(frozen=True)
class ExecutionAuthorization:
    """Independent authority states plus the derived authorisation.

    ``execution_authorized`` is derived, never asserted by a caller. It is true
    only when every required stage approved. It says nothing about the broker:
    ``broker_status`` and ``reconciliation_status`` record that separately.
    """

    execution_authorized: bool
    reason: str
    reasoning_status: str
    governance_status: str
    risk_status: str
    authorization_status: str
    broker_status: str = STATUS_NOT_ATTEMPTED
    reconciliation_status: str = STATUS_NOT_ATTEMPTED
    stages: tuple[StageAuthority, ...] = field(default_factory=tuple)

    def status_of(self, stage: str) -> str:
        for item in self.stages:
            if item.stage == stage:
                return item.status
        return STATUS_NOT_APPLICABLE

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_authorized": self.execution_authorized,
            "reason": self.reason,
            "reasoning_status": self.reasoning_status,
            "governance_status": self.governance_status,
            "risk_status": self.risk_status,
            "authorization_status": self.authorization_status,
            "broker_status": self.broker_status,
            "reconciliation_status": self.reconciliation_status,
            "stages": [item.to_dict() for item in self.stages],
        }

    def as_pairs(self) -> tuple[tuple[str, str], ...]:
        """Compact, hashable stage/status view for frozen dataclasses."""
        return tuple((item.stage, item.status) for item in self.stages)

    def to_authority_record(
        self,
        *,
        subject: str = "",
        trace_id: str = "",
        evidence_status: str = STATUS_NOT_EVALUATED,
        context_status: str = STATUS_NOT_APPLICABLE,
        evaluated_at: float | None = None,
    ) -> dict[str, Any]:
        """Serialise to the canonical ``niblit.authority-record/1`` wire format.

        ``execution_authorized`` is copied from the derived field; downstream
        stages (execution, reconciliation) are recorded but never re-derive it.
        """
        statuses = {item.stage: item.status for item in self.stages}
        canonical = {
            "evidence": _normalise(evidence_status),
            "context": _normalise(context_status, STATUS_NOT_APPLICABLE),
            "reasoning": _normalise(statuses.get("reasoning", STATUS_NOT_EVALUATED)),
            "proposal": _normalise(statuses.get("proposal"), STATUS_NOT_APPLICABLE),
            "governance": _normalise(statuses.get("governance"), STATUS_NOT_APPLICABLE),
            "risk": _normalise(statuses.get("risk", STATUS_NOT_EVALUATED)),
        }
        derived, reason = derive_execution_authorized(statuses)
        stages = [
            _stage_record("evidence", canonical["evidence"]),
            _stage_record("context", canonical["context"]),
            _stage_record("reasoning", canonical["reasoning"]),
            _stage_record("proposal", canonical["proposal"]),
            _stage_record(
                "governance",
                canonical["governance"],
                reason=next(
                    (item.reason for item in self.stages if item.stage == "governance"),
                    "",
                ),
            ),
            _stage_record("risk", canonical["risk"]),
            _stage_record(
                "authorization",
                STATUS_APPROVED if derived else STATUS_REJECTED,
                reason=reason,
            ),
            _stage_record("execution", self.broker_status),
            _stage_record("reconciliation", self.reconciliation_status),
        ]
        return {
            "schema_version": AUTHORITY_RECORD_SCHEMA,
            "subject": str(subject or ""),
            "trace_id": str(trace_id or ""),
            "stages": stages,
            "execution_authorized": derived,
            "reason": reason,
            "execution_projection": {
                "approved": derived,
                "derived_from": "execution_authorized",
            },
            "evaluated_at": float(
                evaluated_at if evaluated_at is not None else time.time()
            ),
        }


def _normalise(status: Any, default: str = STATUS_NOT_EVALUATED) -> str:
    value = str(status or "").strip().lower()
    return value or default


def evaluate_execution_authorization(
    *,
    reasoning_status: str,
    risk_status: str,
    governance_status: str = STATUS_NOT_APPLICABLE,
    governance_reason: str = "",
    proposal_status: str | None = None,
    sizing_status: str | None = None,
    extra_stages: Sequence[StageAuthority] = (),
) -> ExecutionAuthorization:
    """Derive execution authorisation from independent stage states.

    ``governance_status`` defaults to ``not_applicable`` because Cloud owns no
    governance authority: the constitutional verdict is produced by Niblit core
    and reaches Cloud as part of the human-ticket flow. An explicit governance
    status of ``rejected``, ``not_evaluated`` or ``error`` always blocks.

    A ``proposal_status`` is optional. When supplied, it must be an accepted
    proposal status (``valid`` or ``abstained`` is *not* sufficient by itself:
    only ``valid`` proceeds, because an abstention recommends nothing).

    ``sizing_status`` is the deterministic position-sizing verdict
    (:mod:`app.trading.fx_sizing`). Sizing is a risk calculation, not a second
    authority: a rejected or unevaluated sizing decision makes the **risk**
    stage unable to approve, because a trade with no permitted volume is not
    within the account's risk limits. The canonical
    ``niblit.authority-record/1`` wire format is unchanged (it is owned by
    Core), so this is folded into the risk stage rather than added to it.
    """
    reasoning = _normalise(reasoning_status)
    risk = _normalise(risk_status)
    governance = _normalise(governance_status, STATUS_NOT_EVALUATED)
    proposal = _normalise(proposal_status, STATUS_NOT_APPLICABLE) if proposal_status else None
    sizing = _normalise(sizing_status, STATUS_NOT_EVALUATED) if sizing_status is not None else None

    blockers: list[str] = []

    if reasoning != STATUS_APPROVED:
        blockers.append(REASON_REASONING_NOT_APPROVED)
    if proposal is not None and proposal != "valid":
        blockers.append(REASON_PROPOSAL_NOT_ACCEPTED)
    if sizing is not None and sizing != STATUS_APPROVED:
        blockers.append(REASON_SIZING_NOT_APPROVED)
        risk = STATUS_REJECTED
    if governance in (STATUS_REJECTED, STATUS_ERROR):
        blockers.append(REASON_GOVERNANCE_REJECTED)
    elif governance not in (STATUS_APPROVED, STATUS_NOT_APPLICABLE):
        blockers.append(REASON_GOVERNANCE_UNEVALUATED)
    if risk == STATUS_ERROR:
        blockers.append(REASON_STAGE_ERROR)
    elif risk != STATUS_APPROVED:
        blockers.append(REASON_RISK_NOT_APPROVED)

    authorized = not blockers
    reason = "reasoning_and_risk_approved" if authorized else blockers[0]

    stages = [
        StageAuthority("reasoning", reasoning),
        StageAuthority("proposal", proposal or STATUS_NOT_APPLICABLE),
        StageAuthority(
            "governance",
            governance,
            governance_reason or (
                "cloud_has_no_governance_authority"
                if governance == STATUS_NOT_APPLICABLE
                else ""
            ),
        ),
        StageAuthority("risk", risk),
        StageAuthority(
            "sizing",
            sizing or STATUS_NOT_APPLICABLE,
            "" if sizing is None else (
                "volume_within_risk_budget"
                if sizing == STATUS_APPROVED
                else "no_permitted_volume"
            ),
        ),
        StageAuthority(
            "authorization",
            STATUS_APPROVED if authorized else STATUS_REJECTED,
            reason,
        ),
        StageAuthority("execution", STATUS_NOT_ATTEMPTED),
        StageAuthority("reconciliation", STATUS_NOT_ATTEMPTED),
    ]
    stages.extend(extra_stages)

    return ExecutionAuthorization(
        execution_authorized=authorized,
        reason=reason,
        reasoning_status=reasoning,
        governance_status=governance,
        risk_status=risk,
        authorization_status=STATUS_APPROVED if authorized else STATUS_REJECTED,
        broker_status=STATUS_NOT_ATTEMPTED,
        reconciliation_status=STATUS_NOT_ATTEMPTED,
        stages=tuple(stages),
    )


def authorization_from_verdicts(
    *,
    validation: Any,
    risk: Any,
    proposal_status: str | None = None,
    governance_status: str = STATUS_NOT_APPLICABLE,
    governance_reason: str = "",
    sizing: Any = None,
    sizing_status: str | None = None,
) -> ExecutionAuthorization:
    """Convenience wrapper over the existing structured gates.

    ``validation`` is the advisory GGUF verdict, ``risk`` the deterministic
    assessment and ``sizing`` the deterministic position-sizing decision. A
    missing verdict object is ``not_evaluated``, never approved.

    ``sizing_status`` overrides the derived status. Passing ``not_evaluated``
    is how a caller says "sizing was required and did not happen"; leaving both
    arguments unset means the caller is not participating in the sizing stage
    at all (older call sites), and the stage is ``not_applicable``.
    """
    if sizing_status is None and sizing is not None:
        sizing_status = (
            STATUS_APPROVED if bool(getattr(sizing, "within_budget", False)) else STATUS_REJECTED
        )
    reasoning_status = (
        STATUS_APPROVED
        if bool(getattr(validation, "approved", False))
        else STATUS_REJECTED
        if validation is not None
        else STATUS_NOT_EVALUATED
    )
    if risk is None:
        risk_status = STATUS_NOT_EVALUATED
    elif bool(getattr(risk, "allowed", False)):
        risk_status = STATUS_APPROVED
    else:
        risk_status = STATUS_REJECTED

    return evaluate_execution_authorization(
        reasoning_status=reasoning_status,
        risk_status=risk_status,
        governance_status=governance_status,
        governance_reason=governance_reason,
        proposal_status=proposal_status,
        sizing_status=sizing_status,
    )


def describe(keys: Iterable[str]) -> dict[str, str]:
    """Return the documented authoritative owner of each stage."""
    return {key: STAGE_OWNERS.get(key, "unassigned") for key in keys}


# ── canonical record derivation and validation ───────────────────────────────


def _stage_record(
    stage: str, status: Any, *, reason: str = "", detail: str = ""
) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": _normalise(status),
        "owner": STAGE_OWNERS[stage],
        "reason": reason,
        "detail": detail,
    }


def derive_execution_authorized(
    statuses: dict[str, Any],
) -> tuple[bool, str]:
    """Derive authorization from stage statuses (canonical semantics).

    Identical to Core's ``derive_execution_authorized``. A missing proposal is
    ``not_applicable``; an abstained or malformed proposal blocks.
    """
    reasoning = _normalise(statuses.get("reasoning"), STATUS_NOT_EVALUATED)
    risk = _normalise(statuses.get("risk"), STATUS_NOT_EVALUATED)
    proposal = _normalise(statuses.get("proposal"), STATUS_NOT_APPLICABLE)
    governance = _normalise(statuses.get("governance"), STATUS_NOT_APPLICABLE)
    # Absent from a canonical record: unchanged derivation for every existing
    # producer. Present on a Cloud intent: a rejected or unevaluated sizing
    # decision blocks, because there is no permitted volume to authorise.
    sizing = _normalise(statuses.get("sizing"), STATUS_NOT_APPLICABLE)

    blockers: list[str] = []
    if reasoning != STATUS_APPROVED:
        blockers.append(REASON_REASONING_NOT_APPROVED)
    if proposal not in (STATUS_NOT_APPLICABLE, "valid"):
        blockers.append(REASON_PROPOSAL_NOT_ACCEPTED)
    if sizing not in (STATUS_APPROVED, STATUS_NOT_APPLICABLE):
        blockers.append(REASON_SIZING_NOT_APPROVED)
    if governance in (STATUS_REJECTED, STATUS_ERROR):
        blockers.append(REASON_GOVERNANCE_REJECTED)
    elif governance not in (STATUS_APPROVED, STATUS_NOT_APPLICABLE):
        blockers.append(REASON_GOVERNANCE_UNEVALUATED)
    if risk == STATUS_ERROR:
        blockers.append(REASON_STAGE_ERROR)
    elif risk != STATUS_APPROVED:
        blockers.append(REASON_RISK_NOT_APPROVED)

    if blockers:
        return False, blockers[0]
    return True, REASON_AUTHORIZED


def parse_authority_record(payload: Any) -> dict[str, Any]:
    """Validate an untrusted authority record and re-derive authorization.

    Mirrors Core: a record whose claimed authorization disagrees with the
    derivation from its own stages is rejected, so a model proposal or a
    downstream adapter cannot assert authority it does not own.
    """
    issues: list[str] = []
    if not isinstance(payload, dict):
        return {"valid": False, "issues": ["record_not_object"], "record": None}
    record = dict(payload)
    if record.get("schema_version") != AUTHORITY_RECORD_SCHEMA:
        issues.append("schema_version_unsupported")

    raw_stages = record.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return {"valid": False, "issues": issues + ["stages_missing"], "record": None}

    statuses: dict[str, str] = {}
    seen: set[str] = set()
    for item in raw_stages:
        if not isinstance(item, dict):
            issues.append("stage_not_object")
            continue
        stage = str(item.get("stage") or "")
        if stage not in AUTHORITY_STAGES:
            issues.append(f"stage_unknown:{stage}")
            continue
        if stage in seen:
            issues.append(f"stage_duplicate:{stage}")
            continue
        seen.add(stage)
        status = str(item.get("status") or "")
        allowed = PROPOSAL_STATUSES if stage == "proposal" else {
            "approved", "rejected", "not_evaluated", "not_applicable", "error",
            "not_attempted",
        }
        if status not in allowed:
            issues.append(f"stage_status_invalid:{stage}")
        if str(item.get("owner") or "") != STAGE_OWNERS[stage]:
            issues.append(f"stage_owner_invalid:{stage}")
        statuses[stage] = status

    for stage in REQUIRED_STAGES:
        if stage not in seen:
            issues.append(f"required_stage_missing:{stage}")
    if "authorization" not in seen:
        issues.append("authorization_stage_missing")

    derived, reason = derive_execution_authorized(statuses)
    if bool(record.get("execution_authorized")) != derived:
        issues.append(REASON_AUTHORITY_CLAIM_REJECTED)
    projection = record.get("execution_projection")
    if not isinstance(projection, dict):
        issues.append("execution_projection_missing")
    elif bool(projection.get("approved")) != derived:
        issues.append("projection_not_derived")
    elif str(projection.get("derived_from") or "") != "execution_authorized":
        issues.append("projection_not_derived")

    expected = STATUS_APPROVED if derived else STATUS_REJECTED
    if statuses.get("authorization") != expected:
        issues.append("authorization_status_mismatch")

    return {
        "valid": not issues,
        "issues": sorted(set(issues)),
        "derived_execution_authorized": derived,
        "derived_reason": reason,
        "record": record if not issues else None,
    }


def export_adapter_projection(authorization: ExecutionAuthorization) -> dict[str, Any]:
    """Return the derived ``approved`` compatibility projection.

    Adapters keep receiving ``approved``; it is always a projection of
    ``execution_authorized`` and never a second authority.
    """
    record = authorization.to_authority_record()
    return {
        "approved": bool(record["execution_authorized"]),
        "derived_from": "execution_authorized",
        "authority_record_schema": AUTHORITY_RECORD_SCHEMA,
        "authority_record_hash": hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:32],
    }
