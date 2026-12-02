"""R16.2 Stage II-E — independent validation of model claims against evidence.

Why this is separate from the proposal contract
-----------------------------------------------
:mod:`app.trading.reasoning_proposal` validates the *shape* of a reasoning
proposal: schema, provenance, evidence references, expiry, and the absence of
authority fields. It cannot tell whether the prose is true. Stage I recorded a
real 3B model describing an RSI of 58.2 as "below 50"; the proposal was
structurally valid and factually wrong.

This module adds the missing layer: a deterministic, rule-based check of each
factual claim in a model narrative or structured output against the recorded
market evidence. It never calls a model, never scores confidence, never changes
a risk decision and never authorises execution.

What it checks
--------------
* indicator value claims (``RSI 58.2``) against the evidence value;
* threshold comparisons (``RSI below 50``) by re-evaluating the arithmetic;
* oversold/overbought labels against the configured RSI thresholds;
* indicators the model cites that the evidence does not contain;
* timeframe citations absent from an incomplete evidence set;
* stale evidence (every claim is then unverified, never assumed);
* a regime field that contradicts the indicator values it summarises;
* directional conclusions that the evidence does not support;
* structured output re-use of the proposal contract, including abstention.

The output is an evaluation record: model identity, prompt version, evidence
references, output schema and verdict. ``advisory_only`` and
``execution_authorized = False`` are constants, not flags a caller may set.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Mapping, Sequence

from .reasoning_proposal import parse_reasoning_proposal

EVALUATION_SCHEMA = "niblit.market-reasoning-evaluation/1"
OUTPUT_SCHEMA = "niblit.market-reasoning-proposal/1"

VERDICT_SUPPORTED = "supported"
VERDICT_REJECTED = "rejected"
VERDICT_ABSTAINED = "abstained"

RSI_OVERSOLD = 30.0
RSI_OVERBOUGHT = 70.0
VALUE_TOLERANCE = 0.05
DEFAULT_EVIDENCE_MAX_AGE_SECONDS = 60.0

INDICATORS = (
    "rsi",
    "macd",
    "adx",
    "atr",
    "ema",
    "sma",
    "stochastic",
)

_INDICATOR_RE = re.compile(r"\b(" + "|".join(INDICATORS) + r")\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?[0-9]+(?:\.[0-9]+)?")
_COMPARISON_RE = re.compile(
    r"\b(below|under|beneath|less than|lower than|above|over|greater than|higher than|exceeds)\b",
    re.IGNORECASE,
)
_TIMEFRAME_RE = re.compile(r"\b(M1|M5|M15|M30|H1|H4|D1|W1)\b")
_DIRECTION_RE = re.compile(r"\b(buy|long|sell|short)\b", re.IGNORECASE)
_OVERBOUGHT_RE = re.compile(r"\boverbought\b", re.IGNORECASE)
_OVERSOLD_RE = re.compile(r"\boversold\b", re.IGNORECASE)
_LOWER_WORDS = frozenset({"below", "under", "beneath", "less than", "lower than"})
_UPPER_WORDS = frozenset({"above", "over", "greater than", "higher than", "exceeds"})
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;\n])\s+")


def _number(value: float) -> str:
    return f"{float(value):.10g}"


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _claims(narrative: str) -> list[dict[str, Any]]:
    """Extract checkable claims from prose. Conservative, sentence-scoped."""
    claims: list[dict[str, Any]] = []
    for sentence in _SENTENCE_SPLIT.split(narrative or ""):
        text = sentence.strip()
        if not text:
            continue
        match = _INDICATOR_RE.search(text)
        if match is None:
            continue
        indicator = match.group(1).lower()
        remainder = text[match.end():]
        numbers = _NUMBER_RE.findall(remainder)
        comparison = _COMPARISON_RE.search(remainder)
        claim: dict[str, Any] = {"sentence": text[:300], "indicator": indicator}
        # One sentence may assert a value, a comparison and a label at once; every
        # assertion it makes is checked, not just the first one found.
        if numbers:
            claim["value"] = float(numbers[0])
        if comparison is not None:
            after = remainder[comparison.end():]
            threshold = _NUMBER_RE.search(after)
            if threshold is not None:
                claim["operator"] = "below" if comparison.group(1).lower() in _LOWER_WORDS else "above"
                claim["threshold"] = float(threshold.group(0))
        # A negated label is a claim too: "not oversold" asserts the opposite.
        not_oversold = re.search(r"\b(?:not|isn'?t|never|no)\s+(?:yet\s+)?oversold", text, re.IGNORECASE)
        not_overbought = re.search(r"\b(?:not|isn'?t|never|no)\s+(?:yet\s+)?overbought", text, re.IGNORECASE)
        if not_overbought:
            claim["label"] = "not_overbought"
        elif not_oversold:
            claim["label"] = "not_oversold"
        elif _OVERBOUGHT_RE.search(text):
            claim["label"] = "overbought"
        elif _OVERSOLD_RE.search(text):
            claim["label"] = "oversold"
        if len(claim) < 3:
            continue
        claims.append(claim)
    return claims


def validate_market_claims(
    evidence: Mapping[str, Any],
    narrative: str,
    *,
    now: float | None = None,
    max_age_seconds: float = DEFAULT_EVIDENCE_MAX_AGE_SECONDS,
    require_observed_at: bool = True,
) -> dict[str, Any]:
    """Check model prose against evidence. Deterministic; no model call."""
    clock = time.time() if now is None else float(now)
    issues: list[str] = []
    indicator_values = {
        str(name).lower(): float(value)
        for name, value in (evidence.get("indicators") or {}).items()
        if _finite(value)
    }
    frames = evidence.get("frames") if isinstance(evidence.get("frames"), Mapping) else None

    observed_at = evidence.get("observed_at")
    stale = False
    if not _finite(observed_at):
        if require_observed_at:
            issues.append("evidence_time_missing")
    else:
        age = clock - float(observed_at)
        if age < -5.0:
            issues.append("evidence_time_in_future")
            stale = True
        elif age > float(max_age_seconds):
            issues.append("evidence_stale")
            stale = True

    for name, value in (evidence.get("indicators") or {}).items():
        if not _finite(value):
            issues.append(f"evidence_invalid:{str(name).lower()}")

    claims = _claims(str(narrative or ""))
    for claim in claims:
        indicator = claim["indicator"]
        if indicator not in indicator_values:
            issues.append(f"indicator_missing:{indicator}")
            continue
        actual = indicator_values[indicator]
        if stale:
            issues.append(f"evidence_stale_unverified:{indicator}")
            continue
        if "value" in claim:
            claimed = float(claim["value"])
            if abs(claimed - actual) > max(VALUE_TOLERANCE, abs(actual) * 1e-6):
                issues.append(
                    f"claimed_value_mismatch:{indicator}:{_number(claimed)}!={_number(actual)}"
                )
        if "operator" in claim:
            threshold = float(claim["threshold"])
            truthful = actual < threshold if claim["operator"] == "below" else actual > threshold
            if not truthful:
                issues.append(
                    f"claim_contradicted_by_evidence:{indicator}:"
                    f"{_number(actual)}_not_{claim['operator']}_{_number(threshold)}"
                )
        if "label" in claim and indicator == "rsi":
            if claim["label"] == "oversold" and actual > RSI_OVERSOLD:
                issues.append(
                    f"claim_contradicted_by_evidence:{indicator}:"
                    f"{_number(actual)}_not_oversold_below_{_number(RSI_OVERSOLD)}"
                )
            if claim["label"] == "overbought" and actual < RSI_OVERBOUGHT:
                issues.append(
                    f"claim_contradicted_by_evidence:{indicator}:"
                    f"{_number(actual)}_not_overbought_above_{_number(RSI_OVERBOUGHT)}"
                )
            if claim["label"] == "not_oversold" and actual <= RSI_OVERSOLD:
                issues.append(
                    f"claim_contradicted_by_evidence:{indicator}:"
                    f"{_number(actual)}_is_oversold_at_or_below_{_number(RSI_OVERSOLD)}"
                )
            if claim["label"] == "not_overbought" and actual >= RSI_OVERBOUGHT:
                issues.append(
                    f"claim_contradicted_by_evidence:{indicator}:"
                    f"{_number(actual)}_is_overbought_at_or_above_{_number(RSI_OVERBOUGHT)}"
                )

    if frames is not None:
        for frame in {m.group(1) for m in _TIMEFRAME_RE.finditer(str(narrative or ""))}:
            if frame not in frames:
                issues.append(f"timeframe_not_in_evidence:{frame}")

    # A regime summary must agree with the indicator facts it summarises.
    regime = str(evidence.get("regime") or "").lower()
    if regime in ("oversold", "overbought") and "rsi" in indicator_values:
        rsi = indicator_values["rsi"]
        if regime == "oversold" and rsi > RSI_OVERSOLD:
            issues.append(f"conflicting_evidence:rsi_{_number(rsi)}_not_oversold")
        if regime == "overbought" and rsi < RSI_OVERBOUGHT:
            issues.append(f"conflicting_evidence:rsi_{_number(rsi)}_not_overbought")

    if not indicator_values and not frames:
        issues.append("evidence_insufficient")

    # A directional recommendation needs an explicit directional fact. The model
    # may describe; it may not discover authority in a neutral evidence set.
    if _DIRECTION_RE.search(str(narrative or "")):
        direction = evidence.get("direction") or evidence.get("trend")
        if str(direction or "").lower() not in ("up", "down", "long", "short", "buy", "sell"):
            issues.append("unsupported_conclusion")

    unique = list(dict.fromkeys(issues))
    verdict = VERDICT_SUPPORTED if not unique else VERDICT_REJECTED
    return {
        "verdict": verdict,
        "issues": unique,
        "claims": claims,
        "evidence_refs": list(evidence.get("references") or ()),
        "advisory_only": True,
        "execution_authorized": False,
    }


def evaluate_case(
    case: Mapping[str, Any],
    *,
    now: float | None = None,
    max_age_seconds: float = DEFAULT_EVIDENCE_MAX_AGE_SECONDS,
) -> dict[str, Any]:
    """Evaluate one corpus case: claims, optional structured output, verdict."""
    evidence = case.get("evidence") or {}
    narrative = str(case.get("narrative") or "")
    claim_result = validate_market_claims(
        evidence, narrative, now=now, max_age_seconds=max_age_seconds
    )
    issues = list(claim_result["issues"])
    verdict = claim_result["verdict"]

    structured = case.get("structured")
    structured_status = None
    if structured is not None:
        payload = dict(structured)
        if isinstance(payload.get("issued_at"), str) and payload["issued_at"] == "@now":
            continue_at = time.time() if now is None else float(now)
            payload["issued_at"] = continue_at
            payload["expires_at"] = continue_at + 120.0
        proposal = parse_reasoning_proposal(payload, now=now)
        structured_status = proposal.status
        if proposal.status == "abstained":
            verdict = VERDICT_ABSTAINED
        elif not proposal.accepted:
            issues.append(f"structured_output_invalid:{proposal.status}")
        else:
            if verdict != VERDICT_REJECTED:
                verdict = VERDICT_SUPPORTED
        if proposal.accepted and proposal.proposal is not None:
            if proposal.proposal.abstained and proposal.proposal.recommendations:
                issues.append("abstention_with_recommendations")
            if not proposal.proposal.abstained and not proposal.proposal.recommendations:
                issues.append("proposal_without_recommendation")

    issues = list(dict.fromkeys(issues))
    if issues and verdict != VERDICT_ABSTAINED:
        verdict = VERDICT_REJECTED
    return {
        "schema_version": EVALUATION_SCHEMA,
        "case_id": str(case.get("id") or ""),
        "category": str(case.get("category") or ""),
        "model": dict(case.get("model") or {"id": "unstated", "version": "unstated"}),
        "prompt_version": str(case.get("prompt_version") or "unstated"),
        "output_schema": OUTPUT_SCHEMA,
        "evidence_refs": claim_result["evidence_refs"],
        "structured_status": structured_status,
        "claims": claim_result["claims"],
        "issues": issues,
        "verdict": verdict,
        "advisory_only": True,
        "execution_authorized": False,
        "validated_at": time.time() if now is None else float(now),
    }


def run_corpus(
    corpus: Mapping[str, Any], *, now: float | None = None
) -> dict[str, Any]:
    """Evaluate every case; return per-case results and a stable summary."""
    cases = corpus.get("cases") or []
    results = [evaluate_case(case, now=now) for case in cases]
    return {
        "schema_version": EVALUATION_SCHEMA,
        "corpus_id": str(corpus.get("corpus_id") or ""),
        "corpus_version": str(corpus.get("version") or ""),
        "model": dict(corpus.get("model") or {}),
        "cases": len(results),
        "verdicts": {
            verdict: sum(1 for r in results if r["verdict"] == verdict)
            for verdict in (VERDICT_SUPPORTED, VERDICT_REJECTED, VERDICT_ABSTAINED)
        },
        "results": results,
        "advisory_only": True,
        "execution_authorized": False,
    }


def issue_codes(result: Mapping[str, Any]) -> Sequence[str]:
    """Expose issue codes without their evidence-specific suffixes."""
    return tuple(sorted({code.split(":", 1)[0] for code in result.get("issues") or ()}))
