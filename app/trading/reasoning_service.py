"""Model reasoning service — the Cloud half of the reasoning-proposal edge.

The service answers one question per request: given the deterministic decision
Core has already made and the market evidence behind it, does the model agree,
disagree, or decline? Its answer is evidence, never authority.

Fail-closed behaviour is the whole point of this module:

* no model            -> ``abstained`` with ``advisor_model_unavailable``
* inference raised    -> ``abstained`` with ``advisor_model_inference_error``
* unparseable output  -> ``abstained`` with ``advisor_response_invalid``
* model says reject   -> ``abstained`` with ``advisor_model_rejected``

Every produced document is validated against the shared JSON Schema before it
leaves the process, and is written to the append-only ledger so a later audit
can recover model identity, prompt/response digests and the evidence ids.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any

from . import telemetry
from .api_models import ReasoningProposalRequest
from .contract import CONTRACT_ID, conforms_or_raise, validate_document
from .model_access import active_model_id, get_model_manager, weights_sha256
from .validation_ledger import get_validation_ledger

logger = logging.getLogger(__name__)

PRODUCER = "niblit.cloud.trading.reasoning_service/1"
TTL_SECONDS = 300.0
ABSTAIN_REASONS = frozenset(
    {
        "advisor_model_unavailable",
        "advisor_model_inference_error",
        "advisor_response_invalid",
        "advisor_model_rejected",
        "advisor_model_abstained",
    }
)

_PROMPT_TEMPLATE = """You are an advisory market analyst for an automated trading desk. A deterministic rule set has already selected a trade direction. Your role is to decide whether you agree with it, disagree with it, or decline to judge.

You cannot create, size, or upgrade a trade. A disagreement or a decline withdraws the trade; an agreement grants nothing.

Symbol: {symbol} ({timeframe})
Deterministic direction selected: {side}
Rule confidence: {confidence:.3f}
Proposed entry: {entry}
Stop: {stop}
Target: {target}
Model-visible evidence ids: {evidence}

Market context:
Regime: {regime}
Trend: {trend}
Momentum: {momentum}
Volatility: {volatility}
Context confidence: {market_confidence:.3f}
Context thesis: {thesis}

Recent bars (most recent last, timestamp open high low close volume):
{bars}

Respond with JSON only, no prose:
{{"decision": "approve|reject|abstain", "confidence": 0.0-1.0, "rationale": "one sentence"}}"""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _strip_fences(raw: str) -> str:
    if "```json" in raw:
        return raw.split("```json", 1)[1].split("```", 1)[0].strip()
    if "```" in raw:
        return raw.split("```", 1)[1].split("```", 1)[0].strip()
    return raw.strip()


class ReasoningService:
    """Produces contract-shaped reasoning proposals from the local model."""

    def __init__(self) -> None:
        self._ledger = get_validation_ledger()

    # ── Public API ───────────────────────────────────────────────────────────

    def propose(
        self,
        request: ReasoningProposalRequest,
        *,
        correlation_id: str = "",
        model_manager: Any | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Return ``(proposal_document, ledger_appended)``."""
        created = time.time()
        prompt = self._build_prompt(request)
        prompt_sha = _sha256_text(prompt)
        correlation = correlation_id or request.correlation_id
        base = self._base(request, created, prompt_sha, correlation)

        with telemetry.span(
            "gguf_inference",
            **{
                "niblit.contract": CONTRACT_ID,
                "niblit.decision_id": request.decision_id,
                "niblit.correlation_id": correlation,
                "niblit.symbol": request.symbol,
                "niblit.side": request.side,
                "niblit.prompt_sha256": prompt_sha,
            },
        ) as inference_span:
            model = model_manager if model_manager is not None else get_model_manager()
            if model is None:
                return self._finish(
                    self._abstain(
                        {**base, "model_id": "unknown"},
                        "advisor_model_unavailable",
                        "No local model is available; the advisor declined.",
                    ),
                    request,
                )
            model_id = active_model_id(model)
            if not model_id:
                # A manager that resolves no active model cannot reason, and
                # calling it would report a transport-style failure for what is
                # simply an absent model.
                return self._finish(
                    self._abstain(
                        {**base, "model_id": "unknown"},
                        "advisor_model_unavailable",
                        "No model is loaded; the advisor declined.",
                    ),
                    request,
                )
            try:
                response = model.chat(
                    model_id=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=256,
                )
                raw = _strip_fences(str(getattr(response, "text", "") or ""))
            except Exception as exc:
                logger.error("ReasoningService: inference error: %s", exc)
                inference_span.set_attribute("niblit.error_class", type(exc).__name__)
                return self._finish(
                    self._abstain(
                        {**base, "model_id": model_id or "unknown"},
                        "advisor_model_inference_error",
                        "Model inference failed; the advisor declined.",
                    ),
                    request,
                )
            inference_span.set_attribute("niblit.model_id", model_id)
            inference_span.set_attribute("niblit.response_sha256", _sha256_text(raw) if raw else "")

        weights_sha = weights_sha256(model, model_id)
        provenance = {
            "model_id": model_id or "unknown",
            "response_sha256": _sha256_text(raw) if raw else "",
            "weights_sha256": weights_sha,
        }
        return self._finish(
            self._interpret(raw, {**base, **provenance}, side=request.side), request
        )

    # ── Document assembly ────────────────────────────────────────────────────

    def _base(
        self,
        request: ReasoningProposalRequest,
        created: float,
        prompt_sha: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return {
            "contract": CONTRACT_ID,
            "proposal_id": uuid.uuid4().hex,
            "model_id": "",
            "proposed_side": "abstain",
            "confidence": 0.0,
            "rationale": "",
            "created_at": created,
            "expires_at": created + TTL_SECONDS,
            "producer": PRODUCER,
            "input_evidence_ids": list(dict.fromkeys(i for i in request.input_evidence_ids if i)),
            "abstained": True,
            "status": "unavailable",
            "prompt_sha256": prompt_sha,
            "decision_id": request.decision_id,
            "correlation_id": correlation_id,
            # Echo the originating validation identity. Cloud must never mint
            # one: an advisory proposal is not a validation record, and a
            # random id here would fabricate provenance the ADR forbids
            # (ADR 2026-11-28, decision 5). Empty means "no validation at this
            # advisory stage" and is carried explicitly.
            "validation_id": str(getattr(request, "validation_id", "") or "")[:128],
        }

    @staticmethod
    def _abstain(base: dict[str, Any], reason: str, rationale: str) -> dict[str, Any]:
        if reason not in ABSTAIN_REASONS:
            raise ValueError(f"Unregistered abstention reason: {reason}")
        return {
            **base,
            "abstained": True,
            "proposed_side": "abstain",
            "confidence": 0.0,
            "rationale": rationale,
            "abstain_reason": reason,
        }

    def _interpret(
        self, raw: str, base: dict[str, Any], *, side: str
    ) -> dict[str, Any]:
        """Map the model's JSON answer onto the contract."""
        if not raw:
            return self._abstain(base, "advisor_response_invalid",
                                 "The model returned an empty response.")
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            logger.warning("ReasoningService: unparseable model response")
            return self._abstain(base, "advisor_response_invalid",
                                 "The model response was not JSON.")
        if not isinstance(parsed, dict):
            return self._abstain(base, "advisor_response_invalid",
                                 "The model response was not a JSON object.")
        decision = str(parsed.get("decision", "")).strip().lower()
        rationale = str(parsed.get("rationale", ""))[:2000]
        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = min(1.0, max(0.0, confidence))
        if decision == "approve":
            return {
                **base,
                "abstained": False,
                "proposed_side": side,
                "confidence": confidence,
                "rationale": rationale or "Model agreed with the deterministic selection.",
                "status": "ok",
            }
        if decision == "reject":
            document = self._abstain(base, "advisor_model_rejected",
                                     rationale or "The model rejected the proposed trade.")
        elif decision == "abstain":
            document = self._abstain(base, "advisor_model_abstained",
                                     rationale or "The model declined to judge.")
        else:
            document = self._abstain(base, "advisor_response_invalid",
                                     "The model response did not contain a known decision.")
        return {**document, "status": "ok" if decision in ("reject", "abstain") else document["status"]}

    def _finish(
        self, document: dict[str, Any], request: ReasoningProposalRequest
    ) -> tuple[dict[str, Any], bool]:
        violations = validate_document(document)
        if violations:
            logger.error("ReasoningService: produced an off-contract document: %s", violations)
            document = self._abstain(
                {**document, "abstained": True, "proposed_side": "abstain"},
                "advisor_response_invalid",
                "The produced proposal failed contract validation and was withdrawn.",
            )
        conforms_or_raise(document)
        stored = self._ledger.record_proposal(document, symbol=request.symbol, side=request.side)
        if not stored:
            logger.error("ReasoningService: ledger write failed for %s", document["proposal_id"])
        return document, stored

    # ── Prompt ───────────────────────────────────────────────────────────────

    def _build_prompt(self, request: ReasoningProposalRequest) -> str:
        market = request.market
        bars = "\n".join(
            f"{c.timestamp} {c.open} {c.high} {c.low} {c.close} {c.volume}"
            for c in market.candles[-40:]
        )
        return _PROMPT_TEMPLATE.format(
            symbol=request.symbol,
            timeframe=market.timeframe,
            side=request.side,
            confidence=request.confidence,
            entry=request.entry_price if request.entry_price is not None else "unknown",
            stop=request.stop_loss if request.stop_loss is not None else "unknown",
            target=request.take_profit if request.take_profit is not None else "unknown",
            evidence=", ".join(request.input_evidence_ids) or "none supplied",
            regime=market.regime,
            trend=market.trend,
            momentum=market.momentum,
            volatility=market.volatility,
            market_confidence=market.confidence,
            thesis=market.thesis or "none",
            bars=bars or "none supplied",
        )


_service: ReasoningService | None = None


def get_reasoning_service() -> ReasoningService:
    global _service
    if _service is None:
        _service = ReasoningService()
    return _service


def reset_reasoning_service() -> None:
    global _service
    _service = None
