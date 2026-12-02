"""Phase 5 — Local GGUF Validation.

Every TradeProposal must be validated by the locally loaded GGUF model.
The model evaluates structured data only — it never invents trades.

This gate FAILS CLOSED. An approval is returned only when a loaded
model produced a well-formed structured verdict that positively approves the
proposal with sufficient confidence. Model unavailability, missing evidence,
malformed or unrecognised responses, timeouts and inference errors are all
recorded as explicit rejections with a machine-readable ``status`` and
reason. No exception handler manufactures an approval.

Output is strict JSON. No natural language. No free-form reasoning.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Iterable

from .models import (
    GGUFValidation,
    MarketSnapshot,
    MarketState,
    PortfolioState,
    TradeProposal,
)

logger = logging.getLogger(__name__)

# Explicit, machine-readable outcomes. Only APPROVED permits execution.
STATUS_APPROVED = "approved"
STATUS_MODEL_REJECTED = "model_rejected"
STATUS_MODEL_UNAVAILABLE = "model_unavailable"
STATUS_MISSING_EVIDENCE = "missing_evidence"
STATUS_TIMEOUT = "timeout"
STATUS_PARSE_ERROR = "parse_error"
STATUS_INVALID_RESPONSE = "invalid_response"
STATUS_INFERENCE_ERROR = "inference_error"
STATUS_CONFIDENCE_TOO_LOW = "approval_confidence_below_threshold"
STATUS_CRITICAL_RISK = "critical_risk"

_ALLOWED_RISK_LEVELS = frozenset({"low", "medium", "high", "critical"})
_ALLOWED_SIDES = frozenset({"long", "short"})

# A model approval below this confidence is not sufficient to open a trade.
_MIN_APPROVAL_CONFIDENCE = 0.6
_DEFAULT_INFERENCE_TIMEOUT_SECONDS = 20.0


def _inference_timeout() -> float:
    """Return the configured validation inference timeout in seconds."""
    raw = os.getenv("NIBLIT_GGUF_VALIDATION_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_INFERENCE_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_INFERENCE_TIMEOUT_SECONDS
    return value if value > 0 else _DEFAULT_INFERENCE_TIMEOUT_SECONDS


_VALIDATION_PROMPT_TEMPLATE = """You are a trade validation system. Evaluate the following trade proposal and respond with ONLY a JSON object. No explanation. No natural language.

Market Snapshot:
{symbol} ({timeframe})
Price: {price}
ATR: {atr}
Spread: {spread}
Volume: {volume}

Market State:
Regime: {regime}
Trend: {trend}
Momentum: {momentum}
Volatility: {volatility}
Confidence: {market_confidence}

Trade Proposal:
Side: {side}
Entry: {entry}
Stop: {stop}
Target: {target}
Risk/Reward: {risk_reward}
Proposal Confidence: {proposal_confidence}

Portfolio:
Equity: {equity}
Open Positions: {open_positions}
Current Exposure: {exposure}
Daily PnL: {daily_pnl}

Respond with JSON only:
{{"approve": true/false, "confidence": 0.0-1.0, "risk_level": "low/medium/high/critical", "warnings": [], "reason": "..."}}"""


class GGUFValidator:
    """Validates TradeProposals using the local GGUF model.

    The model receives structured market data and returns a structured
    JSON validation. No free-form reasoning. No trade invention.

    Failure is always a rejection: ``approved`` is never set by a fallback.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._validation_history: list[GGUFValidation] = []
        self._max_history = 500
        self._model_manager = None
        logger.info("GGUFValidator initialized (fail-closed)")

    def _get_model(self) -> Any:
        """Get the local GGUF model manager, or ``None`` when unavailable."""
        if self._model_manager is None:
            try:
                from app.main import ModelManager
                from app.config import get_config
                cfg = get_config()
                self._model_manager = ModelManager(cfg.model_map, cfg.default_model, config=cfg)
            except Exception as exc:
                logger.warning("GGUFValidator: cannot access model: %s", exc)
                return None
        return self._model_manager

    # ── public API ────────────────────────────────────────────────────────────

    def validate(
        self,
        proposal: TradeProposal,
        snapshot: MarketSnapshot | None = None,
        state: MarketState | None = None,
        portfolio: PortfolioState | None = None,
    ) -> GGUFValidation:
        """Validate a TradeProposal through the local GGUF model.

        Returns a structured GGUFValidation. The result is an approval only
        when a loaded model returned a valid verdict approving the proposal.
        Any other outcome is an explicit, traceable rejection.
        """
        model = self._get_model()
        if model is None:
            return self._reject(
                STATUS_MODEL_UNAVAILABLE,
                "Local GGUF model manager is unavailable; no validation performed",
                warning="local_model_unavailable",
            )

        try:
            model_id = model.get_active_model_id() or ""
        except Exception as exc:
            logger.warning("GGUFValidator: cannot resolve active model: %s", exc)
            return self._reject(
                STATUS_MODEL_UNAVAILABLE,
                "Active GGUF model could not be resolved",
                warning="active_model_unresolved",
            )
        if not model_id:
            return self._reject(
                STATUS_MODEL_UNAVAILABLE,
                "No active GGUF model is loaded; no validation performed",
                warning="no_active_model",
            )

        missing = self._missing_evidence(proposal, snapshot, state, portfolio)
        if missing:
            return self._reject(
                STATUS_MISSING_EVIDENCE,
                "Validation evidence is incomplete: " + ", ".join(missing),
                warnings=tuple(f"missing:{name}" for name in missing),
                model_id=model_id,
            )

        prompt = self._build_prompt(proposal, snapshot, state, portfolio)

        try:
            response = self._infer(model, model_id, prompt)
        except FutureTimeout:
            logger.warning("GGUFValidator: inference timed out for model %s", model_id)
            return self._reject(
                STATUS_TIMEOUT,
                "Validation inference timed out",
                warning="validation_timeout",
                model_id=model_id,
            )
        except Exception as exc:
            logger.error("GGUFValidator: inference error: %s", exc)
            return self._reject(
                STATUS_INFERENCE_ERROR,
                "Validation inference failed",
                warnings=("validation_inference_error", type(exc).__name__),
                model_id=model_id,
            )

        return self._interpret(response, model_id)

    def propose(
        self,
        *,
        symbol: str,
        timeframe: str,
        snapshot: MarketSnapshot | None,
        state: MarketState | None,
        portfolio: PortfolioState | None,
        candidates: tuple[TradeProposal, ...] | list[TradeProposal] = (),
        source_decision_id: str = "",
    ) -> Any:
        """Produce a reasoning proposal from evidence through inference.

        R16 Phase B moved the model from *validating* a proposal Lean already
        made to *producing* the reasoning proposal itself. The generator lives
        in :mod:`app.trading.gguf_proposal`; this method is the pipeline-facing
        entry point so the reasoning stage has a single owner.
        """
        from .gguf_proposal import get_proposal_generator

        return get_proposal_generator().generate(
            symbol=symbol,
            timeframe=timeframe,
            snapshot=snapshot,
            state=state,
            portfolio=portfolio,
            candidates=candidates,
            source_decision_id=source_decision_id,
        )

    def get_history(self, limit: int = 50) -> list[GGUFValidation]:
        with self._lock:
            return self._validation_history[-limit:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "validation_count": len(self._validation_history),
                "model_available": self._model_manager is not None,
                "fail_closed": True,
                "min_approval_confidence": _MIN_APPROVAL_CONFIDENCE,
            }

    # ── validation internals ──────────────────────────────────────────────────

    def _infer(self, model: Any, model_id: str, prompt: str) -> Any:
        """Call the model with a bounded timeout.

        The worker thread is abandoned (not joined) on timeout so a hung
        inference cannot block the trading pipeline; the validator has already
        produced its rejection.
        """
        timeout = _inference_timeout()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-validate")
        try:
            future = executor.submit(
                model.chat,
                model_id=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=256,
            )
            try:
                return future.result(timeout=timeout)
            except FutureTimeout:
                future.cancel()
                raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _interpret(self, response: Any, model_id: str) -> GGUFValidation:
        """Strictly interpret a model response. Anything unexpected rejects."""
        raw = getattr(response, "text", None)
        if not isinstance(raw, str):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Model response did not contain text content",
                warning="response_content_not_text",
                model_id=model_id,
            )

        text = raw.strip()
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("GGUFValidator: parse error: %s", exc)
            return self._reject(
                STATUS_PARSE_ERROR,
                "Validation response could not be parsed as JSON",
                warnings=("validation_parse_error", type(exc).__name__),
                model_id=model_id,
            )

        if not isinstance(parsed, dict):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response was not a JSON object",
                warning="response_not_object",
                model_id=model_id,
            )

        approve = parsed.get("approve")
        if not isinstance(approve, bool):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response omitted a boolean 'approve' field",
                warning="approve_not_boolean",
                model_id=model_id,
            )

        confidence = parsed.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0.0 <= float(confidence) <= 1.0
        ):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response contained an invalid 'confidence' value",
                warning="confidence_invalid",
                model_id=model_id,
            )

        risk_level = parsed.get("risk_level")
        if not isinstance(risk_level, str) or risk_level.strip().lower() not in _ALLOWED_RISK_LEVELS:
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response contained an unrecognised 'risk_level'",
                warning="risk_level_unrecognised",
                model_id=model_id,
            )
        risk_level = risk_level.strip().lower()

        reason = parsed.get("reason", "")
        if not isinstance(reason, str):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response contained a non-string 'reason'",
                warning="reason_not_string",
                model_id=model_id,
            )

        warnings_raw = parsed.get("warnings", [])
        if isinstance(warnings_raw, (str, bytes)) or not isinstance(warnings_raw, Iterable):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response contained a non-list 'warnings' field",
                warning="warnings_not_list",
                model_id=model_id,
            )
        warnings = tuple(str(w) for w in warnings_raw)
        if any(not isinstance(w, str) for w in warnings_raw):
            return self._reject(
                STATUS_INVALID_RESPONSE,
                "Validation response contained non-string warnings",
                warning="warnings_not_strings",
                model_id=model_id,
            )

        confidence_value = float(confidence)
        evidence = ("market_snapshot", "market_state", "portfolio_state", "trade_proposal")

        if not approve:
            result = GGUFValidation(
                approved=False,
                confidence=confidence_value,
                risk_level=risk_level,
                warnings=warnings,
                reason=reason or "Model rejected the proposal",
                status=STATUS_MODEL_REJECTED,
                model_id=model_id,
                evidence=evidence,
            )
            self._store(result)
            return result

        if confidence_value < _MIN_APPROVAL_CONFIDENCE:
            result = GGUFValidation(
                approved=False,
                confidence=confidence_value,
                risk_level=risk_level,
                warnings=warnings + ("approval_confidence_below_threshold",),
                reason=(
                    f"Model approval confidence {confidence_value:.2f} is below the "
                    f"required {_MIN_APPROVAL_CONFIDENCE:.2f}"
                ),
                status=STATUS_CONFIDENCE_TOO_LOW,
                model_id=model_id,
                evidence=evidence,
            )
            self._store(result)
            return result

        if risk_level == "critical":
            result = GGUFValidation(
                approved=False,
                confidence=confidence_value,
                risk_level=risk_level,
                warnings=warnings + ("critical_risk_level",),
                reason=reason or "Model classified the proposal risk as critical",
                status=STATUS_CRITICAL_RISK,
                model_id=model_id,
                evidence=evidence,
            )
            self._store(result)
            return result

        # Approval is derived from the verdict this gate reached, never a
        # constant: every earlier branch has already returned a rejection, so
        # this is the only positive outcome and it is still expressed as
        # "status is approved" rather than "approved = True".
        verdict = STATUS_APPROVED
        result = GGUFValidation(
            approved=verdict == STATUS_APPROVED,
            confidence=confidence_value,
            risk_level=risk_level,
            warnings=warnings,
            reason=reason,
            status=verdict,
            model_id=model_id,
            evidence=evidence,
        )
        self._store(result)
        return result

    @staticmethod
    def _missing_evidence(
        proposal: TradeProposal,
        snapshot: MarketSnapshot | None,
        state: MarketState | None,
        portfolio: PortfolioState | None,
    ) -> list[str]:
        """Return the names of evidence required for a verdict that is absent.

        The validator will not fabricate zeroed market or portfolio inputs.
        """
        missing: list[str] = []

        if proposal is None:
            return ["trade_proposal"]
        if not isinstance(proposal.symbol, str) or not proposal.symbol.strip():
            missing.append("trade_proposal.symbol")
        if proposal.side not in _ALLOWED_SIDES:
            missing.append("trade_proposal.side")
        for field_name in ("entry_price", "stop_loss", "take_profit"):
            value = getattr(proposal, field_name, None)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                missing.append(f"trade_proposal.{field_name}")
        if (
            isinstance(proposal.entry_price, (int, float))
            and isinstance(proposal.stop_loss, (int, float))
            and float(proposal.entry_price) == float(proposal.stop_loss)
        ):
            missing.append("trade_proposal.stop_distance")

        if snapshot is None:
            missing.append("market_snapshot")
        else:
            if not snapshot.candles:
                missing.append("market_snapshot.candles")
            price = snapshot.latest_price
            if (
                price is None
                or isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(float(price))
                or float(price) <= 0
            ):
                missing.append("market_snapshot.latest_price")

        if state is None:
            missing.append("market_state")
        elif not isinstance(state.symbol, str) or not state.symbol.strip():
            missing.append("market_state.symbol")

        if portfolio is None:
            missing.append("portfolio_state")
        elif (
            not isinstance(portfolio.total_equity, (int, float))
            or not math.isfinite(float(portfolio.total_equity))
            or float(portfolio.total_equity) <= 0
        ):
            missing.append("portfolio_state.total_equity")

        return missing

    def _reject(
        self,
        status: str,
        reason: str,
        warnings: tuple[str, ...] = (),
        warning: str | None = None,
        model_id: str = "",
    ) -> GGUFValidation:
        """Build, record and return an explicit rejection."""
        items = tuple(warnings)
        if warning:
            items = items + (warning,)
        result = GGUFValidation(
            approved=False,
            confidence=0.0,
            risk_level="critical",
            warnings=items,
            reason=reason,
            status=status,
            model_id=model_id,
        )
        self._store(result)
        return result

    def _build_prompt(
        self,
        proposal: TradeProposal,
        snapshot: MarketSnapshot | None,
        state: MarketState | None,
        portfolio: PortfolioState | None,
    ) -> str:
        """Build a structured prompt for the GGUF model.

        Only called after evidence completeness has been verified.
        """
        assert snapshot is not None
        assert state is not None
        assert portfolio is not None
        return _VALIDATION_PROMPT_TEMPLATE.format(
            symbol=proposal.symbol,
            timeframe=snapshot.timeframe or "unknown",
            price=snapshot.latest_price,
            atr=snapshot.atr,
            spread=snapshot.bid_ask_spread,
            volume=snapshot.latest_volume,
            regime=state.regime,
            trend=state.trend,
            momentum=state.momentum,
            volatility=state.volatility,
            market_confidence=state.confidence,
            side=proposal.side,
            entry=proposal.entry_price,
            stop=proposal.stop_loss,
            target=proposal.take_profit,
            risk_reward=proposal.expected_risk_reward,
            proposal_confidence=proposal.confidence,
            equity=portfolio.total_equity,
            open_positions=portfolio.open_positions,
            exposure=portfolio.current_exposure,
            daily_pnl=portfolio.daily_pnl,
        )

    def _store(self, result: GGUFValidation) -> None:
        with self._lock:
            self._validation_history.append(result)
            if len(self._validation_history) > self._max_history:
                self._validation_history = self._validation_history[-self._max_history:]


# ── Singleton ────────────────────────────────────────────────────────────────

_validator: GGUFValidator | None = None
_validator_lock = threading.Lock()


def get_gguf_validator() -> GGUFValidator:
    global _validator
    with _validator_lock:
        if _validator is None:
            _validator = GGUFValidator()
    return _validator
