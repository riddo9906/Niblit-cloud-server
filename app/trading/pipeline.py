"""R16 — Trading Pipeline Orchestrator.

Coordinates the governed cognition pipeline:

    Evidence -> Market intelligence -> Lean advisory geometry
        -> GGUF reasoning proposal (inference) -> Proposal contract validation
        -> Core constitutional governance -> Independent risk evaluation
        -> Derived execution authorization -> Operator controls
        -> Core human ticket / demo adapter -> Reconciliation

Ownership note
--------------
The model *decides* whether the evidence supports an entry; Lean supplies
analytical candidates that the model reasons about, and the geometry that is
used once the model supports an entry. Lean is evidence, not an authority.
Cloud has no constitutional governance authority: the governance stage is
recorded as ``not_applicable`` here because the authoritative governance gate is
Core's human ticket, which the execution adapter requires. Execution
authorisation is never asserted by a stage; it is derived in
:mod:`app.trading.authority` and re-derived by the operator gate.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any

from .authority import STATUS_NOT_APPLICABLE
from .models import (
    MarketSnapshot,
    MarketState,
    PortfolioState,
    RiskAssessment,
    TradeIntent,
    TradeProposal,
)

logger = logging.getLogger(__name__)


class TradingPipeline:
    """Orchestrates the governed trading cognition pipeline.

    Each stage is delegated to its dedicated module. This class only chains
    them together and manages the flow.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipeline_id = uuid.uuid4().hex[:8]
        self._paused = False
        self._cycle_count = 0
        self._last_cycle_ts: float = 0.0
        logger.info("TradingPipeline initialized (id=%s)", self._pipeline_id)

    def run_cycle(
        self,
        symbol: str,
        timeframe: str = "1h",
    ) -> dict[str, Any]:
        """Execute one complete governed pipeline cycle for a symbol."""
        if self._paused:
            return {"status": "paused", "cycle": self._cycle_count}

        cycle_id = f"cycle-{self._cycle_count}-{uuid.uuid4().hex[:8]}"
        start_ts = time.time()
        logger.info("[%s] Pipeline cycle start: %s/%s", cycle_id, symbol, timeframe)

        result: dict[str, Any] = {
            "cycle_id": cycle_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "stages": {},
            "duration_ms": 0.0,
        }

        # Stage 1: Market Data
        snapshot: MarketSnapshot | None = None
        try:
            from .market_adapter import get_market_data_adapter
            adapter = get_market_data_adapter()
            snapshot = adapter.get_snapshot(symbol, timeframe)
            if snapshot is None:
                result["stages"]["market_data"] = {
                    "status": "skipped",
                    "reason": "no_data_available",
                }
                result["status"] = "insufficient_data"
                result["duration_ms"] = (time.time() - start_ts) * 1000
                self._record_cycle(result)
                return result
            result["stages"]["market_data"] = {"status": "ok", "candles": len(snapshot.candles)}
        except Exception as exc:
            result["stages"]["market_data"] = {"status": "error", "error": str(exc)}

        # Stage 2: Market Intelligence
        state: MarketState | None = None
        if snapshot is not None:
            try:
                from .market_intelligence import get_market_intelligence
                engine = get_market_intelligence()
                state = engine.analyze(snapshot)
                result["stages"]["market_intelligence"] = {
                    "status": "ok",
                    "regime": state.regime,
                    "trend": state.trend,
                    "confidence": state.confidence,
                }
            except Exception as exc:
                result["stages"]["market_intelligence"] = {"status": "error", "error": str(exc)}

        # Stage 3: Lean advisory geometry (evidence, never authority)
        candidates: list[TradeProposal] = []
        try:
            from .lean_bridge import get_lean_bridge
            bridge = get_lean_bridge()
            candidates = bridge.evaluate(snapshot, state)
            result["stages"]["lean_algos"] = {
                "status": "ok",
                "candidates": len(candidates),
                "advisory_only": True,
            }
        except Exception as exc:
            result["stages"]["lean_algos"] = {"status": "error", "error": str(exc)}

        portfolio: PortfolioState | None = None
        try:
            from .risk_engine import get_risk_engine
            portfolio = get_risk_engine().get_portfolio()
        except Exception:
            portfolio = None

        if not candidates:
            result["stages"]["reasoning_proposal"] = {
                "status": "skipped",
                "reason": "no_evidence_geometry",
            }
            result["stages"]["gguf_validation"] = {"status": "skipped", "reason": "no_candidates"}
            result["stages"]["risk_engine"] = {"status": "skipped", "reason": "no_candidates"}
            result["stages"]["trade_intent"] = {"status": "skipped", "reason": "no_candidates"}
            result["status"] = "no_opportunity"
            result["duration_ms"] = (time.time() - start_ts) * 1000
            self._record_cycle(result)
            return result

        geometry = candidates[0]

        # Stage 4: GGUF reasoning — the model decides, from evidence.
        # The versioned proposal is an advisory record; authorisation is derived
        # later and is never carried by the proposal.
        generation = None
        validation = None
        proposal = None
        proposal_status: str | None = None
        try:
            from .gguf_validator import get_gguf_validator
            validator = get_gguf_validator()
            generation = validator.propose(
                symbol=symbol,
                timeframe=timeframe,
                snapshot=snapshot,
                state=state,
                portfolio=portfolio,
                candidates=candidates,
                source_decision_id=cycle_id,
            )
            validation = generation.validation
            proposal_status = generation.proposal_status
            result["stages"]["gguf_validation"] = {
                "status": "ok",
                "approved": validation.approved,
                "reasoning_status": generation.status,
                "confidence": validation.confidence,
                "model_id": generation.model_id,
                "model_version": generation.model_version,
                "transport": generation.transport,
                "latency_ms": round(generation.latency_ms, 2),
                "advisory_only": True,
            }
            proposal = generation.proposal.proposal if generation.proposal else None
            result["stages"]["reasoning_proposal"] = {
                "status": generation.proposal_status,
                "accepted": generation.accepted,
                "advisory_only": True,
                "abstained": generation.abstained,
                "issues": list(generation.issues),
                "proposal_id": proposal.proposal_id if proposal else "",
                "schema_version": proposal.schema_version if proposal else "",
                "model": proposal.model.to_dict() if proposal else None,
                "evidence_refs": list(proposal.evidence_refs) if proposal else [],
                "recommendations": (
                    [item.to_dict() for item in proposal.recommendations] if proposal else []
                ),
                "confidence": proposal.confidence if proposal else None,
                "reasoning_summary": proposal.reasoning_summary if proposal else "",
            }
        except Exception as exc:
            result["stages"]["gguf_validation"] = {"status": "error", "error": str(exc)}
            result["stages"]["reasoning_proposal"] = {
                "status": "error",
                "accepted": False,
                "advisory_only": True,
                "error": str(exc),
            }

        # Stage 5: Governance. Cloud owns no constitutional authority; the
        # authoritative gate is Core's ticket at the execution boundary.
        result["stages"]["governance"] = {
            "status": STATUS_NOT_APPLICABLE,
            "owner": "niblit_core.constitutional_layer",
            "reason": "cloud_has_no_governance_authority",
            "authoritative_gate": "core_human_ticket",
        }

        # Stage 6: Risk — deterministic, independent of the model.
        risk: RiskAssessment | None = None
        try:
            from .risk_engine import get_risk_engine
            risk_engine = get_risk_engine()
            if portfolio is None:
                portfolio = risk_engine.get_portfolio()
            risk = risk_engine.assess(geometry, portfolio)
            result["stages"]["risk_engine"] = {
                "status": "ok",
                "allowed": risk.allowed,
                "violations": len(risk.violations),
                "violation_codes": list(risk.violations),
                "recommended_stake": risk.recommended_stake,
            }
        except Exception as exc:
            result["stages"]["risk_engine"] = {"status": "error", "error": str(exc)}

        # Stage 6b: Deterministic position sizing.
        # Volume follows from the loss at the stop under the *broker's* contract
        # specification and the account's own currency. A cash stake divided by
        # an entry price is not a lot size (see app/trading/fx_sizing.py).
        sizing = None
        sizing_engine = None
        if snapshot is None:
            result["stages"]["sizing"] = {"status": "skipped", "reason": "no_market_snapshot"}
        else:
            try:
                from .broker_evidence import fetch_market_evidence
                from .fx_sizing import (
                    SizingLimits,
                    SizingPortfolio,
                    SizingRequest,
                    get_sizing_engine,
                )

                evidence = fetch_market_evidence(symbol)
                if not evidence.verified or evidence.spec is None or evidence.account is None:
                    result["stages"]["sizing"] = {
                        "status": "unavailable",
                        "reason": evidence.reason,
                        "broker_evidence": evidence.to_dict(),
                    }
                else:
                    entry = evidence.entry_for(geometry.side)
                    limits = SizingLimits(
                        max_volume=min(0.10, evidence.volume_ceiling or 0.10)
                    )
                    conversions = _conversions_for(evidence, entry)
                    sizing_engine = get_sizing_engine()
                    sizing = sizing_engine.size(
                        SizingRequest(
                            source_proposal_id=(
                                proposal.proposal_id if proposal is not None else cycle_id
                            ),
                            symbol=symbol,
                            side=geometry.side,
                            entry_price=entry,
                            stop_loss=geometry.stop_loss,
                            take_profit=geometry.take_profit,
                            instrument=evidence.spec,
                            account=evidence.account,
                            conversions=conversions,
                            risk_percent=min(limits.max_risk_percent, 0.005),
                            price_observed_at=evidence.observed_at,
                            price_source=f"demo_gateway_quote_{'ask' if evidence.entry_for(geometry.side) == evidence.ask else 'bid'}",
                            portfolio=SizingPortfolio(
                                open_positions=int(getattr(portfolio, "open_positions", 0) or 0),
                                open_risk_amount=float(
                                    getattr(portfolio, "open_risk_amount", 0.0) or 0.0
                                ),
                                exposure_notional_account=float(
                                    getattr(portfolio, "current_exposure", 0.0) or 0.0
                                )
                                * float(getattr(portfolio, "total_equity", 0.0) or 0.0),
                            ),
                            limits=limits,
                            correlation_group=evidence.spec.base_currency,
                        ),
                        book_risk=True,
                    )
                    result["stages"]["sizing"] = {
                        "status": (
                            "ok" if sizing.within_budget else "rejected"
                        ),
                        "risk_verdict": sizing.risk_verdict,
                        "reason": sizing.rejection_reason,
                        "permitted_volume": sizing.permitted_volume,
                        "calculated_volume": sizing.calculated_volume,
                        "expected_loss_at_stop": sizing.expected_loss_at_stop,
                        "estimated_margin": sizing.estimated_margin,
                        "sizing_decision_id": sizing.sizing_decision_id,
                        "instrument_spec_id": sizing.instrument_spec_id,
                        "account_evidence_id": sizing.account_evidence_id,
                        "account_currency": sizing.account_currency,
                        "entry_price": sizing.entry_price,
                        "stop_loss": sizing.stop_loss,
                        "detail": list(sizing.detail),
                        "decision": sizing.to_dict(),
                    }
            except Exception as exc:
                result["stages"]["sizing"] = {"status": "error", "error": str(exc)}

        # Stage 7: Trade intent — authorization is derived, never overridden.
        intent: TradeIntent | None = None
        verdict_status = getattr(validation, "status", "") if validation is not None else ""
        if verdict_status:
            # Publish the model gate's verdict under a stage key that names it,
            # so a refusal says which gate failed instead of "blocked".
            result["stages"][f"model_validation_{verdict_status}"] = {
                "status": verdict_status,
                "approved": bool(getattr(validation, "approved", False)),
                "reason": getattr(validation, "reason", ""),
                "model_id": getattr(validation, "model_id", ""),
            }
        if (
            validation is None
            or risk is None
            # Fail closed on anything that is not a positive verdict. The legacy
            # "ok" spelling is honoured so a replayed validation record gates
            # identically to one produced in this cycle.
            or (validation.status != "ok" and validation.status != "approved")
        ):
            result["stages"]["trade_intent"] = {
                "status": "blocked",
                "approved": False,
                "execution_authorized": False,
                "reason": (
                    "validation_or_risk_unavailable"
                    if validation is None or risk is None
                    else f"model_validation_{verdict_status}"
                ),
            }
        else:
            try:
                from .trade_intent import get_trade_intent_factory
                factory = get_trade_intent_factory()
                intent = factory.create(
                    proposal=geometry,
                    validation=validation,
                    risk=risk,
                    sizing=sizing,
                    proposal_status=proposal_status,
                )
                if not intent.approved and sizing_engine is not None and sizing is not None:
                    # A booking exists only while a sized trade could still be
                    # submitted. A blocked intent releases it so the next cycle
                    # is not charged for a trade that will never exist.
                    sizing_engine.release(sizing.sizing_decision_id)
                result["stages"]["trade_intent"] = {
                    "status": "ok",
                    "approved": intent.approved,
                    "execution_authorized": intent.execution_authorized,
                    "authority_reason": intent.authority_reason,
                    "authority": dict(intent.authority_stages),
                    "side": intent.side,
                    "quantity": intent.quantity,
                    "sizing": intent.to_dict()["sizing"],
                }
            except Exception as exc:
                result["stages"]["trade_intent"] = {"status": "error", "error": str(exc)}

        # Stage 8: Operator controls, then execution.
        if intent is not None and intent.approved:
            try:
                from .operator import get_operator_control
                decision = get_operator_control().authorize_submission(
                    intent=intent, portfolio=portfolio
                )
                result["stages"]["operator"] = decision.to_dict()
                operator_allowed = decision.allowed
            except Exception as exc:
                result["stages"]["operator"] = {"status": "error", "error": str(exc)}
                operator_allowed = False

            if not operator_allowed:
                if sizing_engine is not None and sizing is not None:
                    sizing_engine.release(sizing.sizing_decision_id)
                result["stages"]["freqtrade"] = {
                    "status": "skipped",
                    "reason": "operator_denied",
                    "detail": result["stages"]["operator"].get("reason", "operator_error"),
                }
            else:
                try:
                    from .freqtrade_adapter import get_freqtrade_adapter
                    ft = get_freqtrade_adapter()
                    exec_result = ft.execute(intent)
                    result["stages"]["freqtrade"] = {
                        "status": exec_result.get("status", "unknown"),
                        "reason": exec_result.get("reason", ""),
                        "execution_authorized": exec_result.get("execution_authorized", False),
                        "trade_id": exec_result.get("trade_id", ""),
                    }
                except Exception as exc:
                    result["stages"]["freqtrade"] = {"status": "error", "error": str(exc)}
        else:
            result["stages"]["operator"] = {"status": "skipped", "reason": "intent_not_authorized"}
            result["stages"]["freqtrade"] = {"status": "skipped", "reason": "not_approved"}

        result["status"] = "completed"
        result["duration_ms"] = (time.time() - start_ts) * 1000
        self._record_cycle(result)
        return result

    def pause(self) -> None:
        with self._lock:
            self._paused = True
            logger.info("Trading pipeline paused")

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            logger.info("Trading pipeline resumed")

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "pipeline_id": self._pipeline_id,
                "paused": self._paused,
                "cycle_count": self._cycle_count,
                "last_cycle_ts": self._last_cycle_ts,
            }

    def _record_cycle(self, result: dict[str, Any]) -> None:
        with self._lock:
            self._cycle_count += 1
            self._last_cycle_ts = time.time()


def _conversions_for(evidence: Any, entry_price: float) -> Any:
    """Build the conversion evidence sizing needs, from broker facts only.

    FX loss accrues in the quote currency, so the only rate required is
    ``quote -> account currency``:

    * the same currency needs no market rate;
    * when the account currency is the symbol's *base*, the broker's own quote
      is the rate (a USDJPY price of 155.2 JPY per USD means 1 JPY = 1/155.2
      USD), so it is inverted here rather than assumed;
    * anything else needs an explicit observed rate, and its absence is a
      ``missing_conversion_rate`` rejection rather than a guess.
    """
    from .fx_sizing import ConversionRate, Conversions

    spec = evidence.spec
    account = evidence.account
    if spec is None or account is None:
        return Conversions()
    quote = str(spec.quote_currency).upper()
    base = str(spec.base_currency).upper()
    currency = str(account.currency).upper()
    if quote == currency:
        return Conversions()
    if base == currency and isinstance(entry_price, (int, float)) and entry_price > 0:
        return Conversions(
            rates=(
                ConversionRate(
                    base=quote,
                    quote=currency,
                    rate=1.0 / float(entry_price),
                    observed_at=evidence.observed_at,
                    source="derived_from_broker_quote_inverse",
                ),
            )
        )
    return Conversions()


# ── Singleton ────────────────────────────────────────────────────────────────

_pipeline: TradingPipeline | None = None
_pipeline_lock = threading.Lock()


def get_trading_pipeline() -> TradingPipeline:
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = TradingPipeline()
    return _pipeline
