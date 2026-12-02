"""Phase 7 — Trade Intent.

Converts validated trades into immutable TradeIntent objects.
TradeIntent is the ONLY object allowed to reach execution.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from typing import Any

from .authority import (
    STATUS_NOT_APPLICABLE,
    STATUS_NOT_EVALUATED,
    authorization_from_verdicts,
)
from .models import (
    GGUFValidation,
    RiskAssessment,
    TradeIntent,
    TradeProposal,
)

logger = logging.getLogger(__name__)


class TradeIntentFactory:
    """Creates immutable TradeIntent objects from validated pipeline results.

    TradeIntent is the single source of truth for execution.
    No trade reaches Freqtrade without a signed TradeIntent.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._intent_history: list[TradeIntent] = []
        self._max_history = 500
        logger.info("TradeIntentFactory initialized")

    def create(
        self,
        proposal: TradeProposal,
        validation: GGUFValidation,
        risk: RiskAssessment,
        *,
        sizing: Any = None,
        proposal_status: str | None = None,
        governance_status: str = STATUS_NOT_APPLICABLE,
        governance_reason: str = "",
    ) -> TradeIntent:
        """Create a TradeIntent from validated pipeline outputs.

        Args:
            proposal: The original TradeProposal (advisory geometry)
            validation: Advisory GGUF reasoning verdict
            risk: Deterministic risk assessment
            sizing: Deterministic position-sizing decision
                (:class:`app.trading.fx_sizing.SizingDecision`). The order
                volume comes from here and only from here.
            proposal_status: Status of the validated reasoning proposal, when one
                was produced. A non-``valid`` status blocks authorisation.
            governance_status: Deterministic governance state. Cloud owns no
                governance authority, so the default is ``not_applicable``; an
                explicit rejection or unevaluated state blocks.

        Returns:
            An immutable TradeIntent carrying each stage's status separately.

        Note:
            There is deliberately no approval override and no quantity override.
            A caller cannot supply the volume: it is the permitted volume of the
            sizing decision, or zero. Authorisation is derived by
            :mod:`app.trading.authority` from the independent stages, and a
            missing or rejected sizing decision blocks it.
        """
        authorization = authorization_from_verdicts(
            validation=validation,
            risk=risk,
            proposal_status=proposal_status,
            governance_status=governance_status,
            governance_reason=governance_reason,
            sizing=sizing,
            # No sizing decision is not the same as "sizing does not apply": the
            # stage was required and did not happen, so it cannot approve.
            sizing_status=None if sizing is not None else STATUS_NOT_EVALUATED,
        )
        approved = authorization.execution_authorized

        if not approved:
            logger.warning(
                "TradeIntent rejected: approved=%s validation=%s risk=%s",
                approved, validation.approved, risk.allowed,
            )

        # The order volume is the sizing decision's permitted volume. A cash
        # stake divided by an entry price is not a lot size: for EURUSD it
        # produced hundreds of "lots" (see app/trading/fx_sizing.py).
        quantity = (
            float(getattr(sizing, "permitted_volume", 0.0) or 0.0)
            if sizing is not None and bool(getattr(sizing, "within_budget", False))
            else 0.0
        )
        if not math.isfinite(quantity) or quantity < 0:
            quantity = 0.0

        intent = TradeIntent(
            symbol=proposal.symbol,
            side=proposal.side,
            quantity=quantity,
            entry_price=proposal.entry_price,
            stop_loss=proposal.stop_loss,
            take_profit=proposal.take_profit,
            confidence=min(validation.confidence, proposal.confidence),
            approved=approved,
            execution_authorized=approved,
            authority_stages=authorization.as_pairs(),
            authority_reason=authorization.reason,
            proposal_id=uuid.uuid4().hex[:12],
            validation_id=uuid.uuid4().hex[:12],
            risk_id=uuid.uuid4().hex[:12],
            sizing_decision_id=str(getattr(sizing, "sizing_decision_id", "") or ""),
            instrument_spec_id=str(getattr(sizing, "instrument_spec_id", "") or ""),
            account_evidence_id=str(getattr(sizing, "account_evidence_id", "") or ""),
            account_currency=str(getattr(sizing, "account_currency", "") or ""),
            timestamp=time.time(),
        )

        self._store(intent)
        return intent

    def get_history(self, limit: int = 50) -> list[TradeIntent]:
        with self._lock:
            return self._intent_history[-limit:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "intent_count": len(self._intent_history),
                "recent_intents": [
                    {"symbol": i.symbol, "side": i.side, "approved": i.approved}
                    for i in self._intent_history[-10:]
                ],
            }

    def _store(self, intent: TradeIntent) -> None:
        with self._lock:
            self._intent_history.append(intent)
            if len(self._intent_history) > self._max_history:
                self._intent_history = self._intent_history[-self._max_history:]


# ── Singleton ────────────────────────────────────────────────────────────────

_factory: TradeIntentFactory | None = None
_factory_lock = threading.Lock()


def get_trade_intent_factory() -> TradeIntentFactory:
    global _factory
    with _factory_lock:
        if _factory is None:
            _factory = TradeIntentFactory()
    return _factory