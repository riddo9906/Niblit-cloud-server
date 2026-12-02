"""Governed, evidence-first trading pipeline.

This module is deliberately additive: it does not replace the existing Core
authority, demo verification, PreTradeRiskEngine, OperatorControl, or
FreqtradeAdapter. It provides a separately testable evidence/risk/audit
contract. The only built-in executor is paper/dry-run; no live broker adapter
is implemented here.

Callers must supply a JournalStore rooted in an explicitly selected writable
directory (on Riyaad's workstation, D:/NiblitAIOS/tmp is the approved scratch
root). Audit-chain verification is fail-closed before every pipeline run.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from app.persistence.journal_store import JournalError, JournalStore

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
}
TIMEFRAME_ORDER = ("1m", "5m", "15m", "1h", "4h")
DEFAULT_MAX_AGE_SECONDS: dict[str, float] = {
    "1m": 90.0,
    "5m": 360.0,
    "15m": 960.0,
    "1h": 3660.0,
    "4h": 14460.0,
}
SIGNAL_ALGORITHM_VERSION = "niblit.closed-ohlcv-signal/1"
SIGNAL_WEIGHTS = {"1m": 0.10, "5m": 0.15, "15m": 0.20, "1h": 0.25, "4h": 0.30}
SIGNAL_NEUTRAL_THRESHOLD = 0.0001


class EvidenceRejected(ValueError):
    """Closed-candle or source evidence failed validation."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def canonical_symbol(value: str) -> str:
    """Canonicalise common FX/crypto separators to one uppercase symbol token."""
    if not isinstance(value, str) or not value.strip():
        raise EvidenceRejected("symbol_missing")
    raw = value.strip().upper()
    if any(separator in raw for separator in ("/", "_", "-")):
        parts = [part for part in re.split(r"[/_-]+", raw) if part]
        if len(parts) != 2:
            raise EvidenceRejected("symbol_format_invalid", raw)
        raw = "".join(parts)
    if not re.fullmatch(r"[A-Z0-9]{3,24}", raw):
        raise EvidenceRejected("symbol_format_invalid", raw)
    return raw


@dataclass(frozen=True)
class Candle:
    """One exchange OHLCV candle; timestamps are Unix seconds, not milliseconds."""

    symbol: str
    timeframe: str
    opened_at: float
    closed_at: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": canonical_symbol(self.symbol),
            "timeframe": self.timeframe,
            "opened_at": float(self.opened_at),
            "closed_at": float(self.closed_at),
            "open": float(self.open),
            "high": float(self.high),
            "low": float(self.low),
            "close": float(self.close),
            "volume": float(self.volume),
            "is_closed": self.is_closed,
        }


@dataclass(frozen=True)
class DeterministicSignal:
    signal_id: str
    symbol: str
    direction: str
    score: float
    reference_price: float
    features: Mapping[str, float]
    dataset_digest: str
    feature_digest: str
    algorithm_version: str
    observed_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "symbol": self.symbol,
            "direction": self.direction,
            "score": self.score,
            "reference_price": self.reference_price,
            "features": dict(self.features),
            "dataset_digest": self.dataset_digest,
            "feature_digest": self.feature_digest,
            "algorithm_version": self.algorithm_version,
            "observed_at": self.observed_at,
        }


class EvidenceSignalStage:
    """Validates the five required closed timeframes and emits deterministic evidence."""

    def evaluate(
        self,
        candles: Sequence[Candle],
        *,
        now: float,
        max_age_seconds: float | Mapping[str, float] = DEFAULT_MAX_AGE_SECONDS,
    ) -> DeterministicSignal:
        if not _finite(now):
            raise EvidenceRejected("clock_invalid")
        if not isinstance(candles, Sequence) or not candles:
            raise EvidenceRejected("candles_missing")

        if isinstance(max_age_seconds, Mapping):
            ages = dict(max_age_seconds)
        elif _finite(max_age_seconds) and float(max_age_seconds) > 0:
            ages = {timeframe: float(max_age_seconds) for timeframe in TIMEFRAME_ORDER}
        else:
            raise EvidenceRejected("max_age_seconds_invalid")

        by_timeframe: dict[str, Candle] = {}
        canonical: str | None = None
        for candle in candles:
            if not isinstance(candle, Candle):
                raise EvidenceRejected("candle_type_invalid")
            if candle.timeframe not in TIMEFRAME_SECONDS:
                raise EvidenceRejected("timeframe_unsupported", str(candle.timeframe))
            if candle.timeframe in by_timeframe:
                raise EvidenceRejected("timeframe_duplicate", candle.timeframe)
            symbol = canonical_symbol(candle.symbol)
            if canonical is None:
                canonical = symbol
            elif symbol != canonical:
                raise EvidenceRejected("symbol_mismatch", f"{canonical}!={symbol}")
            if candle.is_closed is not True:
                raise EvidenceRejected("candle_not_closed", candle.timeframe)
            numeric = (
                candle.opened_at, candle.closed_at, candle.open, candle.high,
                candle.low, candle.close, candle.volume,
            )
            if not all(_finite(value) for value in numeric):
                raise EvidenceRejected("candle_non_finite", candle.timeframe)
            if candle.open <= 0 or candle.high <= 0 or candle.low <= 0 or candle.close <= 0:
                raise EvidenceRejected("candle_price_invalid", candle.timeframe)
            if candle.volume < 0 or candle.high < max(candle.open, candle.close) or candle.low > min(candle.open, candle.close):
                raise EvidenceRejected("candle_ohlcv_inconsistent", candle.timeframe)
            if candle.high < candle.low or candle.opened_at >= candle.closed_at:
                raise EvidenceRejected("candle_time_or_range_invalid", candle.timeframe)
            duration = candle.closed_at - candle.opened_at
            if abs(duration - TIMEFRAME_SECONDS[candle.timeframe]) > 2.0:
                raise EvidenceRejected("candle_duration_mismatch", candle.timeframe)
            age_limit = ages.get(candle.timeframe)
            if not _finite(age_limit) or float(age_limit) <= 0:
                raise EvidenceRejected("max_age_seconds_invalid", candle.timeframe)
            age = float(now) - float(candle.closed_at)
            if age < 0:
                raise EvidenceRejected("candle_close_in_future", candle.timeframe)
            if age > float(age_limit):
                raise EvidenceRejected(
                    "candle_stale",
                    f"{candle.timeframe}:age={age:.3f}s:max={float(age_limit):.3f}s",
                )
            by_timeframe[candle.timeframe] = candle

        missing = [frame for frame in TIMEFRAME_ORDER if frame not in by_timeframe]
        if missing:
            raise EvidenceRejected("timeframes_missing", ",".join(missing))

        ordered = [by_timeframe[frame] for frame in TIMEFRAME_ORDER]
        assert canonical is not None
        features = {
            frame: (by_timeframe[frame].close / by_timeframe[frame].open) - 1.0
            for frame in TIMEFRAME_ORDER
        }
        score = sum(SIGNAL_WEIGHTS[frame] * features[frame] for frame in TIMEFRAME_ORDER)
        direction = (
            "long" if score > SIGNAL_NEUTRAL_THRESHOLD
            else "short" if score < -SIGNAL_NEUTRAL_THRESHOLD
            else "neutral"
        )
        dataset_payload = [candle.to_dict() for candle in ordered]
        dataset_digest = _sha256(dataset_payload)
        feature_digest = _sha256({
            "algorithm_version": SIGNAL_ALGORITHM_VERSION,
            "weights": SIGNAL_WEIGHTS,
            "features": features,
            "score": score,
            "direction": direction,
        })
        signal_id = _sha256({
            "symbol": canonical,
            "dataset_digest": dataset_digest,
            "feature_digest": feature_digest,
        })[:32]
        return DeterministicSignal(
            signal_id=signal_id,
            symbol=canonical,
            direction=direction,
            score=score,
            reference_price=by_timeframe["1m"].close,
            features=features,
            dataset_digest=dataset_digest,
            feature_digest=feature_digest,
            algorithm_version=SIGNAL_ALGORITHM_VERSION,
            observed_at=float(now),
        )


@dataclass(frozen=True)
class RiskPolicy:
    allowed_symbols: tuple[str, ...] = ()
    max_risk_per_trade_fraction: float = 0.005
    max_aggregate_risk_fraction: float = 0.02
    max_daily_loss_fraction: float = 0.02
    max_positions: int = 3
    execution_mode: str = "paper"
    live_armed: bool = False
    live_permitted: bool = False

    def __post_init__(self) -> None:
        if self.execution_mode not in {"paper", "dry_run", "live"}:
            raise ValueError("execution_mode must be paper, dry_run or live")
        for name in (
            "max_risk_per_trade_fraction",
            "max_aggregate_risk_fraction",
            "max_daily_loss_fraction",
        ):
            value = getattr(self, name)
            if not _finite(value) or not 0 < float(value) <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1]")
        if not isinstance(self.max_positions, int) or isinstance(self.max_positions, bool) or self.max_positions < 1:
            raise ValueError("max_positions must be a positive integer")
        if not isinstance(self.live_armed, bool) or not isinstance(self.live_permitted, bool):
            raise ValueError("live arming and permission flags must be booleans")
        canonical = tuple(sorted({canonical_symbol(symbol) for symbol in self.allowed_symbols}))
        object.__setattr__(self, "allowed_symbols", canonical)


@dataclass(frozen=True)
class RiskSnapshot:
    equity: float
    daily_pnl: float
    open_positions: int
    aggregate_risk_fraction: float


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reasons: tuple[str, ...]
    execution_mode: str
    requested_risk_fraction: float
    aggregate_risk_after: float
    evaluated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reasons": list(self.reasons),
            "execution_mode": self.execution_mode,
            "requested_risk_fraction": self.requested_risk_fraction,
            "aggregate_risk_after": self.aggregate_risk_after,
            "evaluated_at": self.evaluated_at,
        }


class RiskArmingGate:
    """Fail-closed risk and execution-mode gate; no model confidence is trusted."""

    def evaluate(
        self,
        signal: DeterministicSignal,
        snapshot: RiskSnapshot,
        policy: RiskPolicy,
        *,
        requested_risk_fraction: float,
        now: float,
        live_adapter_available: bool = False,
        paper_adapter_available: bool = True,
    ) -> RiskDecision:
        reasons: list[str] = []
        if not policy.allowed_symbols:
            reasons.append("symbol_allowlist_empty")
        elif signal.symbol not in policy.allowed_symbols:
            reasons.append("symbol_not_allowlisted")
        if signal.direction not in {"long", "short"}:
            reasons.append("signal_not_actionable")
        if not _finite(snapshot.equity) or snapshot.equity <= 0:
            reasons.append("equity_invalid")
        if not _finite(snapshot.daily_pnl):
            reasons.append("daily_pnl_invalid")
        if not isinstance(snapshot.open_positions, int) or isinstance(snapshot.open_positions, bool) or snapshot.open_positions < 0:
            reasons.append("open_positions_invalid")
        if not _finite(snapshot.aggregate_risk_fraction) or snapshot.aggregate_risk_fraction < 0:
            reasons.append("aggregate_risk_invalid")
        if not _finite(requested_risk_fraction) or requested_risk_fraction <= 0:
            reasons.append("per_trade_risk_invalid")
        elif requested_risk_fraction > policy.max_risk_per_trade_fraction:
            reasons.append("per_trade_risk_limit_exceeded")
        aggregate_after = (
            float(snapshot.aggregate_risk_fraction) + float(requested_risk_fraction)
            if _finite(snapshot.aggregate_risk_fraction) and _finite(requested_risk_fraction)
            else 0.0
        )
        if aggregate_after > policy.max_aggregate_risk_fraction:
            reasons.append("aggregate_risk_limit_exceeded")
        if isinstance(snapshot.equity, (int, float)) and _finite(snapshot.equity) and snapshot.equity > 0 and _finite(snapshot.daily_pnl):
            if float(snapshot.daily_pnl) <= -(float(snapshot.equity) * policy.max_daily_loss_fraction):
                reasons.append("daily_loss_circuit_breaker")
        if isinstance(snapshot.open_positions, int) and not isinstance(snapshot.open_positions, bool):
            if snapshot.open_positions >= policy.max_positions:
                reasons.append("max_positions_reached")

        if policy.execution_mode == "live":
            if not policy.live_armed or not policy.live_permitted:
                reasons.append("live_not_armed_and_permitted")
            if not live_adapter_available:
                reasons.append("live_executor_unavailable")
        elif not paper_adapter_available or live_adapter_available:
            reasons.append("paper_adapter_required")

        return RiskDecision(
            approved=not reasons,
            reasons=tuple(dict.fromkeys(reasons)),
            execution_mode=policy.execution_mode,
            requested_risk_fraction=float(requested_risk_fraction) if _finite(requested_risk_fraction) else 0.0,
            aggregate_risk_after=aggregate_after,
            evaluated_at=float(now),
        )


@dataclass(frozen=True)
class OrderIntent:
    client_order_id: str
    signal_id: str
    symbol: str
    side: str
    quantity: float
    reference_price: float
    requested_risk_fraction: float
    execution_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_order_id": self.client_order_id,
            "signal_id": self.signal_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "reference_price": self.reference_price,
            "requested_risk_fraction": self.requested_risk_fraction,
            "execution_mode": self.execution_mode,
        }


class BrokerAdapter(Protocol):
    """Execution boundary. Production live adapters must be separately governed."""

    is_live: bool

    def submit(self, intent: OrderIntent) -> Mapping[str, Any]:
        ...


class PaperBrokerAdapter:
    """Deterministic local executor; never connects to a broker or exchange."""

    is_live = False

    def submit(self, intent: OrderIntent) -> Mapping[str, Any]:
        if intent.execution_mode == "dry_run":
            return {
                "status": "dry_run_no_submission",
                "paper": True,
                "order_id": None,
                "fill_price": None,
                "filled_quantity": 0.0,
            }
        if intent.execution_mode != "paper":
            raise ValueError("PaperBrokerAdapter refuses non-paper execution")
        return {
            "status": "paper_filled",
            "paper": True,
            "order_id": "paper-" + intent.client_order_id,
            "fill_price": intent.reference_price,
            "filled_quantity": intent.quantity,
        }


@dataclass(frozen=True)
class ExecutionOutcome:
    status: str
    paper: bool
    adapter: str
    order_id: str | None = None
    fill_price: float | None = None
    filled_quantity: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "paper": self.paper,
            "adapter": self.adapter,
            "order_id": self.order_id,
            "fill_price": self.fill_price,
            "filled_quantity": self.filled_quantity,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PipelineResult:
    signal: DeterministicSignal | None
    risk_decision: RiskDecision | None
    intent: OrderIntent | None
    outcome: ExecutionOutcome


class GovernedTradingPipeline:
    """Evidence -> risk/arming -> paper execution -> hash-chained audit."""

    def __init__(
        self,
        journal: JournalStore,
        *,
        signal_stage: EvidenceSignalStage | None = None,
        risk_gate: RiskArmingGate | None = None,
        broker: BrokerAdapter | None = None,
    ) -> None:
        self.journal = journal
        self.signal_stage = signal_stage or EvidenceSignalStage()
        self.risk_gate = risk_gate or RiskArmingGate()
        self.broker = broker or PaperBrokerAdapter()

    def _audit(self, kind: str, payload: Mapping[str, Any]) -> None:
        before = self.journal.verify()
        if not before.get("valid"):
            raise JournalError("trading_audit_integrity_failure", "; ".join(before.get("problems") or []))
        self.journal.append(kind, dict(payload))
        after = self.journal.verify()
        if not after.get("valid"):
            raise JournalError("trading_audit_integrity_failure", "; ".join(after.get("problems") or []))

    def run(
        self,
        candles: Sequence[Candle],
        snapshot: RiskSnapshot,
        policy: RiskPolicy,
        *,
        quantity: float,
        requested_risk_fraction: float,
        now: float,
        max_age_seconds: float | Mapping[str, float] = DEFAULT_MAX_AGE_SECONDS,
    ) -> PipelineResult:
        try:
            signal = self.signal_stage.evaluate(candles, now=now, max_age_seconds=max_age_seconds)
        except EvidenceRejected as exc:
            outcome = ExecutionOutcome(
                status="evidence_rejected", paper=True, adapter="none", reason=exc.code
            )
            self._audit("trading.evidence_rejected", {
                "reason": exc.code, "detail": exc.detail, "observed_at": float(now)
            })
            self._audit("trading.outcome", outcome.to_dict())
            return PipelineResult(None, None, None, outcome)

        self._audit("trading.signal", signal.to_dict())
        live_adapter = getattr(self.broker, "is_live", False) is True
        paper_adapter = type(self.broker) is PaperBrokerAdapter
        decision = self.risk_gate.evaluate(
            signal,
            snapshot,
            policy,
            requested_risk_fraction=requested_risk_fraction,
            now=now,
            live_adapter_available=live_adapter,
            paper_adapter_available=paper_adapter,
        )
        self._audit("trading.risk_decision", decision.to_dict())
        if not decision.approved:
            outcome = ExecutionOutcome(
                status="risk_rejected", paper=not live_adapter,
                adapter=type(self.broker).__name__, reason=",".join(decision.reasons),
            )
            self._audit("trading.outcome", outcome.to_dict())
            return PipelineResult(signal, decision, None, outcome)

        if not _finite(quantity) or quantity <= 0:
            outcome = ExecutionOutcome(
                status="intent_rejected", paper=not live_adapter,
                adapter=type(self.broker).__name__, reason="quantity_invalid",
            )
            self._audit("trading.outcome", outcome.to_dict())
            return PipelineResult(signal, decision, None, outcome)

        intent_payload = {
            "signal_id": signal.signal_id,
            "symbol": signal.symbol,
            "side": signal.direction,
            "quantity": float(quantity),
            "reference_price": signal.reference_price,
            "requested_risk_fraction": float(requested_risk_fraction),
            "execution_mode": policy.execution_mode,
        }
        client_order_id = _sha256(intent_payload)[:32]
        intent = OrderIntent(
            client_order_id=client_order_id,
            signal_id=signal.signal_id,
            symbol=signal.symbol,
            side=signal.direction,
            quantity=float(quantity),
            reference_price=signal.reference_price,
            requested_risk_fraction=float(requested_risk_fraction),
            execution_mode=policy.execution_mode,
        )
        self._audit("trading.order_intent", intent.to_dict())

        try:
            raw = dict(self.broker.submit(intent))
            outcome = ExecutionOutcome(
                status=str(raw.get("status") or "unknown"),
                paper=bool(raw.get("paper", not live_adapter)),
                adapter=type(self.broker).__name__,
                order_id=str(raw["order_id"]) if raw.get("order_id") else None,
                fill_price=float(raw["fill_price"]) if _finite(raw.get("fill_price")) else None,
                filled_quantity=float(raw.get("filled_quantity") or 0.0),
                reason="",
            )
        except Exception as exc:
            # Do not persist arbitrary adapter exception text; it may contain
            # account identifiers or provider response material.
            outcome = ExecutionOutcome(
                status="execution_error",
                paper=not live_adapter,
                adapter=type(self.broker).__name__,
                reason=type(exc).__name__,
            )
        self._audit("trading.outcome", outcome.to_dict())
        return PipelineResult(signal, decision, intent, outcome)


__all__ = [
    "BrokerAdapter",
    "Candle",
    "DEFAULT_MAX_AGE_SECONDS",
    "DeterministicSignal",
    "EvidenceRejected",
    "EvidenceSignalStage",
    "ExecutionOutcome",
    "GovernedTradingPipeline",
    "OrderIntent",
    "PaperBrokerAdapter",
    "PipelineResult",
    "RiskArmingGate",
    "RiskDecision",
    "RiskPolicy",
    "RiskSnapshot",
    "SIGNAL_ALGORITHM_VERSION",
    "TIMEFRAME_ORDER",
    "TIMEFRAME_SECONDS",
    "canonical_symbol",
]
