"""R16 Phase C — operator execution controls.

Execution is **disabled by default** and stays disabled until an operator
enables it against a *verified* demo account. The controls are authoritative on
the server: the UI may render a toggle, but the toggle only ever sends an intent
to enable. Nothing is "on" because a browser said so.

What this gate enforces, in order:

1. the control state was enabled in this process (a restart disables it again);
2. no immediate stop is in force;
3. the account verification backing the enable is still fresh and still demo;
4. the symbol is on the operator's instrument allowlist;
5. the order volume is positive and within the permitted volume;
6. the resulting open-position count is within the maximum;
7. the resulting aggregate exposure is within the maximum;
8. the current time is inside the configured trading session (UTC);
9. the intent's execution authorisation still *derives* to true from its own
   stage record — the operator gate re-derives it rather than trusting a
   boolean it was handed.

A denial is recorded with a stable reason code so the UI can explain exactly
which control refused the order. Enabling is refused for anything that is not a
currently verified demo account, so a live account cannot be enabled here even
if every other control is satisfied.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from .authority import (
    derive_execution_authorized,
    STATUS_APPROVED,
    STATUS_NOT_EVALUATED,
)
from .demo_verification import AccountVerification, MAX_VERIFICATION_AGE_SECONDS
from .mt5_governance import (  # single governance source
    DEFAULT_MAX_VOLUME,
    HARD_MAX_POSITIONS,
    HARD_MAX_VOLUME,
)

# Ceilings the operator may tighten but never exceed.
HARD_MAX_EXPOSURE = 1.0

REASON_ALLOWED = "operator_controls_satisfied"
REASON_DISABLED = "execution_disabled_by_default"
REASON_HALTED = "operator_stop_in_force"
REASON_NOT_VERIFIED = "demo_account_not_verified"
REASON_VERIFICATION_STALE = "demo_verification_stale"
REASON_SYMBOL_NOT_ALLOWED = "instrument_not_allowlisted"
REASON_VOLUME_INVALID = "order_volume_invalid"
REASON_VOLUME_EXCEEDED = "order_volume_exceeds_permitted"
REASON_POSITION_LIMIT = "max_concurrent_positions_reached"
REASON_EXPOSURE_LIMIT = "aggregate_exposure_exceeded"
REASON_OUTSIDE_SESSION = "outside_trading_session"
REASON_AUTHORITY_NOT_DERIVED = "execution_authority_not_derived"


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class OperatorLimits:
    allowlist: tuple[str, ...] = ()
    max_volume: float = DEFAULT_MAX_VOLUME
    max_positions: int = 1
    max_exposure: float = 0.25
    session_start_utc: float = 0.0
    session_end_utc: float = 24.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowlist": list(self.allowlist),
            "max_volume": self.max_volume,
            "max_positions": self.max_positions,
            "max_exposure": self.max_exposure,
            "session_start_utc": self.session_start_utc,
            "session_end_utc": self.session_end_utc,
        }


@dataclass(frozen=True)
class OperatorDecision:
    allowed: bool
    reason: str
    detail: tuple[str, ...] = ()
    exposure_after: float = 0.0
    evaluated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "detail": list(self.detail),
            "exposure_after": round(self.exposure_after, 6),
            "evaluated_at": self.evaluated_at,
        }


@dataclass(frozen=True)
class OperatorState:
    enabled: bool
    halted: bool
    verification: AccountVerification | None
    limits: OperatorLimits
    revision: int
    actor: str
    updated_at: float
    change_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "halted": self.halted,
            "live_trading": False,
            "limits": self.limits.to_dict(),
            "revision": self.revision,
            "actor": self.actor,
            "updated_at": self.updated_at,
            "change_reason": self.change_reason,
            "verification": self.verification.to_dict() if self.verification else None,
        }


class OperatorControl:
    """Authoritative, in-process execution control state.

    State is deliberately not persisted: every process start begins disabled,
    so a restart can never resume a forgotten enablement.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = False
        self._halted = False
        self._verification: AccountVerification | None = None
        self._limits = OperatorLimits()
        self._revision = 0
        self._actor = ""
        self._updated_at = 0.0
        self._change_reason = "initial_state"
        self._denials: list[dict[str, Any]] = []
        self._max_denials = 200

    # ── state ───────────────────────────────────────────────────────────────

    def state(self) -> OperatorState:
        with self._lock:
            return OperatorState(
                enabled=self._enabled,
                halted=self._halted,
                verification=self._verification,
                limits=self._limits,
                revision=self._revision,
                actor=self._actor,
                updated_at=self._updated_at,
                change_reason=self._change_reason,
            )

    def status(self) -> dict[str, Any]:
        payload = self.state().to_dict()
        with self._lock:
            payload["recent_denials"] = list(self._denials[-20:])
        return payload

    def denials(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._denials[-limit:])

    # ── operator actions ────────────────────────────────────────────────────

    def enable(
        self,
        *,
        verification: AccountVerification | None,
        allowlist: Sequence[str],
        max_volume: float,
        max_positions: int,
        max_exposure: float,
        session_start_utc: float,
        session_end_utc: float,
        actor: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Enable demo execution, or refuse with the reason it was refused."""
        clock = time.time() if now is None else float(now)

        if verification is None or not verification.verified:
            return self._refuse_enable(
                REASON_NOT_VERIFIED,
                verification.reason if verification else "verification_absent",
            )
        if verification.environment != "demo":
            return self._refuse_enable("environment_not_demo", verification.environment)
        if verification.funded_execution_enabled is not False:
            return self._refuse_enable("funded_execution_not_disabled", "")
        if not verification.is_fresh() or clock - verification.verified_at > MAX_VERIFICATION_AGE_SECONDS:
            return self._refuse_enable(REASON_VERIFICATION_STALE, "verification_older_than_limit")
        if not isinstance(actor, str) or len(actor.strip()) < 2:
            return self._refuse_enable("operator_actor_required", "")

        symbols = tuple(
            sorted({str(item).strip().upper() for item in allowlist if str(item).strip()})
        )
        if not symbols:
            return self._refuse_enable("instrument_allowlist_empty", "")

        if not _finite(max_volume) or float(max_volume) <= 0 or float(max_volume) > HARD_MAX_VOLUME:
            return self._refuse_enable(REASON_VOLUME_INVALID, f"hard_cap:{HARD_MAX_VOLUME}")
        if (
            isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or not 1 <= max_positions <= HARD_MAX_POSITIONS
        ):
            return self._refuse_enable(REASON_POSITION_LIMIT, f"hard_cap:{HARD_MAX_POSITIONS}")
        if not _finite(max_exposure) or not 0 < float(max_exposure) <= HARD_MAX_EXPOSURE:
            return self._refuse_enable(REASON_EXPOSURE_LIMIT, f"hard_cap:{HARD_MAX_EXPOSURE}")
        if not (_finite(session_start_utc) and _finite(session_end_utc)):
            return self._refuse_enable(REASON_OUTSIDE_SESSION, "session_bounds_invalid")
        if not (0.0 <= float(session_start_utc) < float(session_end_utc) <= 24.0):
            return self._refuse_enable(REASON_OUTSIDE_SESSION, "session_window_invalid")

        limits = OperatorLimits(
            allowlist=symbols,
            max_volume=float(max_volume),
            max_positions=int(max_positions),
            max_exposure=float(max_exposure),
            session_start_utc=float(session_start_utc),
            session_end_utc=float(session_end_utc),
        )
        with self._lock:
            self._enabled = True
            self._halted = False
            self._verification = verification
            self._limits = limits
            self._revision += 1
            self._actor = actor.strip()
            self._updated_at = clock
            self._change_reason = "operator_enabled_demo_execution"
            return {
                "enabled": True,
                "reason": "demo_execution_enabled",
                "revision": self._revision,
                "limits": limits.to_dict(),
                "account": verification.to_dict(),
            }

    def disable(self, *, actor: str, now: float | None = None) -> dict[str, Any]:
        clock = time.time() if now is None else float(now)
        with self._lock:
            self._enabled = False
            self._revision += 1
            self._actor = actor
            self._updated_at = clock
            self._change_reason = "operator_disabled"
            return {"enabled": False, "reason": "demo_execution_disabled", "revision": self._revision}

    def stop(self, *, actor: str, now: float | None = None) -> dict[str, Any]:
        """Immediate stop for new submissions. Survives until explicitly enabled."""
        clock = time.time() if now is None else float(now)
        with self._lock:
            self._halted = True
            self._enabled = False
            self._revision += 1
            self._actor = actor
            self._updated_at = clock
            self._change_reason = "operator_stop"
            return {
                "enabled": False,
                "halted": True,
                "reason": "operator_stop_in_force",
                "revision": self._revision,
            }

    # ── submission gate ─────────────────────────────────────────────────────

    def authorize_submission(
        self,
        *,
        intent: Any,
        portfolio: Any,
        now: float | None = None,
    ) -> OperatorDecision:
        """Decide whether this intent may be submitted. Default deny."""
        clock = time.time() if now is None else float(now)
        state = self.state()

        if not state.enabled:
            return self._deny(
                REASON_HALTED if state.halted else REASON_DISABLED, clock, ()
            )
        if state.halted:
            return self._deny(REASON_HALTED, clock, ())

        verification = state.verification
        if verification is None or not verification.verified:
            return self._deny(REASON_NOT_VERIFIED, clock, ())
        if not verification.is_fresh() or clock - verification.verified_at > MAX_VERIFICATION_AGE_SECONDS:
            return self._deny(REASON_VERIFICATION_STALE, clock, ())

        limits = state.limits
        symbol = str(getattr(intent, "symbol", "") or "").strip().upper()
        if symbol not in limits.allowlist:
            return self._deny(REASON_SYMBOL_NOT_ALLOWED, clock, (symbol or "unset",))

        quantity = getattr(intent, "quantity", 0.0)
        if not _finite(quantity) or float(quantity) <= 0:
            return self._deny(REASON_VOLUME_INVALID, clock, ())
        if float(quantity) > limits.max_volume:
            return self._deny(
                REASON_VOLUME_EXCEEDED, clock, (f"{float(quantity)}>{limits.max_volume}",)
            )

        open_positions = int(getattr(portfolio, "open_positions", 0) or 0)
        if open_positions + 1 > limits.max_positions:
            return self._deny(REASON_POSITION_LIMIT, clock, (f"open:{open_positions}",))

        equity = float(getattr(portfolio, "total_equity", 0.0) or 0.0)
        entry = float(getattr(intent, "entry_price", 0.0) or 0.0)
        if equity <= 0 or entry <= 0:
            return self._deny(REASON_EXPOSURE_LIMIT, clock, ("portfolio_or_price_unusable",))
        notional_ratio = (float(quantity) * entry) / equity
        current_exposure = float(getattr(portfolio, "current_exposure", 0.0) or 0.0)
        exposure_after = current_exposure + notional_ratio
        if exposure_after > limits.max_exposure:
            return self._deny(
                REASON_EXPOSURE_LIMIT,
                clock,
                (f"exposure_after:{exposure_after:.4f}", f"limit:{limits.max_exposure}"),
                exposure_after=exposure_after,
            )

        hour = (clock % 86400.0) / 3600.0
        if not limits.session_start_utc <= hour < limits.session_end_utc:
            return self._deny(REASON_OUTSIDE_SESSION, clock, (f"hour_utc:{hour:.2f}",))

        # Independent re-derivation: the operator gate does not trust the
        # ``approved`` boolean it was handed.
        stages = dict(getattr(intent, "authority_stages", ()) or ())
        if not stages:
            return self._deny(REASON_AUTHORITY_NOT_DERIVED, clock, ("authority_stages_missing",))
        derived, derive_reason = derive_execution_authorized(stages)
        if not derived:
            return self._deny(
                REASON_AUTHORITY_NOT_DERIVED, clock, (derive_reason,)
            )
        if getattr(intent, "execution_authorized", False) is not True:
            return self._deny(REASON_AUTHORITY_NOT_DERIVED, clock, ("intent_not_authorized",))

        return OperatorDecision(
            allowed=True,
            reason=REASON_ALLOWED,
            detail=(),
            exposure_after=exposure_after,
            evaluated_at=clock,
        )

    # ── internals ───────────────────────────────────────────────────────────

    def _deny(
        self,
        reason: str,
        clock: float,
        detail: Sequence[str],
        *,
        exposure_after: float = 0.0,
    ) -> OperatorDecision:
        decision = OperatorDecision(
            allowed=False,
            reason=reason,
            detail=tuple(str(item) for item in detail),
            exposure_after=exposure_after,
            evaluated_at=clock,
        )
        with self._lock:
            self._denials.append(
                {
                    "reason": reason,
                    "detail": list(decision.detail),
                    "at": clock,
                }
            )
            if len(self._denials) > self._max_denials:
                self._denials = self._denials[-self._max_denials:]
        return decision

    def _refuse_enable(self, reason: str, detail: str) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": False,
                "reason": reason,
                "detail": detail,
                "revision": self._revision,
                "live_trading": False,
            }


_control: OperatorControl | None = None
_control_lock = threading.Lock()


def get_operator_control() -> OperatorControl:
    global _control
    with _control_lock:
        if _control is None:
            _control = OperatorControl()
    return _control
