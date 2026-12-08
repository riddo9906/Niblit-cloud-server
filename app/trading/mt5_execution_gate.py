"""Governed execution evaluation gate enforcing paper default and niblit-core approval."""

from __future__ import annotations

from typing import Any, Dict

from app.trading.mt5_governance import (
    MAX_STEPS_PER_CALL,
    RESERVED_BROKER_POSITION,
    build_governed_trade_request,
    trading_backend_mode,
)


def evaluate_order_execution_gate(
    payload: Dict[str, Any],
    backend_mode: str | None = None,
    niblit_core_approved: bool = False,
) -> Dict[str, Any]:
    """Evaluate order payload against paper default, reserved position guard, and Core approval."""
    effective_backend = (backend_mode or trading_backend_mode()).strip().lower()
    if effective_backend not in {"paper", "demo", "live"}:
        effective_backend = "paper"

    position_ref = payload.get("position", payload.get("position_ticket"))
    if position_ref is not None and str(position_ref) == str(RESERVED_BROKER_POSITION):
        return {
            "allowed": False,
            "dispatched": False,
            "backend_mode": effective_backend,
            "reason": f"Reserved broker position {RESERVED_BROKER_POSITION} is protected",
        }

    governed = build_governed_trade_request(
        symbol=str(payload["symbol"]),
        side=str(payload["side"]),
        volume=float(payload["volume"]),
        magic=int(payload.get("magic", 0)),
        deviation=int(payload.get("deviation", 20)),
        sl=float(payload.get("sl", 0.0)),
        tp=float(payload.get("tp", 0.0)),
        comment=str(payload.get("comment", "niblit-governed")),
        position_ticket=int(position_ref) if position_ref is not None else None,
    )
    governed["backend_mode"] = effective_backend
    governed["requires_niblit_core_approval"] = effective_backend in {"demo", "live"}

    if effective_backend == "paper":
        return {
            "allowed": False,
            "dispatched": False,
            "backend_mode": effective_backend,
            "max_steps_per_call": MAX_STEPS_PER_CALL,
            "reason": "Paper mode active; no live or demo broker order dispatched",
            "governed_request": governed,
        }

    if not niblit_core_approved:
        return {
            "allowed": False,
            "dispatched": False,
            "backend_mode": effective_backend,
            "reason": "Explicit niblit-core approval required for demo or live order execution",
        }

    return {
        "allowed": True,
        "dispatched": False,
        "backend_mode": effective_backend,
        "max_steps_per_call": MAX_STEPS_PER_CALL,
        "governed_request": governed,
    }
