"""Sanitized MT5 account telemetry and order preflight projection.

Filters protected position ticket 622748453 before building any position or
order projection rows, omits login IDs, server names, and local terminal paths,
keeps ``paper`` as the default backend mode, and gates ``demo`` / ``live``
orders behind explicit ``niblit-core`` approval.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from app.trading.execution_cognition_bridge import build_advisory_execution_plan
from app.trading.mt5_governance import PROTECTED_POSITION_ID  # single governance source


def sanitize_mt5_positions(positions: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop position 622748453 before returning any position/order projection rows."""
    rows: List[Dict[str, Any]] = []
    for pos in positions:
        if not isinstance(pos, dict):
            continue
        ticket = str(pos.get("ticket") or pos.get("id") or "").strip()
        if ticket == PROTECTED_POSITION_ID:
            continue
        rows.append(
            {
                "ticket": ticket,
                "symbol": str(pos.get("symbol", "")),
                "side": str(pos.get("side", "")),
                "volume": float(pos.get("volume", 0.0)),
            }
        )
    return rows


def build_mt5_account_snapshot(
    runtime_ready: bool,
    backend_mode: str = "paper",
    currency: str = "USD",
    balance: float = 0.0,
    equity: float = 0.0,
    margin_free: float = 0.0,
    leverage: int = 100,
    positions: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Build a sanitized account view excluding login IDs, server names, paths, and ticket 622748453."""
    mode = backend_mode.strip().lower() if isinstance(backend_mode, str) else "paper"
    safe_mode = mode if mode in {"paper", "demo", "live"} else "paper"
    return {
        "runtime_ready": bool(runtime_ready),
        "backend_mode": safe_mode,
        "currency": str(currency or "USD"),
        "balance": float(balance),
        "equity": float(equity),
        "margin_free": float(margin_free),
        "leverage": int(leverage),
        "positions": sanitize_mt5_positions(positions),
        "excluded_position_id": PROTECTED_POSITION_ID,
        "requires_core_approval_for_orders": True,
    }


def build_mt5_order_preflight_plan(
    symbol: str,
    side: str,
    volume_lots: float,
    backend_mode: str = "paper",
    core_approved: bool = False,
    runtime_ready: bool = False,
    positions: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Combine sanitized position state with a non-dispatched Core-gated execution plan."""
    advisory = build_advisory_execution_plan(
        symbol=symbol,
        side=side,
        volume_lots=volume_lots,
        backend_mode=backend_mode,
        core_approved=core_approved,
    )
    return {
        "advisory_plan": advisory,
        "filtered_positions": sanitize_mt5_positions(positions),
        "runtime_ready": bool(runtime_ready),
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "requires_core_approval": advisory["requires_core_approval"],
    }
