"""Sanitized MT5 account and connection projection helper excluding position 622748453."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from app.trading.mt5_governance import RESERVED_BROKER_POSITION

PROTECTED_POSITION_ID = str(RESERVED_BROKER_POSITION)


def build_filtered_mt5_account_view(
    connected: bool,
    account_mode: str,
    currency: str,
    balance: float,
    equity: float,
    free_margin: float,
    leverage: int,
    open_positions: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Return a sanitized MT5 account/connection view excluding position 622748453."""
    safe_mode = account_mode.strip().lower() if isinstance(account_mode, str) else "paper"
    if safe_mode not in {"paper", "demo", "live"}:
        safe_mode = "paper"

    filtered_positions: List[Dict[str, Any]] = []
    for pos in open_positions:
        ticket = str(pos.get("ticket", pos.get("position_id", "")))
        if ticket == PROTECTED_POSITION_ID:
            continue
        filtered_positions.append(
            {
                "symbol": str(pos.get("symbol", "")),
                "side": str(pos.get("side", "")),
                "volume": float(pos.get("volume", 0.0)),
            }
        )

    return {
        "connected": bool(connected),
        "backend_mode": safe_mode,
        "currency": str(currency),
        "balance": float(balance),
        "equity": float(equity),
        "free_margin": float(free_margin),
        "leverage": int(leverage),
        "excluded_position_id": PROTECTED_POSITION_ID,
        "filtered_positions_count": len(filtered_positions),
        "filtered_positions": filtered_positions,
    }
