"""Advisory execution plan bridge linking Core-to-Cloud inference with MT5 guardrails."""

from __future__ import annotations

from typing import Any, Dict

from app.trading.core_cloud_inference_bridge import build_governed_core_inference_payload
from app.trading.mt5_governance import PROTECTED_POSITION_ID  # single governance source


def build_advisory_execution_plan(
    symbol: str,
    side: str,
    volume_lots: float,
    backend_mode: str = "paper",
    core_approved: bool = False,
) -> Dict[str, Any]:
    """Build a non-dispatched demo/live/paper execution plan requiring niblit-core approval."""
    mode = backend_mode.strip().lower() if isinstance(backend_mode, str) else "paper"
    if mode not in {"paper", "demo", "live"}:
        mode = "paper"
    can_dispatch = mode in {"demo", "live"} and bool(core_approved)
    inference_meta = build_governed_core_inference_payload(
        model_id="Qwen3-8B-Q4_K_M.gguf",
        prompt=f"Evaluate {side} {volume_lots} {symbol} on {mode}",
        derivative_key=f"mt5:{mode}:{symbol}:{side}",
        core_authorized=bool(core_approved),
    )
    return {
        "symbol": symbol,
        "side": side,
        "volume_lots": float(volume_lots),
        "backend_mode": mode,
        "dispatched": False,
        "eligible_for_core_dispatch": can_dispatch,
        "requires_core_approval": mode in {"demo", "live"},
        "excluded_position_id": PROTECTED_POSITION_ID,
        "inference_envelope": inference_meta,
    }
