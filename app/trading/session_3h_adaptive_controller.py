from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)

ALLOWED_SESSION_SYMBOLS = {"ETHUSD", "ETHUSDm", "BTCUSD", "BTCUSDm"}
DEFAULT_SESSION_STATE_PATH = str(
    Path(__file__).resolve().parents[2] / "runtime-state" / "session_state" / "governed_session_state.json"
)


@dataclass
class ThreeHourSessionState:
    duration_minutes: int = 180
    max_total_trades: int = 3
    max_simultaneous_trades: int = 2
    lot_size: float = 0.01
    opened_trades_count: int = 0
    open_positions: List[Dict[str, Any]] = field(default_factory=list)
    realized_pnl_usd: float = 0.0
    backend: str = DEFAULT_TRADING_BACKEND
    session_id: str = field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:12]}")
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_reconciled_at: Optional[str] = None
    reconcile_reason: Optional[str] = None

    def __post_init__(self) -> None:
        self.duration_minutes = max(1, int(self.duration_minutes))

    @classmethod
    def with_duration(
        cls,
        *,
        duration_minutes: Optional[int] = None,
        duration_hours: Optional[float] = None,
        **kwargs: Any,
    ) -> "ThreeHourSessionState":
        if duration_hours is not None:
            mins = max(1, int(round(float(duration_hours) * 60.0)))
        elif duration_minutes is not None:
            mins = max(1, int(duration_minutes))
        else:
            mins = 180
        return cls(duration_minutes=mins, **kwargs)

    def expires_at(self) -> datetime:
        start_dt = datetime.fromisoformat(self.started_at)
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        return start_dt + timedelta(minutes=self.duration_minutes)

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        ts = now or datetime.now(timezone.utc)
        return ts >= self.expires_at()

    def remaining_minutes(self, now: Optional[datetime] = None) -> float:
        ts = now or datetime.now(timezone.utc)
        delta = (self.expires_at() - ts).total_seconds() / 60.0
        return round(max(0.0, delta), 2)


def _filter_protected_positions(positions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        p
        for p in positions
        if str(p.get("ticket") or p.get("id") or "") != PROTECTED_POSITION_ID
    ]


def save_session_state(
    state: ThreeHourSessionState,
    state_path: str = DEFAULT_SESSION_STATE_PATH,
) -> str:
    """Persist sanitized session state (excluding protected position 622748453)."""
    p = Path(state_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(state)
    payload["open_positions"] = _filter_protected_positions(state.open_positions)
    payload["excluded_position_id"] = PROTECTED_POSITION_ID
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(p)


def reconnect_and_reconcile_session(
    *,
    reason: str = "restart",  # "restart" | "boot" | "timeout"
    state_path: str = DEFAULT_SESSION_STATE_PATH,
    live_positions: Optional[List[Dict[str, Any]]] = None,
    mt5_module: Any = None,
    new_duration_minutes: Optional[int] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Reload persisted session state after restart/boot/timeout and reconcile open positions."""
    ts = now or datetime.now(timezone.utc)
    p = Path(state_path)
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        state = ThreeHourSessionState(
            duration_minutes=int(new_duration_minutes or raw.get("duration_minutes", 180)),
            max_total_trades=int(raw.get("max_total_trades", 3)),
            max_simultaneous_trades=int(raw.get("max_simultaneous_trades", 2)),
            lot_size=float(raw.get("lot_size", 0.01)),
            opened_trades_count=int(raw.get("opened_trades_count", 0)),
            open_positions=_filter_protected_positions(list(raw.get("open_positions") or [])),
            realized_pnl_usd=float(raw.get("realized_pnl_usd", 0.0)),
            backend=str(raw.get("backend", DEFAULT_TRADING_BACKEND)),
            session_id=str(raw.get("session_id") or f"sess_{uuid.uuid4().hex[:12]}"),
            started_at=str(raw.get("started_at") or ts.isoformat()),
        )
        restored = True
    else:
        state = ThreeHourSessionState(duration_minutes=int(new_duration_minutes or 180))
        restored = False

    reconciled_positions: List[Dict[str, Any]] = []
    if live_positions is not None:
        reconciled_positions = _filter_protected_positions(live_positions)
    elif mt5_module is not None:
        raw_pos = mt5_module.positions_get() or ()
        converted = [
            {
                "ticket": str(getattr(pos, "ticket", "")),
                "symbol": str(getattr(pos, "symbol", "")),
                "volume": float(getattr(pos, "volume", 0.0)),
                "profit": float(getattr(pos, "profit", 0.0)),
            }
            for pos in raw_pos
        ]
        reconciled_positions = _filter_protected_positions(converted)
    else:
        reconciled_positions = _filter_protected_positions(state.open_positions)

    state.open_positions = reconciled_positions
    state.opened_trades_count = max(state.opened_trades_count, len(reconciled_positions))
    state.last_reconciled_at = ts.isoformat()
    state.reconcile_reason = reason if reason in {"restart", "boot", "timeout"} else "restart"
    saved_to = save_session_state(state, state_path=state_path)

    return {
        "reconnected": True,
        "restored_from_disk": restored,
        "reconcile_reason": state.reconcile_reason,
        "session_id": state.session_id,
        "duration_minutes": state.duration_minutes,
        "remaining_minutes": state.remaining_minutes(now=ts),
        "expired": state.is_expired(now=ts),
        "active_open_trades": len(state.open_positions),
        "opened_trades_count": state.opened_trades_count,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "state_path": saved_to,
        "state": asdict(state),
    }


def evaluate_adaptive_loss_cut(
    position: Dict[str, Any],
    current_pnl_usd: float,
    pattern_adverse_shift: bool,
    regime_confidence: float,
    early_cut_threshold_usd: float = -0.35,
    spread_expansion_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Cut losses early instead of waiting for full stop-loss when structure turns adverse."""
    ticket = str(position.get("ticket") or position.get("id") or "")
    if ticket == PROTECTED_POSITION_ID:
        return {"action": "SKIP_PROTECTED", "reason": "protected_position_excluded"}

    adverse_condition = (
        float(current_pnl_usd) <= float(early_cut_threshold_usd)
        and (
            bool(pattern_adverse_shift)
            or float(regime_confidence) < 0.50
            or float(spread_expansion_ratio) >= 1.8
        )
    )
    if adverse_condition:
        return {
            "action": "CLOSE_EARLY_MINIMIZE_LOSS",
            "ticket": ticket,
            "symbol": position.get("symbol", ""),
            "floating_pnl_usd": float(current_pnl_usd),
            "dispatched": False,
            "requires_core_approval": True,
        }
    return {
        "action": "HOLD_OR_TIGHTEN_SL",
        "ticket": ticket,
        "symbol": position.get("symbol", ""),
        "floating_pnl_usd": float(current_pnl_usd),
        "tighten_sl_recommended": float(current_pnl_usd) < 0.0 or float(regime_confidence) < 0.65,
        "dispatched": False,
    }


def can_open_session_trade(
    state: ThreeHourSessionState,
    symbol: str,
    core_approved: bool = False,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Enforce ETHUSD/BTCUSD scope, 0.01 lot, duration window, max 3 total trades, and max 2 open trades."""
    clean_positions = _filter_protected_positions(state.open_positions)
    allowed_symbol = symbol in ALLOWED_SESSION_SYMBOLS
    under_total_cap = state.opened_trades_count < state.max_total_trades
    under_concurrent_cap = len(clean_positions) < state.max_simultaneous_trades
    not_expired = not state.is_expired(now=now)
    permitted = allowed_symbol and under_total_cap and under_concurrent_cap and not_expired
    return {
        "permitted": permitted,
        "symbol": symbol,
        "volume_lots": float(state.lot_size),
        "backend": state.backend,
        "duration_minutes": int(state.duration_minutes),
        "remaining_minutes": state.remaining_minutes(now=now),
        "expired": not not_expired,
        "opened_trades_count": int(state.opened_trades_count),
        "max_total_trades": int(state.max_total_trades),
        "active_open_trades": len(clean_positions),
        "max_simultaneous_trades": int(state.max_simultaneous_trades),
        "excluded_position_id": PROTECTED_POSITION_ID,
        "dispatched": False,
        "requires_core_approval": True,
        "core_approved": bool(core_approved),
    }


def evaluate_session_cycle(
    state: ThreeHourSessionState,
    candidate_symbol: str,
    market_signals: Dict[str, Any],
    core_approved: bool = False,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate open-position loss-cut actions and new-entry eligibility without dispatching orders."""
    loss_cut_decisions = [
        evaluate_adaptive_loss_cut(
            pos,
            current_pnl_usd=float(pos.get("profit", 0.0)),
            pattern_adverse_shift=bool(market_signals.get("pattern_adverse_shift", False)),
            regime_confidence=float(market_signals.get("regime_confidence", 0.75)),
            spread_expansion_ratio=float(market_signals.get("spread_expansion_ratio", 1.0)),
        )
        for pos in state.open_positions
    ]
    entry_gate = can_open_session_trade(state, candidate_symbol, core_approved=core_approved, now=now)
    return {
        "session_id": state.session_id,
        "backend": state.backend,
        "duration_minutes": state.duration_minutes,
        "remaining_minutes": state.remaining_minutes(now=now),
        "entry_gate": entry_gate,
        "loss_cut_decisions": loss_cut_decisions,
        "dispatched": False,
    }


def auto_reconcile_on_boot_if_present(
    state_path: str = DEFAULT_SESSION_STATE_PATH,
    mt5_module: Any = None,
) -> Optional[Dict[str, Any]]:
    """Automatically reconcile persisted trading session state on Cloud boot/startup if present."""
    if not Path(state_path).is_file():
        return None
    return reconnect_and_reconcile_session(
        reason="boot",
        state_path=state_path,
        mt5_module=mt5_module,
    )
