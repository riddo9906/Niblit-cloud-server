"""Read-only MT5 snapshot, pre-flight check builder, and GGUF header floor helper."""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, List, Optional

MAX_STEPS_PER_CALL = 16
GGUF_MAGIC = b"GGUF"
RESERVED_BROKER_POSITION = 622748453


def gguf_body_floor_bytes(tensor_count: int, metadata_field_count: int) -> int:
    """Compute metadata-aware GGUF body-floor size: 24 + tensor_count*24 + metadata_field_count*13."""
    return 24 + (int(tensor_count) * 24) + (int(metadata_field_count) * 13)


def inspect_gguf_header(path: str) -> Dict[str, Any]:
    """Read the 24-byte GGUF header (magic, version, tensor_count, metadata_kv_count) and body floor."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:4] != GGUF_MAGIC:
        return {"ok": False, "path": path, "error": "invalid_gguf_magic"}
    version, tensor_count, metadata_kv_count = struct.unpack("<IQQ", header[4:24])
    floor_bytes = gguf_body_floor_bytes(tensor_count, metadata_kv_count)
    return {
        "ok": file_size >= floor_bytes,
        "path": path,
        "version": int(version),
        "tensor_count": int(tensor_count),
        "metadata_kv_count": int(metadata_kv_count),
        "body_floor_bytes": int(floor_bytes),
        "file_size_bytes": int(file_size),
    }


def trading_backend_mode() -> str:
    """Return active trading backend mode, defaulting safely to 'paper'."""
    return (os.environ.get("NIBLIT_TRADING_BACKEND") or "paper").strip().lower()


def build_governed_trade_request(
    symbol: str,
    side: str,
    volume: float,
    magic: int,
    deviation: int = 20,
    sl: float = 0.0,
    tp: float = 0.0,
    comment: str = "niblit-governed",
    position_ticket: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct a trade request payload guarded against reserved position and paper mode."""
    if position_ticket is not None and int(position_ticket) == RESERVED_BROKER_POSITION:
        raise ValueError("Refusing access or mutation on reserved broker position")
    backend = trading_backend_mode()
    side_norm = side.strip().upper()
    if side_norm not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL")
    return {
        "backend_mode": backend,
        "requires_niblit_core_approval": backend in {"demo", "live"},
        "max_steps_per_call": MAX_STEPS_PER_CALL,
        "request": {
            "symbol": symbol,
            "side": side_norm,
            "volume": float(volume),
            "sl": float(sl),
            "tp": float(tp),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": comment,
        },
    }


def read_mt5_account_snapshot(symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Read-only MT5 snapshot; returns structured status when MetaTrader5 or terminal is unavailable."""
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {"ok": False, "error": "MetaTrader5 package not installed in environment"}

    if not mt5.initialize():
        return {"ok": False, "error": mt5.last_error()}

    try:
        acct = mt5.account_info()
        positions = mt5.positions_get() or ()
        orders = mt5.orders_get() or ()
        ticks: Dict[str, Any] = {}
        for sym in symbols or []:
            tick = mt5.symbol_info_tick(sym)
            if tick is not None:
                ticks[sym] = {
                    "bid": float(tick.bid),
                    "ask": float(tick.ask),
                    "last": float(tick.last),
                    "time": int(tick.time),
                }
        return {
            "ok": True,
            "account": acct._asdict() if acct is not None else None,
            "open_positions_count": len(positions),
            "open_positions": [p._asdict() for p in positions],
            "pending_orders_count": len(orders),
            "pending_orders": [o._asdict() for o in orders],
            "ticks": ticks,
        }
    finally:
        mt5.shutdown()
