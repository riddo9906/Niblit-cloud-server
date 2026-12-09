"""Read-only MT5 snapshot, pre-flight check builder, GGUF header floor helper,
and the single source of governance constants shared across the trading app.
"""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, List, Optional

# --- governance constants ---------------------------------------------------
#
# Everything below is declared once, here. Every execution, readiness and
# payload surface imports it from this module, so two responses can never report
# different governance values. tests/test_governance_constants.py fails if one
# of these literals is written into another module under app/.

DEFAULT_TRADING_BACKEND = "paper"

MAX_STEPS_PER_CALL = 16

GGUF_MAGIC = b"GGUF"

#: The protected broker position ticket. Declared here once; every execution and
#: readiness surface imports it so no payload can report a different governance
#: value. Guarded by tests/test_governance_constants.py.
RESERVED_BROKER_POSITION = 622748453
PROTECTED_POSITION_ID = str(RESERVED_BROKER_POSITION)

#: Operator hard ceilings. The operator may tighten these, never exceed them.
# Sole operator-cap source of truth. The disabled edge task's legacy CLI cap is non-authoritative.
HARD_MAX_VOLUME = 0.10
HARD_MAX_POSITIONS = 1
DEFAULT_MAX_VOLUME = 0.01

#: MT5 SYMBOL_TRADE_MODE_FULL: the only trade mode that permits both directions.
SYMBOL_TRADE_MODE_FULL = 4

#: Direction aliases shared by the sizing and pre-trade engines.
LONG_SIDES = frozenset({"long", "buy"})
SHORT_SIDES = frozenset({"short", "sell"})

#: Demo account evidence contract reported by the broker and Core desk adapters.
CORE_DESK_URL_ENV = "NIBLIT_CORE_DESK_URL"
CORE_DESK_TOKEN_ENV = "NIBLIT_CORE_DESK_TOKEN"
DEMO_SCHEMA_VERSIONS = frozenset({"exness-demo/1", "mt5-demo/1"})

#: The desktop executable is configuration, never a baked-in build directory.
UI_EXE_ENV = "NIBLIT_UI_EXE"

#: Local service ports. Pinned: a listener on a different port is drift.
NIBLIT_CORE_PORT = 8801
NIBLIT_MCP_GATEWAY_PORT = 8794
NIBLIT_BRAIN_PORT = 8795
NIBLIT_CLOUD_PORT = 8791
OLLAMA_PORT = 11435

#: The two operator-approved processes observed on 2026-12-02. Any PID or port
#: drift blocks a restart plan; nothing here can restart a process.
NIBLIT_CORE_PID = 18468
NIBLIT_MCP_GATEWAY_PID = 4404

EXPECTED_RESTART_SERVICES = {
    "niblit-core": {"port": NIBLIT_CORE_PORT, "pid": NIBLIT_CORE_PID},
    "niblit-mcp-gateway": {
        "port": NIBLIT_MCP_GATEWAY_PORT,
        "pid": NIBLIT_MCP_GATEWAY_PID,
    },
}
EXPECTED_RESTART_PLAN = {
    "niblit-core": NIBLIT_CORE_PID,
    "mcp-gateway": NIBLIT_MCP_GATEWAY_PID,
}
RESTART_HEALTH_CHECKS = {
    "niblit-core": f"http://127.0.0.1:{NIBLIT_CORE_PORT}/health",
    "niblit-mcp-gateway": f"http://127.0.0.1:{NIBLIT_MCP_GATEWAY_PORT}/healthz",
}
REQUIRED_LOCAL_HEALTH_PORTS = (
    str(NIBLIT_CORE_PORT),
    str(NIBLIT_MCP_GATEWAY_PORT),
    str(NIBLIT_BRAIN_PORT),
)
DEFAULT_EDGE_PORTS = {
    "niblit_core": NIBLIT_CORE_PORT,
    "mcp_gateway": NIBLIT_MCP_GATEWAY_PORT,
    "gemini_mcp_edge": NIBLIT_BRAIN_PORT,
    "niblit_cloud": NIBLIT_CLOUD_PORT,
    "ollama": OLLAMA_PORT,
}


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
    return (os.environ.get("NIBLIT_TRADING_BACKEND") or DEFAULT_TRADING_BACKEND).strip().lower()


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
