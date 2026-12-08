"""Persisted governed trading mode.

The mode is execution *authority state*, not a UI preference, so it survives a
Cloud restart and is written atomically. ``paper`` is the only default and a
missing, unreadable or malformed file always resolves to ``paper``. Nothing
here can dispatch: approval and dispatch remain separate, single-use gates.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from app.trading.mt5_governance import DEFAULT_TRADING_BACKEND  # single governance source

ALLOWED_MODES = (DEFAULT_TRADING_BACKEND, "demo", "live")
MODE_STATE_ENV = "NIBLIT_TRADING_MODE_STATE"
FALLBACK_PATH = Path(r"D:\NiblitAIOS\runtime-state\trading-mode.json")

_lock = threading.RLock()


def state_path() -> Path:
    raw = (os.getenv(MODE_STATE_ENV) or "").strip()
    return Path(raw) if raw else FALLBACK_PATH


def _sanitize(value: Any, limit: int = 80) -> str:
    text = "".join(ch for ch in str(value or "") if ch.isprintable())
    return text[:limit]


def read_state() -> dict[str, Any]:
    path = state_path()
    try:
        raw = path.read_bytes()
    except OSError:
        return {"mode": DEFAULT_TRADING_BACKEND, "persisted": False, "reason": "state_not_written"}
    if len(raw) > 8192:
        return {"mode": DEFAULT_TRADING_BACKEND, "persisted": False, "reason": "state_too_large"}
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"mode": DEFAULT_TRADING_BACKEND, "persisted": False, "reason": "state_not_json"}
    if not isinstance(payload, dict):
        return {"mode": DEFAULT_TRADING_BACKEND, "persisted": False, "reason": "state_not_object"}
    mode = str(payload.get("mode") or "").strip().lower()
    if mode not in ALLOWED_MODES:
        return {"mode": DEFAULT_TRADING_BACKEND, "persisted": False, "reason": "state_mode_invalid"}
    return {
        "mode": mode,
        "persisted": True,
        "updated_at": payload.get("updated_at"),
        "actor": _sanitize(payload.get("actor")),
        "schema": payload.get("schema"),
    }


def read_mode() -> str:
    return str(read_state()["mode"])


def write_mode(mode: str, *, actor: str = "operator") -> dict[str, Any]:
    normalized = str(mode or "").strip().lower()
    if normalized not in ALLOWED_MODES:
        raise ValueError("mode_not_allowed")
    record = {
        "schema": "niblit.trading-mode/1",
        "mode": normalized,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "updated_at": time.time(),
        "actor": _sanitize(actor),
    }
    path = state_path()
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".trading-mode-",
            suffix=".tmp",
            delete=False,
        )
        try:
            json.dump(record, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, path)
        except Exception:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
            raise
    return record
