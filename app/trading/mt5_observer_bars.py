"""Closed bars from the observer terminal, for the market routes.

The observer terminal is the read-only terminal. This module never touches the
executor identity, never sends an order, and never attaches to the stock
installation path by default: the terminal path comes from
``NIBLIT_OBSERVER_MT5_TERMINAL_PATH``.

Bars are real broker bars (``copy_rates_from_pos``), not synthetic data. The
forming bar is always dropped. If the terminal, the symbol or the timeframe is
unavailable, this module raises with a stable code; it never fills a gap with
made-up candles.

Caching: one entry per ``(symbol, timeframe)`` with a 60 second TTL. A caller
may bypass the TTL with ``refresh=True``. The MetaTrader 5 Python package allows
one client per process, so a single non-blocking read lock guards the terminal:
a second reader never queues and never starts a second client. It gets the
cached bars marked ``stale`` when they exist, or a 503 when they do not.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import os
import threading
import time
from typing import Any

from .market_adapter import get_market_data_adapter
from .models import MarketSnapshot

logger = logging.getLogger(__name__)

OBSERVER_TERMINAL_ENV = "NIBLIT_OBSERVER_MT5_TERMINAL_PATH"
OBSERVER_LOGIN_ENV = "NIBLIT_OBSERVER_MT5_EXPECTED_LOGIN"

#: Cloud timeframe label → MetaTrader 5 timeframe constant name.
MT5_TIMEFRAMES: dict[str, str] = {
    "1m": "TIMEFRAME_M1",
    "5m": "TIMEFRAME_M5",
    "15m": "TIMEFRAME_M15",
    "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1",
    "2h": "TIMEFRAME_H2",
    "4h": "TIMEFRAME_H4",
    "6h": "TIMEFRAME_H6",
    "12h": "TIMEFRAME_H12",
    "1d": "TIMEFRAME_D1",
    "1w": "TIMEFRAME_W1",
}

#: Bar length in seconds, for the closed-bar filter.
TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200,
    "1d": 86400, "1w": 604800,
}

DEFAULT_BAR_COUNT = 200
MAX_BAR_COUNT = 5000
CACHE_TTL_SECONDS = 60.0
NEAR_MATCH_LIMIT = 20

#: Codes that mean "the terminal cannot be read right now", so fresh bars may
#: not arrive. Cached bars are the truthful answer in that case.
BUSY_CODES = frozenset({
    "observer_terminal_attach_failed",
    "observer_terminal_missing",
    "observer_account_unavailable",
    "mt5_python_package_unavailable",
    "bars_unavailable",
})

_cache: dict[tuple[str, str], dict[str, Any]] = {}
_cache_lock = threading.Lock()
_read_lock = threading.Lock()


class ObserverBarsError(RuntimeError):
    """A stable failure code with no invented data."""

    def __init__(
        self, code: str, detail: str = "", near_matches: list[str] | None = None
    ) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.near_matches = list(near_matches or [])


def observer_terminal_path() -> str:
    return (os.getenv(OBSERVER_TERMINAL_ENV) or "").strip()


def _mt5_timeframe(mt5: Any, timeframe: str) -> Any:
    name = MT5_TIMEFRAMES.get(str(timeframe or "").strip().lower())
    if name is None:
        raise ObserverBarsError("timeframe_unsupported", str(timeframe))
    value = getattr(mt5, name, None)
    if value is None:
        raise ObserverBarsError("timeframe_unsupported", str(timeframe))
    return value


def _normalized(name: str) -> str:
    """Comparison key: case-insensitive, trailing ``m`` suffix ignored."""
    base = str(name or "").strip().lower()
    if len(base) > 3 and base.endswith("m"):
        base = base[:-1]
    return base


def near_matches(
    requested: str, available: list[str], limit: int = NEAR_MATCH_LIMIT
) -> list[str]:
    """Names the terminal has that are close to the requested one.

    The comparison is case-insensitive and ignores a trailing ``m`` suffix on
    either side (``EURUSDm`` ↔ ``EURUSD``). Exact-normalized matches come
    first, then prefix matches, then substring matches. The terminal's own
    spelling is returned unchanged.
    """
    wanted = _normalized(requested)
    if not wanted:
        return []
    exact: list[str] = []
    prefix: list[str] = []
    contains: list[str] = []
    similar: list[tuple[float, str]] = []
    seen: set[str] = set()
    for name in available:
        key = _normalized(name)
        if not key or name in seen:
            continue
        if key == wanted:
            exact.append(name)
        elif key.startswith(wanted) or wanted.startswith(key):
            prefix.append(name)
        elif wanted in key:
            contains.append(name)
        else:
            score = difflib.SequenceMatcher(None, wanted, key).ratio()
            if score >= 0.5:
                similar.append((score, name))
            else:
                continue
        seen.add(name)
    similar.sort(key=lambda item: (-item[0], item[1]))
    return (exact + prefix + contains + [name for _, name in similar])[:limit]


def _symbol_names(mt5: Any) -> list[str]:
    try:
        symbols = mt5.symbols_get()
    except Exception:
        return []
    if symbols is None:
        return []
    names: list[str] = []
    for symbol in tuple(symbols):
        name = str(getattr(symbol, "name", "") or "")
        if name:
            names.append(name)
    return names


def _quote_from_symbol_info(info: Any) -> dict[str, Any] | None:
    """Turn MT5 ``symbol_info`` into a price spread, or ``None``.

    MT5 publishes the spread as an integer count of points. One point is the
    symbol's ``point`` size, so the price spread is ``spread * point`` on the
    quote currency. A missing or unusable field gives ``None``; a zero is only
    reported when the terminal itself gives zero points.
    """
    if info is None:
        return None
    try:
        points = int(getattr(info, "spread"))
        point = float(getattr(info, "point"))
        digits = int(getattr(info, "digits"))
    except (AttributeError, TypeError, ValueError):
        return None
    if point <= 0 or digits < 0 or points < 0:
        return None
    return {
        "spread_points": points,
        "point": point,
        "digits": digits,
        "spread_price": float(points) * point,
    }


def _attach(path: str) -> Any:
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError as exc:
        raise ObserverBarsError("mt5_python_package_unavailable") from exc
    if not mt5.initialize(path=path):
        raise ObserverBarsError("observer_terminal_attach_failed", str(mt5.last_error()))
    return mt5


def list_symbols(search: str = "", limit: int = 200) -> dict[str, Any]:
    """List the observer terminal's symbols. Read-only, no orders."""
    path = observer_terminal_path()
    if not path:
        raise ObserverBarsError(
            "observer_terminal_not_configured", f"{OBSERVER_TERMINAL_ENV} is not set"
        )
    if not os.path.isfile(path):
        raise ObserverBarsError("observer_terminal_missing", path)
    if not _read_lock.acquire(blocking=False):
        raise ObserverBarsError("observer_terminal_busy")
    try:
        mt5 = _attach(path)
        try:
            account = mt5.account_info()
            if account is None:
                raise ObserverBarsError("observer_account_unavailable")
            expected_login = (os.getenv(OBSERVER_LOGIN_ENV) or "").strip()
            login = str(getattr(account, "login", "") or "")
            if expected_login and login != expected_login:
                raise ObserverBarsError(
                    "observer_login_mismatch", "the identity is not the observer account"
                )
            symbols = mt5.symbols_get()
            rows: list[dict[str, str]] = []
            needle = str(search or "").strip().lower()
            for symbol in tuple(symbols or ()):
                name = str(getattr(symbol, "name", "") or "")
                if not name:
                    continue
                group = str(getattr(symbol, "path", "") or "")
                if needle and needle not in name.lower() and needle not in group.lower():
                    continue
                rows.append({"symbol": name, "group": group})
            rows.sort(key=lambda row: row["symbol"])
            return {
                "count": len(rows),
                "limit": int(limit),
                "symbols": rows[: max(1, int(limit))],
                "source": "mt5_observer",
            }
        finally:
            mt5.shutdown()
    finally:
        _read_lock.release()


def read_bars(
    symbol: str, timeframe: str, count: int = DEFAULT_BAR_COUNT
) -> list[tuple[float, float, float, float, float, float]]:
    """Return closed OHLCV bars as ``(time, open, high, low, close, volume)``."""
    return read_bars_and_quote(symbol, timeframe, count)[0]


def read_bars_and_quote(
    symbol: str, timeframe: str, count: int = DEFAULT_BAR_COUNT
) -> tuple[
    list[tuple[float, float, float, float, float, float]], dict[str, Any] | None
]:
    """Return ``(closed bars, quote)`` from one terminal attachment.

    The quote carries the symbol's spread in points, its point size and its
    digits, read with ``symbol_info`` in the same attachment as the bars. No
    order book is read and no second client is started.
    """
    symbol = str(symbol or "").strip()
    if not symbol:
        raise ObserverBarsError("symbol_required")
    bars = int(count)
    if bars < 1 or bars > MAX_BAR_COUNT:
        raise ObserverBarsError("bar_count_out_of_range", str(count))
    path = observer_terminal_path()
    if not path:
        raise ObserverBarsError(
            "observer_terminal_not_configured",
            f"{OBSERVER_TERMINAL_ENV} is not set",
        )
    if not os.path.isfile(path):
        raise ObserverBarsError("observer_terminal_missing", path)
    mt5 = _attach(path)
    try:
        account = mt5.account_info()
        if account is None:
            raise ObserverBarsError("observer_account_unavailable")
        expected_login = (os.getenv(OBSERVER_LOGIN_ENV) or "").strip()
        login = str(getattr(account, "login", "") or "")
        if expected_login and login != expected_login:
            raise ObserverBarsError(
                "observer_login_mismatch", "the identity is not the observer account"
            )
        if not mt5.symbol_select(symbol, True):
            raise ObserverBarsError(
                "symbol_unavailable", symbol, near_matches(symbol, _symbol_names(mt5))
            )
        symbol_info = getattr(mt5, "symbol_info", None)
        quote = _quote_from_symbol_info(
            symbol_info(symbol) if callable(symbol_info) else None
        )
        # Ask for one extra bar: position 0 is still forming and is dropped.
        rates = mt5.copy_rates_from_pos(
            symbol, _mt5_timeframe(mt5, timeframe), 0, bars + 1
        )
        if rates is None or len(rates) == 0:
            raise ObserverBarsError("bars_unavailable", f"{symbol}/{timeframe}")
        period = TIMEFRAME_SECONDS[str(timeframe).strip().lower()]
        now = time.time()
        rows = [
            (
                float(row["time"]),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["tick_volume"]),
            )
            for row in rates
        ]
        # Position 0 is the bar still forming. MCS consumes closed bars only.
        if rows and rows[-1][0] + period > now:
            rows.pop()
        if not rows:
            raise ObserverBarsError("bars_unavailable", f"{symbol}/{timeframe} no closed bars")
        return rows[-bars:], quote
    finally:
        mt5.shutdown()


def _cached_entry(key: tuple[str, str], count: int) -> dict[str, Any] | None:
    with _cache_lock:
        entry = _cache.get(key)
    if entry is None or entry["count"] < count:
        return None
    return entry


def _cached_answer(
    entry: dict[str, Any], *, stale: bool
) -> tuple[MarketSnapshot, dict[str, Any]]:
    age = round(time.monotonic() - entry["at"], 1)
    return entry["snapshot"], {
        "stale": stale,
        "age_seconds": age,
        "quote": entry.get("quote"),
        "source": "mt5_observer",
    }


def get_snapshot(
    symbol: str, timeframe: str, count: int = DEFAULT_BAR_COUNT, *, refresh: bool = False
) -> tuple[MarketSnapshot, dict[str, Any]]:
    """Return ``(snapshot, meta)`` with the cache, staleness and lock rules."""
    symbol = str(symbol or "").strip()
    timeframe = str(timeframe or "").strip().lower()
    count = int(count)
    key = (symbol.lower(), timeframe)
    entry = _cached_entry(key, count)
    if entry is not None and not refresh:
        if time.monotonic() - entry["at"] < CACHE_TTL_SECONDS:
            return _cached_answer(entry, stale=False)
    if not _read_lock.acquire(blocking=False):
        if entry is not None:
            return _cached_answer(entry, stale=True)
        raise ObserverBarsError("observer_terminal_busy", "another read holds the terminal")
    try:
        ohlcv, quote = read_bars_and_quote(symbol, timeframe, count)
    except ObserverBarsError as exc:
        if exc.code in BUSY_CODES and entry is not None:
            return _cached_answer(entry, stale=True)
        raise
    finally:
        _read_lock.release()
    snapshot = get_market_data_adapter().ingest_candles(symbol, timeframe, ohlcv)
    if quote is not None:
        # The symbol's spread is a price on the quote currency, not a ratio.
        snapshot = dataclasses.replace(snapshot, bid_ask_spread=quote["spread_price"])
    with _cache_lock:
        _cache[key] = {
            "snapshot": snapshot,
            "at": time.monotonic(),
            "count": len(ohlcv),
            "quote": quote,
        }
    return snapshot, {
        "stale": False,
        "age_seconds": 0.0,
        "quote": quote,
        "source": "mt5_observer",
    }


def clear_cache() -> None:
    """Drop cached snapshots (tests, and after a symbol change)."""
    with _cache_lock:
        _cache.clear()


def bars_payload(snapshot: MarketSnapshot) -> list[dict[str, float]]:
    """The bar list in the shape ``MarketSnapshot.candles`` defines."""
    return [
        {
            "timestamp": float(candle.timestamp),
            "open": float(candle.open),
            "high": float(candle.high),
            "low": float(candle.low),
            "close": float(candle.close),
            "volume": float(candle.volume),
        }
        for candle in snapshot.candles
    ]
