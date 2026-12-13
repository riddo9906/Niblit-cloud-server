"""Fresh MCS view as execution evidence for the Cloud demo executor.

The executor does not take the caller's word that a view exists. It reads one
itself from ``POST {MCS_BASE_URL}/mcs/view``, for the order's own symbol and
timeframe, and refuses before any broker call when that view is unavailable,
refused, stale or about a different action.

The view's ``trace_id`` and ``as_of_bar_close`` join the approval digest, so the
approval and the evidence cannot be separated: a view that changes between the
approval and the execution changes the digest and the order is refused.

Only read-only MCS data is used. No order book is read and no second MT5 client
is started.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Mapping

import httpx

logger = logging.getLogger(__name__)

MCS_BASE_URL_ENV = "NIBLIT_MCS_BASE_URL"
MCS_MAX_VIEW_AGE_ENV = "NIBLIT_MCS_MAX_VIEW_AGE_SECONDS"
MCS_SYMBOL_MAP_ENV = "NIBLIT_MCS_SYMBOL_MAP"
DEFAULT_MCS_BASE_URL = "http://127.0.0.1:8798"
DEFAULT_MAX_VIEW_AGE_SECONDS = 300.0
DEFAULT_TIMEFRAME = "1h"
VIEW_PATH = "/mcs/view"
#: The MCS read builds a view from closed bars and can take about 10 seconds
#: when it also writes a summary. A short timeout would report a slow read as
#: an unavailable view, which is not true.
VIEW_TIMEOUT_SECONDS = 25.0

#: Evidence older than an hour is not worth keeping in memory.
EVIDENCE_TTL_SECONDS = 3600.0

_evidence: dict[str, dict[str, Any]] = {}
_evidence_lock = threading.Lock()


class ExecutorViewError(RuntimeError):
    """A stable refusal code, raised before any broker call."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail or code

    @property
    def status_code(self) -> int:
        if self.code == "executor_view_unavailable":
            return 503
        if self.code == "executor_view_evidence_required":
            return 422
        return 409


def mcs_base_url() -> str:
    configured = (os.getenv(MCS_BASE_URL_ENV) or "").strip() or DEFAULT_MCS_BASE_URL
    return configured.rstrip("/")


def max_view_age_seconds() -> float:
    raw = (os.getenv(MCS_MAX_VIEW_AGE_ENV) or "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = DEFAULT_MAX_VIEW_AGE_SECONDS
        if value > 0:
            return value
    return DEFAULT_MAX_VIEW_AGE_SECONDS


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _timeframe_key(value: str) -> str:
    """``H1`` and ``1h`` name the same timeframe."""
    text = str(value or "").strip().lower()
    match = re.fullmatch(r"([hwdm])(\d+)", text)
    if match:
        return match.group(2) + match.group(1)
    return text


def _symbol_key(value: str) -> str:
    return str(value or "").strip().upper()


def symbol_map() -> dict[str, str]:
    """The explicit order-symbol to analysis-symbol map, from config.

    Format: ``ORDER:ANALYSIS,ORDER2:ANALYSIS2``. It is empty by default. The
    lookup is exact: no suffix rule, no case folding, no guessing.
    """
    raw = (os.getenv(MCS_SYMBOL_MAP_ENV) or "").strip()
    mapping: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            logger.warning("Ignoring malformed %s entry: %r", MCS_SYMBOL_MAP_ENV, entry)
            continue
        mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def resolve_analysis_symbol(order_symbol: str) -> str:
    """The analysis name for an order symbol, or a refusal when unmapped."""
    key = str(order_symbol or "")
    mapped = symbol_map().get(key)
    if mapped is None:
        raise ExecutorViewError(
            "executor_view_symbol_unmapped",
            f"no {MCS_SYMBOL_MAP_ENV} entry for order symbol {key!r}",
        )
    return mapped


def action_digest(
    *,
    binding_digest: str,
    ticket: Mapping[str, Any],
    trace_id: str,
    as_of_bar_close: float,
    invalidation_price: float | None,
    confidence_band: str | None,
) -> str:
    """The approval digest with the view's decision fields bound into it.

    The MCS trace id is not an input. MCS mints a fresh ``mcs-…`` id for each
    read when the caller sends none, so a trace in the digest could never
    match on the second read. The bar close is the stable part of the view:
    a changed bar close still changes the digest and is refused.
    """
    raw = _canonical(
        {
            "binding_digest": str(binding_digest),
            "ticket": dict(ticket),
            "trace_id": str(trace_id),
            "as_of_bar_close": float(as_of_bar_close),
            # A missing value is bound as null, which is stable across reads.
            "invalidation_price": invalidation_price,
            "confidence_band": confidence_band,
        }
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _post_view(body: Mapping[str, Any],
               timeout: float | None = None) -> tuple[int, Any]:
    """One read-only call to the MCS view route. Separated so tests can stub it."""
    with httpx.Client(timeout=timeout or VIEW_TIMEOUT_SECONDS, trust_env=False,
                      follow_redirects=False) as client:
        response = client.post(mcs_base_url() + VIEW_PATH, json=dict(body))
    try:
        payload = response.json()
    except ValueError:
        payload = None
    return response.status_code, payload


def _normalise_view(payload: Mapping[str, Any], cloud_trace_id: str) -> dict[str, Any]:
    invalidation = payload.get("invalidation")
    confidence = payload.get("confidence")
    if not isinstance(invalidation, Mapping) or not isinstance(confidence, Mapping):
        raise ExecutorViewError("executor_view_unavailable", "mcs_view_malformed")
    try:
        as_of = float(payload.get("as_of_bar_close"))
    except (TypeError, ValueError) as exc:
        raise ExecutorViewError("executor_view_unavailable", "mcs_view_malformed") from exc
    raw_price = invalidation.get("price")
    try:
        invalidation_price = None if raw_price is None else float(raw_price)
    except (TypeError, ValueError):
        invalidation_price = None
    raw_band = confidence.get("band")
    confidence_band = None if raw_band is None else str(raw_band)
    mcs_trace_id = str(payload.get("trace_id") or "").strip()
    mcs_correlation_id = str(payload.get("correlation_id") or "").strip() or None
    symbol = str(payload.get("symbol") or "").strip()
    timeframe = str(payload.get("timeframe") or "").strip()
    if not mcs_trace_id or not symbol or not timeframe:
        raise ExecutorViewError("executor_view_unavailable", "mcs_view_malformed")
    return {
        "mcs_trace_id": mcs_trace_id,
        "mcs_correlation_id": mcs_correlation_id,
        "cloud_trace_id": str(cloud_trace_id),
        "symbol": symbol,
        "timeframe": timeframe,
        "as_of_bar_close": as_of,
        "invalidation_price": invalidation_price,
        "confidence_band": confidence_band,
        "mcs_base_url": mcs_base_url(),
    }


def fetch_view(symbol: str, timeframe: str, *, trace_id: str,
               correlation_id: str | None = None) -> dict[str, Any]:
    """Read one fresh MCS view for ``symbol``/``timeframe``, or refuse.

    No trace id is sent, so MCS mints its own ``mcs-…`` id and returns it. That
    id is recorded as ``mcs_trace_id``. The caller's trace id is recorded next
    to it as ``cloud_trace_id``.
    """
    symbol = str(symbol or "").strip()
    timeframe = str(timeframe or "").strip() or DEFAULT_TIMEFRAME
    if not symbol:
        raise ExecutorViewError("executor_view_mismatch", "the order has no symbol")
    body: dict[str, Any] = {"symbol": symbol, "timeframe": timeframe}
    if correlation_id:
        body["correlation_id"] = str(correlation_id)
    try:
        status, payload = _post_view(body)
    except httpx.HTTPError as exc:
        raise ExecutorViewError(
            "executor_view_unavailable", f"mcs_unreachable:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ExecutorViewError("executor_view_unavailable", f"mcs_http_{status}")
    if status >= 400:
        # A ``refusal`` is the MCS saying no to this view. Any other error is an
        # MCS failure to answer, which is an unavailable view, not a refusal.
        refusal = str(payload.get("refusal") or "").strip()
        if refusal:
            raise ExecutorViewError("executor_view_refused", refusal)
        detail = str(payload.get("error") or "").strip()
        raise ExecutorViewError(
            "executor_view_unavailable", f"mcs_http_{status}" + (f":{detail}" if detail else "")
        )
    evidence = _normalise_view(payload, trace_id)
    if (_symbol_key(evidence["symbol"]) != _symbol_key(symbol)
            or _timeframe_key(evidence["timeframe"]) != _timeframe_key(timeframe)):
        raise ExecutorViewError(
            "executor_view_mismatch",
            f"view is {evidence['symbol']}/{evidence['timeframe']}, "
            f"order is {symbol}/{timeframe}",
        )
    age = time.time() - evidence["as_of_bar_close"]
    if age > max_view_age_seconds():
        raise ExecutorViewError(
            "executor_view_stale",
            f"as_of_bar_close is {age:.0f}s old; maximum is {max_view_age_seconds():.0f}s",
        )
    return evidence


def _prune_locked(now: float) -> None:
    for approval_id in list(_evidence):
        if now - _evidence[approval_id]["stored_at"] > EVIDENCE_TTL_SECONDS:
            _evidence.pop(approval_id, None)


def record_approval_evidence(
    *,
    approval_id: str,
    binding_digest: str,
    trace_id: str,
    symbol: str,
    timeframe: str,
    ticket: Mapping[str, Any],
) -> dict[str, Any]:
    """Fetch a view for an approval and bind it into the approval digest."""
    approval_id = str(approval_id or "").strip()
    if not approval_id:
        raise ExecutorViewError("executor_view_evidence_required", "approval_id is required")
    analysis_symbol = resolve_analysis_symbol(symbol)
    # One id per approval, sent with both reads: the bind and the dispatch
    # check. MCS echoes it, so a value read from another approval is visible.
    correlation_id = "mcs-corr-" + uuid.uuid4().hex[:16]
    view = fetch_view(analysis_symbol, timeframe, trace_id=trace_id,
                      correlation_id=correlation_id)
    digest = action_digest(
        binding_digest=binding_digest,
        ticket=ticket,
        trace_id=trace_id,
        as_of_bar_close=view["as_of_bar_close"],
        invalidation_price=view["invalidation_price"],
        confidence_band=view["confidence_band"],
    )
    now = time.time()
    with _evidence_lock:
        _prune_locked(now)
        _evidence[approval_id] = {
            "action_digest": digest,
            "binding_digest": str(binding_digest),
            "ticket": dict(ticket),
            "cloud_trace_id": str(trace_id),
            "correlation_id": correlation_id,
            "symbol": str(symbol),
            "analysis_symbol": analysis_symbol,
            "timeframe": str(timeframe),
            "evidence": view,
            "stored_at": now,
        }
    return {
        "approval_id": approval_id,
        "action_digest": digest,
        "binding_digest": str(binding_digest),
        "analysis_symbol": analysis_symbol,
        "evidence": view,
    }


def require_matching_evidence(
    *,
    approval_id: str,
    action_digest_value: str,
    trace_id: str,
    symbol: str,
    timeframe: str,
) -> dict[str, Any]:
    """Refuse unless a fresh view still matches the approval-bound evidence."""
    approval_id = str(approval_id or "").strip()
    # An unmapped order symbol is refused here, before any stored evidence or
    # terminal state is consulted.
    analysis_symbol = resolve_analysis_symbol(symbol)
    with _evidence_lock:
        stored = _evidence.get(approval_id)
    if stored is None:
        raise ExecutorViewError(
            "executor_view_evidence_required",
            "no MCS evidence is bound to this approval",
        )
    if stored["symbol"] != str(symbol):
        raise ExecutorViewError(
            "executor_view_mismatch",
            f"evidence is for {stored['symbol']}, order is for {symbol}",
        )
    if stored["analysis_symbol"] != analysis_symbol:
        raise ExecutorViewError(
            "executor_view_mismatch",
            f"evidence read {stored['analysis_symbol']}, the map now says {analysis_symbol}",
        )
    if _timeframe_key(stored["timeframe"]) != _timeframe_key(timeframe):
        raise ExecutorViewError(
            "executor_view_mismatch",
            f"evidence is for {stored['timeframe']}, order is for {timeframe}",
        )
    correlation_id = str(stored["correlation_id"])
    view = fetch_view(analysis_symbol, timeframe,
                      trace_id=str(stored["cloud_trace_id"]),
                      correlation_id=correlation_id)
    if view.get("mcs_correlation_id") != correlation_id:
        raise ExecutorViewError(
            "approval_digest_mismatch",
            "the view did not echo the correlation id sent for this approval",
        )
    if (stored["evidence"]["invalidation_price"] != view["invalidation_price"]
            or stored["evidence"]["confidence_band"] != view["confidence_band"]):
        raise ExecutorViewError(
            "approval_digest_mismatch",
            "the view's invalidation price or confidence band changed "
            "after the approval was bound",
        )
    fresh_digest = action_digest(
        binding_digest=stored["binding_digest"],
        ticket=stored["ticket"],
        trace_id=str(stored["cloud_trace_id"]),
        as_of_bar_close=view["as_of_bar_close"],
        invalidation_price=view["invalidation_price"],
        confidence_band=view["confidence_band"],
    )
    provided = str(action_digest_value or "").strip()
    if provided != stored["action_digest"] or fresh_digest != stored["action_digest"]:
        raise ExecutorViewError(
            "approval_digest_mismatch",
            "the MCS view changed after the approval was bound",
        )
    # The entry stays until its TTL: Core alone enforces single use, so a
    # replay reaches Core and gets its own refusal code.
    return view


def read_view_best_effort(
    symbol: str, timeframe: str, *, timeout: float = 5.0,
) -> dict[str, Any]:
    """One MCS read for the close, with no refusal path at all.

    A close reduces risk, so a missing, stale or unmapped view must never block
    it. Every failure comes back as ``available: False`` with a reason, and the
    caller records it on the flatten row.
    """
    try:
        analysis_symbol = resolve_analysis_symbol(symbol)
    except ExecutorViewError as exc:
        return {"available": False, "reason": exc.code, "detail": exc.detail}
    body = {"symbol": analysis_symbol,
            "timeframe": str(timeframe or "").strip() or DEFAULT_TIMEFRAME}
    try:
        status, payload = _post_view(body, timeout=timeout)
    except httpx.HTTPError as exc:
        return {"available": False,
                "reason": f"mcs_unreachable:{type(exc).__name__}"}
    if not isinstance(payload, Mapping):
        return {"available": False, "reason": f"mcs_http_{status}"}
    if status >= 400:
        detail = str(payload.get("refusal") or payload.get("error") or "").strip()
        return {"available": False, "reason": f"mcs_http_{status}",
                "detail": detail or None}
    try:
        evidence = _normalise_view(payload, "")
    except ExecutorViewError as exc:
        return {"available": False, "reason": exc.code, "detail": exc.detail}
    age = time.time() - evidence["as_of_bar_close"]
    return {
        "available": True,
        "mcs_trace_id": evidence["mcs_trace_id"],
        "mcs_correlation_id": evidence["mcs_correlation_id"],
        "analysis_symbol": analysis_symbol,
        "timeframe": evidence["timeframe"],
        "as_of_bar_close": evidence["as_of_bar_close"],
        "fresh": age <= max_view_age_seconds(),
    }


def clear_evidence() -> None:
    """Drop stored evidence (tests, and after an operator reset)."""
    with _evidence_lock:
        _evidence.clear()
