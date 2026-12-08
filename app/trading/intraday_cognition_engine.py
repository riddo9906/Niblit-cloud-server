"""Intraday live trading cognition, GGUF team evaluation, signal generation & governed execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.trading.adaptive_gguf_engine import build_bidirectional_cognition_cycle
from app.trading.execution_cognition_bridge import build_advisory_execution_plan
from app.trading.governed_workflows import get_governed_workflow_engine
from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    validate_symbol_volume_and_margin,
)
from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    MAX_STEPS_PER_CALL,
    NIBLIT_CLOUD_PORT,
    OLLAMA_PORT,
    PROTECTED_POSITION_ID,
)
from app.trading.pattern_cognition import analyze_ohlcv_patterns
from app.trading.session_3h_adaptive_controller import (
    ThreeHourSessionState,
    evaluate_session_cycle,
)
from app.trading.strategy_signal_builder import build_strategy_candidate


@dataclass(frozen=True)
class IntradayTimeframeSpec:
    label: str
    bars_count: int = 64


DEFAULT_INTRADAY_TIMEFRAMES = (
    IntradayTimeframeSpec("M5", 64),
    IntradayTimeframeSpec("M15", 48),
    IntradayTimeframeSpec("H1", 32),
)


def fetch_mt5_intraday_candles(
    mt5_module: Any,
    symbol: str,
    timeframe_label: str = "M15",
    count: int = 64,
) -> List[Dict[str, Any]]:
    """Fetch closed intraday OHLCV bars via official MetaTrader5.copy_rates_from_pos."""
    tf_map = {
        "M1": getattr(mt5_module, "TIMEFRAME_M1", 1),
        "M5": getattr(mt5_module, "TIMEFRAME_M5", 5),
        "M15": getattr(mt5_module, "TIMEFRAME_M15", 15),
        "H1": getattr(mt5_module, "TIMEFRAME_H1", 16385),
    }
    tf_const = tf_map.get(timeframe_label.upper(), getattr(mt5_module, "TIMEFRAME_M15", 15))
    bounded_count = max(2, min(int(count), MAX_STEPS_PER_CALL * 4))
    rates = mt5_module.copy_rates_from_pos(symbol, tf_const, 0, bounded_count)
    if rates is None:
        return []
    candles: List[Dict[str, Any]] = []
    for bar in rates:
        if isinstance(bar, dict):
            candles.append(
                {
                    "time": int(bar.get("time", 0)),
                    "open": float(bar["open"]),
                    "high": float(bar["high"]),
                    "low": float(bar["low"]),
                    "close": float(bar["close"]),
                }
            )
        else:
            candles.append(
                {
                    "time": int(bar["time"]) if "time" in getattr(bar, "dtype", {}).names else 0,
                    "open": float(bar["open"]),
                    "high": float(bar["high"]),
                    "low": float(bar["low"]),
                    "close": float(bar["close"]),
                }
            )
    return candles


def run_gguf_team_cognition(
    *,
    symbol: str,
    timeframe_signals: List[Dict[str, Any]],
    gguf_model: str = "Qwen3-8B-Q4_K_M.gguf",
    tensor_count: int = 399,
    metadata_field_count: int = 28,
    file_size_bytes: int = 5_027_783_488,
    performance_stats: Optional[Dict[str, Any]] = None,
    backend_mode: str = "paper",
    llm_advisor_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run GGUF team market cognition & strategy evaluation (advisory only; never self-authorizes)."""
    stats = dict(performance_stats or {"balance_usd": 10.14, "closed_trades": 0, "win_rate": 0.0})
    avg_conf = (
        sum(float(s.get("confidence", 0.0)) for s in timeframe_signals) / len(timeframe_signals)
        if timeframe_signals
        else 0.0
    )
    stats.setdefault("regime_confidence", round(avg_conf, 4))

    cycle = build_bidirectional_cognition_cycle(
        symbol=symbol,
        patterns_detected=timeframe_signals,
        gguf_model=gguf_model,
        tensor_count=tensor_count,
        metadata_field_count=metadata_field_count,
        file_size_bytes=file_size_bytes,
        performance_stats=stats,
        backend_mode=backend_mode,
    )

    sides = [str(s.get("proposed_side", "HOLD")) for s in timeframe_signals if s.get("actionable")]
    if sides and all(side == sides[0] for side in sides):
        consensus_side = sides[0]
        alignment = "aligned"
    elif sides:
        consensus_side = "HOLD"
        alignment = "conflicting_timeframes"
    else:
        consensus_side = "HOLD"
        alignment = "no_actionable_signal"

    llm_verdict = (
        llm_advisor_fn({"symbol": symbol, "signals": timeframe_signals, "consensus": consensus_side})
        if llm_advisor_fn is not None
        else {"source": "deterministic_gguf_team", "verdict": consensus_side, "advisory_only": True}
    )

    return {
        "symbol": symbol,
        "consensus_side": consensus_side,
        "timeframe_alignment": alignment,
        "avg_confidence": round(avg_conf, 4),
        "bidirectional_cycle": cycle,
        "llm_team_verdict": llm_verdict,
        "advisory_only": True,
        "excluded_position_id": PROTECTED_POSITION_ID,
    }


def run_intraday_cognition_and_execution_cycle(
    *,
    symbol: str,
    candles_by_tf: Dict[str, Sequence[Dict[str, Any]]],
    session_state: ThreeHourSessionState,
    mt5_module: Any = None,
    backend_mode: str = "paper",
    approval_id: Optional[str] = None,
    actor: str = "intraday-cognition-engine",
    llm_advisor_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute full intraday pipeline: pattern cognition -> GGUF team -> 3h risk -> governed dispatch."""
    safe_backend = backend_mode if backend_mode in {"paper", "demo", "live"} else "paper"

    tf_signals: List[Dict[str, Any]] = []
    for tf_label, bars in candles_by_tf.items():
        pat = analyze_ohlcv_patterns(symbol, tf_label, bars, max_steps=MAX_STEPS_PER_CALL)
        cand = build_strategy_candidate(
            symbol=symbol,
            timeframe_label=tf_label,
            candles=bars,
            volume=session_state.lot_size,
            backend_mode=safe_backend,
        )
        cand["close_delta"] = pat.close_delta
        cand["range_span"] = pat.range_span
        tf_signals.append(cand)

    gguf_cognition = run_gguf_team_cognition(
        symbol=symbol,
        timeframe_signals=tf_signals,
        backend_mode=safe_backend,
        llm_advisor_fn=llm_advisor_fn,
    )

    consensus_side = gguf_cognition["consensus_side"]
    adverse_shift = gguf_cognition["timeframe_alignment"] == "conflicting_timeframes"
    session_eval = evaluate_session_cycle(
        state=session_state,
        candidate_symbol=symbol,
        market_signals={
            "pattern_adverse_shift": adverse_shift,
            "regime_confidence": gguf_cognition["avg_confidence"],
        },
        core_approved=bool(approval_id),
    )

    advisory_plan = build_advisory_execution_plan(
        symbol=symbol,
        side=consensus_side,
        volume_lots=session_state.lot_size,
        backend_mode=safe_backend,
        core_approved=bool(approval_id),
    )

    mt5_preflight: Optional[Dict[str, Any]] = None
    dispatch_result: Dict[str, Any] = {
        "dispatched": False,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "reason": "advisory_or_no_actionable_signal",
    }

    if consensus_side in {"BUY", "SELL"} and session_eval["entry_gate"]["permitted"]:
        if mt5_module is not None:
            mt5_preflight = validate_symbol_volume_and_margin(
                mt5_module,
                symbol=symbol,
                side=consensus_side.lower(),
                volume=session_state.lot_size,
            )
            if safe_backend in {"demo", "live"} and approval_id and mt5_preflight.get("ok"):
                # This cognition path is advisory only. Broker submission is
                # deliberately centralized in /trading/governed/dispatch, where
                # Core consumption and the durable Core lease are mandatory.
                dispatch_result = {
                    "dispatched": False,
                    "reason": "core_executor_route_required",
                    "authority": "niblit-core-only",
                }
            elif not mt5_preflight.get("ok"):
                dispatch_result["reason"] = str(mt5_preflight.get("reason", "preflight_failed"))

    return {
        "symbol": symbol,
        "backend_mode": safe_backend,
        "dispatched": bool(dispatch_result.get("dispatched", False)),
        "excluded_position_id": PROTECTED_POSITION_ID,
        "timeframe_signals": tf_signals,
        "gguf_team_cognition": gguf_cognition,
        "session_3h_evaluation": session_eval,
        "advisory_plan": advisory_plan,
        "mt5_preflight": mt5_preflight,
        "dispatch_result": dispatch_result,
    }


def query_local_gguf_team_advisor(
    context: Dict[str, Any],
    endpoint_url: str = f"http://127.0.0.1:{NIBLIT_CLOUD_PORT}/v1/chat/completions",
    model_name: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    fallback_endpoint_url: str = f"http://127.0.0.1:{OLLAMA_PORT}/v1/chat/completions",
    fallback_model_name: str = "qwen3:8b",
    fallback_timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Query local GGUF OpenAI-compatible server for advisory consensus with deterministic fallback.

    Model defaults to ``qwen2.5-coder-3b`` (the model served by 8791).  Timeouts
    are read from ``NIBLIT_INTRADAY_ADVISOR_TIMEOUT_SECONDS`` and
    ``NIBLIT_INTRADAY_ADVISOR_FALLBACK_TIMEOUT_SECONDS`` when not explicitly
    provided, so a slow model cannot hold up trading.
    """
    import os
    import json
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError

    # Resolve timeout overrides from environment when not explicitly provided.
    if timeout_seconds is None:
        try:
            timeout_seconds = float(
                os.environ.get(
                    "NIBLIT_INTRADAY_ADVISOR_TIMEOUT_SECONDS",
                    "10",
                )
            )
        except (TypeError, ValueError):
            timeout_seconds = 10.0
    if fallback_timeout_seconds is None:
        try:
            fallback_timeout_seconds = float(
                os.environ.get(
                    "NIBLIT_INTRADAY_ADVISOR_FALLBACK_TIMEOUT_SECONDS",
                    "20",
                )
            )
        except (TypeError, ValueError):
            fallback_timeout_seconds = 20.0

    primary_model = model_name or os.environ.get("NIBLIT_INTRADAY_ADVISOR_MODEL") or "qwen2.5-coder-3b"

    consensus = str(context.get("consensus", "HOLD"))

    def _build_payload(model: str) -> Dict[str, Any]:
        return {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an advisory trading cognition module. Reply with JSON: {\"verdict\": \"BUY|SELL|HOLD\", \"rationale\": \"short\"}.",
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "symbol": context.get("symbol"),
                            "consensus": consensus,
                            "signals": [
                                {
                                    "tf": s.get("timeframe"),
                                    "side": s.get("proposed_side"),
                                    "conf": s.get("confidence"),
                                    "regime": s.get("regime"),
                                }
                                for s in (context.get("signals") or [])
                            ],
                        }
                    ),
                },
            ],
        }

    attempts = (
        ("live_gguf_http", endpoint_url, primary_model, timeout_seconds),
        ("live_ollama_http", fallback_endpoint_url, fallback_model_name, fallback_timeout_seconds),
    )
    fallback_chain: List[Dict[str, Any]] = []
    for source, url, model, timeout in attempts:
        try:
            payload = _build_payload(model)
            req = Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read(65536).decode("utf-8"))
            content = (
                raw.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            parsed = json.loads(content) if content.startswith("{") else {}
            verdict = str(parsed.get("verdict", consensus)).upper()
            if verdict not in {"BUY", "SELL", "HOLD"}:
                verdict = consensus
            return {
                "source": source,
                "model": model,
                "verdict": verdict,
                "rationale": str(parsed.get("rationale", "live_gguf_advisory"))[:160],
                "advisory_only": True,
                "fallback_chain": fallback_chain,
            }
        except Exception as exc:
            fallback_chain.append({
                "source": source,
                "error_type": type(exc).__name__,
            })
            continue

    # Deterministic fallback
    return {
        "source": "deterministic_gguf_fallback",
        "model": primary_model,
        "verdict": consensus,
        "fallback_reason": fallback_chain[-1]["error_type"] if fallback_chain else "unknown",
        "advisory_only": True,
        "fallback_chain": fallback_chain,
    }
