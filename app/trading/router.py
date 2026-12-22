"""Phase 12 — Trading API Endpoints.

REST endpoints for the complete trading pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from ..security import (
    require_trading_control_access,
    require_trading_read_access,
)
from .api_models import ReasoningProposalRequest
from .models import PortfolioState, TradeProposal
from .mt5_governance import DEFAULT_TRADING_BACKEND

logger = logging.getLogger(__name__)

# Two tiers, declared per route rather than once for the prefix:
#
# * read/observation routes admit a loopback caller (the desktop and the Core
#   process on this machine) or a caller presenting the service token;
# * control-plane routes (anything that can cause work or change state) always
#   require the service token, because loopback alone is not authority to trade.
#
# A new route must state its tier, so it cannot silently inherit a boundary
# weaker than the work it performs.
_READ = [Depends(require_trading_read_access)]
_CONTROL = [Depends(require_trading_control_access)]

router = APIRouter(prefix="/trading", tags=["trading"])


def _bars_error(exc: Any) -> HTTPException:
    """Uniform refusal for "the observer could not give bars"."""
    return HTTPException(
        status_code=503,
        detail={
            "code": exc.code,
            "detail": exc.detail,
            "near_matches": list(exc.near_matches),
            "source": "mt5_observer",
        },
    )


@router.get("/market/state", dependencies=_READ)
def get_market_state(
    symbol: str | None = None, timeframe: str = "1h", refresh: bool = False
) -> dict[str, Any]:
    """Market state derived from the bars Cloud already holds.

    The bars come from the observer terminal's read-only path. ``spread`` is
    read from the symbol's own information (points × point size) and stays null
    when the terminal gives none. With no symbol, the last derived state of
    every tracked symbol is returned.
    """
    from .market_intelligence import get_market_intelligence
    from .mt5_observer_bars import ObserverBarsError, get_snapshot

    engine = get_market_intelligence()
    if not symbol:
        return {s: st.to_dict() for s, st in engine.get_all_states().items()}
    try:
        snapshot, meta = get_snapshot(symbol, timeframe, refresh=refresh)
    except ObserverBarsError as exc:
        raise _bars_error(exc) from exc
    payload = engine.analyze(snapshot).to_dict()
    quote = meta.get("quote")
    payload.update({
        "timeframe": snapshot.timeframe,
        "source": "mt5_observer",
        "stale": bool(meta["stale"]),
        "age_seconds": meta["age_seconds"],
        # Raw symbol information behind the price spread, null when absent.
        "spread_points": quote["spread_points"] if quote else None,
        "point": quote["point"] if quote else None,
        "digits": quote["digits"] if quote else None,
    })
    return payload


@router.get("/market/symbols", dependencies=_READ)
def get_market_symbols(search: str = "", limit: int = 200) -> dict[str, Any]:
    """List the observer terminal's symbols. Read-only, no orders."""
    from .mt5_observer_bars import ObserverBarsError, list_symbols

    try:
        return list_symbols(search=search, limit=limit)
    except ObserverBarsError as exc:
        raise _bars_error(exc) from exc


@router.get("/market/snapshot", dependencies=_READ)
def get_market_snapshot(
    symbol: str, timeframe: str = "1h", bars: int = 200, refresh: bool = False
) -> dict[str, Any]:
    """Market snapshot with the closed bars themselves, not only a count.

    Bars are cached per (symbol, timeframe) for 60 seconds; ``refresh=true``
    bypasses the cache. The forming bar is never served. When another reader
    holds the terminal, cached bars are returned with ``"stale": true``; with
    no cache the answer is a 503 that lists near-matching terminal symbols.
    """
    from .mt5_observer_bars import (
        DEFAULT_BAR_COUNT, ObserverBarsError, bars_payload, get_snapshot,
    )

    try:
        snapshot, meta = get_snapshot(
            symbol, timeframe, bars or DEFAULT_BAR_COUNT, refresh=refresh
        )
    except ObserverBarsError as exc:
        raise _bars_error(exc) from exc
    # The cache may hold more bars than this caller asked for.
    wanted = int(bars or DEFAULT_BAR_COUNT)
    payload_bars = bars_payload(snapshot)[-wanted:]
    # The spread comes from the symbol's own information (points × point size),
    # read in the same terminal attachment as the bars. No order book, no fake 0.
    quote = meta.get("quote")
    spread = quote["spread_price"] if quote else None
    return {
        "symbol": snapshot.symbol,
        "timeframe": snapshot.timeframe,
        "source": "mt5_observer",
        "stale": bool(meta["stale"]),
        "age_seconds": meta["age_seconds"],
        "candles": len(payload_bars),
        "bars": payload_bars,
        "latest_price": snapshot.latest_price,
        "spread": spread,
        "spread_points": quote["spread_points"] if quote else None,
        "point": quote["point"] if quote else None,
        "digits": quote["digits"] if quote else None,
        "atr": snapshot.atr,
        "volatility": snapshot.realized_volatility,
        "timestamp": snapshot.timestamp,
    }


@router.get("/portfolio", dependencies=_READ)
def get_portfolio() -> dict[str, Any]:
    from .risk_engine import get_risk_engine
    return get_risk_engine().get_portfolio().to_dict()


@router.get("/trades/open", dependencies=_READ)
def get_open_trades() -> dict[str, Any]:
    from .freqtrade_adapter import get_freqtrade_adapter
    adapter = get_freqtrade_adapter()
    return {"open_trades": adapter.get_open_trades()}


@router.get("/trades/history", dependencies=_READ)
def get_trade_history(limit: int = 50) -> list[dict[str, Any]]:
    from .execution_feedback import get_execution_feedback
    feedback = get_execution_feedback()
    return [r.to_dict() for r in feedback.get_results(limit=limit)]


@router.post("/trade/proposal", dependencies=_CONTROL)
def create_proposal(symbol: str, timeframe: str = "1h") -> dict[str, Any]:
    from .pipeline import get_trading_pipeline
    pipeline = get_trading_pipeline()
    result = pipeline.run_cycle(symbol, timeframe)
    return result


@router.post("/trade/validate", dependencies=_CONTROL)
def validate_proposal(payload: dict[str, Any]) -> dict[str, Any]:
    from .gguf_validator import get_gguf_validator
    from .models import TradeProposal
    proposal = TradeProposal(
        symbol=payload.get("symbol", ""),
        side=payload.get("side", "long"),
        entry_price=float(payload.get("entry_price", 0)),
        stop_loss=float(payload.get("stop_loss", 0)),
        take_profit=float(payload.get("take_profit", 0)),
        expected_risk_reward=float(payload.get("expected_risk_reward", 0)),
        confidence=float(payload.get("confidence", 0.5)),
        rationale=payload.get("rationale", ""),
    )
    validator = get_gguf_validator()
    validation = validator.validate(proposal)
    return validation.to_dict()


@router.post("/trade/execute", dependencies=_CONTROL)
def execute_trade(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    # Generic approved/confidence/analysis envelopes are not order permission.
    # Only an existing Core human confirmation may cross this boundary.
    from .freqtrade_adapter import get_freqtrade_adapter
    if set(payload)!={"core_confirmation"}:
        return {"status":"execution_blocked","reason":"core_human_ticket_required",
                "execution_authorized":False}
    return get_freqtrade_adapter().confirm_core_ticket(
        payload["core_confirmation"],request.headers.get("x-core-desk-token",""))


@router.get("/risk/status", dependencies=_READ)
def get_risk_status() -> dict[str, Any]:
    from .risk_engine import get_risk_engine
    return get_risk_engine().status()


@router.get("/pipeline/status", dependencies=_READ)
def get_pipeline_status() -> dict[str, Any]:
    from .pipeline import get_trading_pipeline
    return get_trading_pipeline().status()


@router.post("/pipeline/pause", dependencies=_CONTROL)
def pause_pipeline() -> dict[str, str]:
    from .pipeline import get_trading_pipeline
    get_trading_pipeline().pause()
    return {"status": "paused"}


@router.post("/pipeline/resume", dependencies=_CONTROL)
def resume_pipeline() -> dict[str, str]:
    from .pipeline import get_trading_pipeline
    get_trading_pipeline().resume()
    return {"status": "resumed"}


@router.get("/feedback/statistics", dependencies=_READ)
def get_feedback_statistics() -> dict[str, Any]:
    from .execution_feedback import get_execution_feedback
    return get_execution_feedback().get_statistics()


@router.get("/proposals/history", dependencies=_READ)
def get_proposal_history(limit: int = 50) -> list[dict[str, Any]]:
    from .lean_bridge import get_lean_bridge
    return [p.to_dict() for p in get_lean_bridge().get_proposal_history(limit)]


@router.get("/validations/history", dependencies=_READ)
def get_validation_history(limit: int = 50) -> list[dict[str, Any]]:
    from .gguf_validator import get_gguf_validator
    return [v.to_dict() for v in get_gguf_validator().get_history(limit)]


@router.get("/intents/history", dependencies=_READ)
def get_intent_history(limit: int = 50) -> list[dict[str, Any]]:
    from .trade_intent import get_trade_intent_factory
    return [i.to_dict() for i in get_trade_intent_factory().get_history(limit)]


# ── reasoning proposal inspection ────────────────────────────────────────────


@router.get("/reasoning/status", dependencies=_READ)
def reasoning_status() -> dict[str, Any]:
    """Report the reasoning runtime and the last generation attempt."""
    from .gguf_proposal import get_proposal_generator, resolve_runtime

    generator = get_proposal_generator()
    runtime: dict[str, Any]
    try:
        runtime = {"available": True, **resolve_runtime().to_dict()}
    except Exception as exc:
        runtime = {
            "available": False,
            "status": getattr(exc, "status", "unavailable"),
            "reason": getattr(exc, "reason", str(exc)),
        }
    return {
        "runtime": runtime,
        "generator": generator.status(),
        "advisory_only": True,
    }


@router.get("/reasoning/proposals", dependencies=_READ)
def reasoning_proposals(limit: int = 20) -> list[dict[str, Any]]:
    """Inspect recent reasoning proposals, including rejections."""
    from .gguf_proposal import get_proposal_generator

    return [item.to_dict() for item in get_proposal_generator().get_history(limit)]


# ── operator execution controls ──────────────────────────────────────────────


def _operator_status_payload() -> dict[str, Any]:
    from .demo_verification import demo_readiness
    from .gguf_proposal import get_proposal_generator, resolve_runtime
    from .fx_sizing import get_sizing_engine
    from .operator import get_operator_control
    from .pipeline import get_trading_pipeline
    from .risk_engine import get_risk_engine

    control = get_operator_control()
    try:
        runtime: dict[str, Any] = {"available": True, **resolve_runtime().to_dict()}
    except Exception as exc:
        runtime = {
            "available": False,
            "status": getattr(exc, "status", "unavailable"),
            "reason": getattr(exc, "reason", str(exc)),
        }
    last = get_proposal_generator().get_last()
    return {
        "operator": control.status(),
        "demo": demo_readiness(),
        "reasoning": {
            "runtime": runtime,
            "last_status": last.status if last else None,
            "last_abstained": last.abstained if last else None,
            "last_latency_ms": round(last.latency_ms, 2) if last else None,
        },
        "pipeline": get_trading_pipeline().status(),
        "risk": get_risk_engine().status(),
        "sizing": get_sizing_engine().status(),
        "live_trading": False,
    }


@router.get("/operator/status", dependencies=_READ)
def operator_status() -> dict[str, Any]:
    """Authoritative execution state, with the evidence behind it."""
    return _operator_status_payload()


@router.post("/operator/enable", dependencies=_CONTROL)
def operator_enable(payload: dict[str, Any]) -> dict[str, Any]:
    """Enable demo execution against a *server-verified* demo account.

    The account verification is fetched from Core here; it is never taken from
    the request body. A local toggle cannot enable execution on its own.
    """
    from .demo_verification import verify_demo_account
    from .operator import get_operator_control

    verification = verify_demo_account()
    result = get_operator_control().enable(
        verification=verification,
        allowlist=payload.get("allowlist") or [],
        max_volume=payload.get("max_volume", 0.0),
        max_positions=payload.get("max_positions", 0),
        max_exposure=payload.get("max_exposure", 0.0),
        session_start_utc=payload.get("session_start_utc", 0.0),
        session_end_utc=payload.get("session_end_utc", 24.0),
        actor=str(payload.get("actor") or ""),
    )
    result["verification"] = verification.to_dict()
    return result


@router.post("/operator/disable", dependencies=_CONTROL)
def operator_disable(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    from .operator import get_operator_control

    actor = str((payload or {}).get("actor") or "operator")
    return get_operator_control().disable(actor=actor)


@router.post("/operator/stop", dependencies=_CONTROL)
def operator_stop(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Immediate stop for new order submissions."""
    from .operator import get_operator_control

    actor = str((payload or {}).get("actor") or "operator")
    return get_operator_control().stop(actor=actor)


@router.get("/operator/denials", dependencies=_READ)
def operator_denials(limit: int = 50) -> list[dict[str, Any]]:
    from .operator import get_operator_control

    return get_operator_control().denials(limit)


# ── deterministic position sizing ────────────────────────────────────────────


@router.get("/sizing/status", dependencies=_READ)
def sizing_status() -> dict[str, Any]:
    """Sizing engine identity, bookings and the last decision."""
    from .fx_sizing import get_sizing_engine

    return get_sizing_engine().status()


@router.get("/sizing/history", dependencies=_READ)
def sizing_history(limit: int = 20) -> list[dict[str, Any]]:
    """Recent sizing decisions, including rejections and their reason codes."""
    from .fx_sizing import get_sizing_engine

    return [item.to_dict() for item in get_sizing_engine().history(limit)]


@router.get("/sizing/specification", dependencies=_READ)
def sizing_specification(symbol: str) -> dict[str, Any]:
    """Broker-sourced account evidence and symbol specification for ``symbol``.

    This is the same evidence the sizing engine consumes, so an operator can
    see exactly which contract size, volume step, tick value and conversion
    the calculation used — and whether it came from the broker at all.
    """
    from .broker_evidence import fetch_market_evidence

    return fetch_market_evidence(symbol).to_dict()


@router.post("/sizing/preview", dependencies=_CONTROL)
def sizing_preview(
    symbol: str, stop_loss: float, side: str = "long", risk_percent: float = 0.005
) -> dict[str, Any]:
    """Size a hypothetical entry at the current broker quote. Books nothing.

    No order is created, no authorisation is produced and no risk budget is
    reserved. This is the operator's reconstructable calculation.
    """
    from .broker_evidence import fetch_market_evidence
    from .fx_sizing import SizingLimits, SizingPortfolio, SizingRequest, get_sizing_engine

    evidence = fetch_market_evidence(symbol)
    if not evidence.verified or evidence.spec is None or evidence.account is None:
        return {
            "status": "unavailable",
            "reason": evidence.reason,
            "broker_evidence": evidence.to_dict(),
            "execution_authorized": False,
        }
    limits = SizingLimits(max_volume=min(0.10, evidence.volume_ceiling or 0.10))
    decision = get_sizing_engine().size(
        SizingRequest(
            source_proposal_id="operator-preview",
            symbol=symbol,
            side=side,
            entry_price=evidence.entry_for(side),
            stop_loss=stop_loss,
            instrument=evidence.spec,
            account=evidence.account,
            conversions=_preview_conversions(evidence),
            risk_percent=min(risk_percent, limits.max_risk_percent),
            price_observed_at=evidence.observed_at,
            price_source="demo_gateway_quote",
            portfolio=SizingPortfolio(),
            limits=limits,
            correlation_group=evidence.spec.base_currency,
        )
    )
    return {
        "status": "ok" if decision.within_budget else "rejected",
        "decision": decision.to_dict(),
        "execution_authorized": False,
    }


def _preview_conversions(evidence: Any) -> Any:
    from .pipeline import _conversions_for

    return _conversions_for(evidence, evidence.entry_for("long"))


@router.get("/demo/readiness", dependencies=_READ)
def demo_readiness_endpoint() -> dict[str, Any]:
    """Profile diagnostics plus live demo verification, no secret values."""
    from .demo_verification import demo_readiness

    return demo_readiness()


@router.get("/health", dependencies=_READ)
def trading_health() -> dict[str, Any]:
    from .market_adapter import get_market_data_adapter
    from .market_intelligence import get_market_intelligence
    from .freqtrade_adapter import get_freqtrade_adapter
    from .risk_engine import get_risk_engine
    from .pipeline import get_trading_pipeline
    from ..execution.local_simulator import get_local_simulator
    return {
        "market_adapter": get_market_data_adapter().status(),
        "market_intelligence": get_market_intelligence().status(),
        "freqtrade": get_freqtrade_adapter().status(),
        "risk_engine": get_risk_engine().status(),
        "pipeline": get_trading_pipeline().status(),
        "simulation": get_local_simulator().identity(),
    }

# ── reasoning-proposal contract (Core → Cloud advisory stage) ────────────────


@router.post("/reasoning/proposal", dependencies=_CONTROL)
def reasoning_proposal(
    payload: ReasoningProposalRequest,
    request: Request,
) -> JSONResponse:
    """Produce one contract-shaped advisory proposal from the local model.

    Authorization is *not* carried by the document: the proposal records what
    the model concluded and the evidence it saw, and Core derives permission
    from that separately. A caller naming a different contract version is
    refused rather than served an unvalidated dialect.
    """
    from ..problem_details import Problem
    from . import telemetry
    from .contract import CONTRACT_ID
    from .reasoning_service import get_reasoning_service

    if payload.contract != CONTRACT_ID:
        raise Problem(
            "unsupported_contract_version",
            422,
            f"supported contract is {CONTRACT_ID!r}, received {payload.contract!r}",
        )
    correlation = (
        request.headers.get("x-request-id") or payload.correlation_id or ""
    ).strip()
    model_manager = getattr(request.app.state, "model_manager", None)
    with telemetry.span(
        "cloud_request",
        **{
            "niblit.contract": CONTRACT_ID,
            "niblit.decision_id": payload.decision_id,
            "niblit.correlation_id": correlation,
            "niblit.symbol": payload.symbol,
            "niblit.side": payload.side,
        },
    ) as request_span:
        document, appended = get_reasoning_service().propose(
            payload,
            correlation_id=correlation,
            model_manager=model_manager,
        )
        request_span.set_attribute("niblit.ledger_appended", bool(appended))
    return JSONResponse(
        status_code=200,
        content=document,
        headers={
            "x-niblit-contract": CONTRACT_ID,
            "x-niblit-correlation-id": correlation,
            "x-niblit-ledger-appended": "true" if appended else "false",
        },
    )


@router.get("/reasoning/history", dependencies=_READ)
def reasoning_history(limit: int = 50) -> list[dict[str, Any]]:
    """Read the reasoning-proposal ledger, newest last."""
    from .validation_ledger import get_validation_ledger

    return get_validation_ledger().recent_proposals(limit)


@router.get("/contract/status", dependencies=_READ)
def reasoning_contract_status() -> dict[str, Any]:
    """Publish the contract digest and the telemetry chain it feeds."""
    from .contract import contract_status
    from .telemetry import telemetry_status

    return {"schema": contract_status(), "telemetry": telemetry_status()}


@router.get("/governed/readiness", dependencies=_READ)
def governed_gate_readiness() -> dict[str, Any]:
    """Return deterministic end-to-end gate readiness without reading .env or exposing secrets."""
    import json
    import os
    from pathlib import Path
    from .governed_workflows import build_end_to_end_gate_readiness

    manifest = None
    manifest_status = "not_configured"
    raw_manifest_path = (os.environ.get("NIBLIT_RELEASE_MANIFEST") or "").strip()
    if raw_manifest_path:
        manifest_path = Path(raw_manifest_path)
        if not manifest_path.is_file():
            manifest_status = "missing"
        else:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_status = "loaded"
            except Exception:
                manifest_status = "unreadable"

    return build_end_to_end_gate_readiness(
        external_token_present=bool(os.environ.get("NIBLIT_EXTERNAL_TOKEN")),
        release_manifest=manifest,
        release_manifest_status=manifest_status,
    )


@router.get("/governed/audit", dependencies=_READ)
def governed_audit_receipts(limit: int = 50) -> dict[str, Any]:
    """Return recent immutable governed-workflow audit receipts without secret material."""
    from .governed_workflows import get_governed_workflow_engine
    from .mt5_governance import PROTECTED_POSITION_ID

    entries = get_governed_workflow_engine().audit_log
    return {
        "excluded_position_id": PROTECTED_POSITION_ID,
        "count": len(entries),
        "receipts": entries[-max(1, int(limit)):],
    }


@router.post("/governed/preflight/screen", dependencies=_CONTROL)
def governed_preflight_screen(payload: dict[str, Any]) -> dict[str, Any]:
    """Screen candidate symbols against broker min-lot and free-margin bounds without dispatching."""
    from .mt5_governance import PROTECTED_POSITION_ID
    from .mt5_official_order_control import screen_affordable_symbols

    symbols = [str(s) for s in (payload.get("symbols") or ["ETHUSDm", "BTCUSDm"])]
    side = str(payload.get("side") or "buy")
    volume = float(payload.get("volume", 0.01))
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {
            "backend_default": DEFAULT_TRADING_BACKEND,
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "error": "MetaTrader5_not_installed",
            "affordable_symbols": [],
            "rejected_symbols": [],
        }

    if not mt5.initialize():
        return {
            "backend_default": DEFAULT_TRADING_BACKEND,
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "error": f"mt5_initialize_failed:{mt5.last_error()}",
            "affordable_symbols": [],
            "rejected_symbols": [],
        }
    try:
        return screen_affordable_symbols(mt5, symbols=symbols, side=side, requested_volume=volume)
    finally:
        mt5.shutdown()


@router.post("/governed/session-3h/evaluate", dependencies=_CONTROL)
def governed_session_3h_evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 3-hour adaptive session entry caps and early loss-cut decisions without dispatching."""
    from .session_3h_adaptive_controller import ThreeHourSessionState, evaluate_session_cycle

    state = ThreeHourSessionState.with_duration(
        duration_minutes=payload.get("duration_minutes"),
        duration_hours=payload.get("duration_hours"),
        opened_trades_count=int(payload.get("opened_trades_count", 0)),
        open_positions=list(payload.get("open_positions") or []),
        realized_pnl_usd=float(payload.get("realized_pnl_usd", 0.0)),
    )
    return evaluate_session_cycle(
        state=state,
        candidate_symbol=str(payload.get("candidate_symbol") or "ETHUSDm"),
        market_signals=dict(payload.get("market_signals") or {}),
        core_approved=bool(payload.get("core_approved", False)),
    )


@router.post("/governed/dispatch", dependencies=_CONTROL)
def governed_order_dispatch(payload: dict[str, Any]) -> dict[str, Any]:
    """The sole Cloud broker path; Core must consume the approval and lease first."""
    import json
    import math

    from .executor_core_client import CoreExecutorClient, CoreExecutorRefused
    from .executor_view import ExecutorViewError, mcs_base_url, require_matching_evidence
    from .governed_workflows import ActionScope, get_governed_workflow_engine
    from .repeat_guard import RepeatGuardConfigError, RepeatGuardRefused, check_repeat

    from .mt5_dispatch import (
        DispatchRefused, build_order_request, dispatch as mt5_send,
        enforce_operator_caps, precheck as mt5_precheck,
    )
    from .trade_executor import TradeExecutorError, initialize_trade_terminal

    actor = str(payload.get("actor") or "operator")[:80]
    approval_id = str(payload.get("approval_id") or "").strip()
    trace_id = str(payload.get("trace_id") or "").strip()
    environment = str(payload.get("environment") or "").strip().lower()
    order_request = dict(payload.get("order_request") or {})
    if environment != "demo":
        raise HTTPException(status_code=403, detail={"code": "demo_only_executor"})
    if not approval_id or not trace_id or not order_request:
        raise HTTPException(status_code=422, detail={"code": "core_approval_and_trace_required"})
    # MCS evidence is mandatory for this path: no fresh view, no order.
    engine = get_governed_workflow_engine()

    def receipt(result: str, reason: str, detail: dict[str, Any] | None = None) -> bool:
        try:
            receipt_detail = {"reason": reason, **(detail or {})}
            engine._record_audit(
                actor=actor, action=ActionScope.TRADING_DEMO_DISPATCH,
                scope=f"demo:{str(order_request.get('symbol') or '')[:32]}",
                approval_reference=approval_id, result=result,
                correlation_id=trace_id, detail=json.dumps(receipt_detail, sort_keys=True),
            )
            return True
        except Exception:
            logger.exception("Cloud execution receipt append failed for trace_id=%s", trace_id)
            return False

    try:
        # Only orders this executor had accepted for this exact broker symbol,
        # inside the window, count. A request or a refusal writes no dispatched
        # row, and the close leg is a different action, so neither counts.
        check_repeat(str(order_request.get("symbol") or ""))
    except RepeatGuardConfigError as exc:
        # A loosening setting is an invalid configuration: refuse, and keep the
        # evidence that no terminal was touched.
        mismatch_detail = {**exc.to_dict(), "broker_calls": 0, "terminal_attached": False}
        receipt("refused", exc.code, mismatch_detail)
        raise HTTPException(status_code=409, detail=mismatch_detail) from exc
    except RepeatGuardRefused as exc:

        logger.warning(
            "Cloud executor repeat refused code=%s trace_id=%s symbol=%s "
            "window_seconds=%s count=%s earliest_order_ticket=%s "
            "terminal_attached=false broker_calls=0",
            exc.code, trace_id, exc.symbol, exc.window_seconds, exc.count,
            exc.earliest_order_ticket,
        )
        repeat_detail = {**exc.to_dict(), "broker_calls": 0, "terminal_attached": False}
        receipt("refused", exc.code, repeat_detail)
        raise HTTPException(status_code=409, detail=repeat_detail) from exc

    try:
        client = CoreExecutorClient()
    except CoreExecutorRefused as exc:
        raise HTTPException(status_code=503, detail={"code": str(exc)}) from exc
    lease = None
    mt5 = None
    consumed = None
    terminal_identity = None
    lease_released = False

    timeframe = str(payload.get("timeframe") or "").strip() or "1h"
    try:
        # The executor reads the view itself, before the terminal is touched.
        # No terminal call and no broker call happens above this line.
        mcs_view = require_matching_evidence(
            approval_id=approval_id,
            action_digest_value=str(payload.get("action_digest") or ""),
            trace_id=trace_id,
            symbol=str(order_request.get("symbol") or ""),
            timeframe=timeframe,
        )
    except ExecutorViewError as exc:
        logger.warning(
            "Cloud executor view refused code=%s trace_id=%s symbol=%s "
            "terminal_attached=false broker_calls=0",
            exc.code, trace_id, order_request.get("symbol"),
        )
        receipt("refused", exc.code, {
            "trace_id": trace_id, "broker_calls": 0,
            "mcs_base_url": mcs_base_url(),
        })
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "detail": exc.detail,
                    "broker_calls": 0, "mcs_base_url": mcs_base_url()},
        ) from exc

    try:
        import MetaTrader5 as mt5_module  # type: ignore
        mt5 = mt5_module
        terminal_identity = initialize_trade_terminal("demo", mt5)
        lease = client.acquire(
            trace_id=trace_id, owner_identity=terminal_identity["identity"],
            approval_id=approval_id, ttl_seconds=60, mutation="demo.order.submit",
        )
        # The precheck reads live broker positions and applies the canonical caps.
        built = build_order_request(mt5, order_request)
        from .mt5_dispatch import ORDER_TYPE_BUY
        actual_ticket = {
            "symbol": str(built["symbol"]).strip().upper(),
            "side": "buy" if int(built["type"]) == ORDER_TYPE_BUY else "sell",
            "volume": float(built["volume"]),
            "price": float(built["price"]),
            "sl": None if not float(built["sl"]) else float(built["sl"]),
            "tp": None if not float(built["tp"]) else float(built["tp"]),
            "executing_identity": terminal_identity["identity"],
        }
        # Core compares the broker-built request to the approved digest and
        # writes the refusal receipt if any field or executor identity changed.
        caps_snapshot = enforce_operator_caps(mt5, order_request)
        mt5_precheck(mt5, order_request, built_request=built)
        client.heartbeat(lease_id=lease["lease_id"],
                         owner_identity=terminal_identity["identity"], trace_id=trace_id)
        consumed = client.consume(
            approval_id=approval_id, ticket=actual_ticket, trace_id=trace_id,
            lease_id=lease["lease_id"], owner_identity=terminal_identity["identity"],
            mutation="demo.order.submit",
        )
        client.heartbeat(lease_id=lease["lease_id"],
                         owner_identity=terminal_identity["identity"], trace_id=trace_id)
        core_grant = client.execution_grant(consumed, lease, trace_id)
        broker_response = mt5_send(mt5, order_request, core_grant=core_grant,
                                    built_request=built)
        deal = broker_response.get("deal")
        fill = None
        if deal:
            try:
                deals = mt5.history_deals_get(ticket=int(deal))
                if deals:
                    item = deals[0]
                    fill = {
                        "trace_id": trace_id,
                        "ticket": getattr(item, "ticket", None),
                        "order": getattr(item, "order", None),
                        "volume": getattr(item, "volume", None),
                        "price": getattr(item, "price", None),
                        "time": getattr(item, "time", None),
                        "symbol": getattr(item, "symbol", None),
                        "comment": getattr(item, "comment", None),
                    }
            except Exception:
                fill = None
        try:
            raw_positions = mt5.positions_get(symbol=actual_ticket["symbol"])
            positions = None if raw_positions is None else [
                {"trace_id": trace_id, "ticket": getattr(item, "ticket", None),
                 "volume": getattr(item, "volume", None),
                 "price_open": getattr(item, "price_open", None),
                 "sl": getattr(item, "sl", None), "tp": getattr(item, "tp", None),
                 "symbol": getattr(item, "symbol", None),
                 "comment": getattr(item, "comment", None)}
                for item in raw_positions
            ]
        except Exception:
            positions = None
        result = {
            "trace_id": trace_id,
            "mcs_trace_id": mcs_view["mcs_trace_id"],
            "mcs_correlation_id": mcs_view["mcs_correlation_id"],
            "cloud_trace_id": trace_id,
            "mcs_symbol": mcs_view["symbol"],
            "as_of_bar_close": mcs_view["as_of_bar_close"],
            "invalidation_price": mcs_view["invalidation_price"],
            "confidence_band": mcs_view["confidence_band"],
            "mcs_base_url": mcs_view["mcs_base_url"],
            "mcs_timeframe": timeframe,
            "approval_consumption": consumed,
            "execution_lease_id": lease["lease_id"],
            "executor_identity": terminal_identity["identity"],
            "precheck": {"trace_id": trace_id, "ok": True, "operator_caps": caps_snapshot},
            "broker_request": {"trace_id": trace_id, "request": broker_response.get("broker_request")},
            "broker_response": {"trace_id": trace_id, **{k: broker_response.get(k) for k in
                                ("retcode", "order", "deal", "volume", "price", "comment", "ok")}},
            "fill": fill,
            "positions_after_dispatch": positions,
            "dispatched": bool(broker_response.get("ok")),
        }
        result["receipt_recorded"] = receipt(
            "dispatched" if result["dispatched"] else "refused",
            "broker_response_recorded", result,
        )
        try:
            client.release(lease_id=lease["lease_id"],
                           owner_identity=terminal_identity["identity"], trace_id=trace_id)
            lease_released = True
            result["lease_released"] = True
        except CoreExecutorRefused:
            result["lease_released"] = False
        return result
    except CoreExecutorRefused as exc:
        receipt("refused", exc.code, {"trace_id": trace_id})
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code},
                            headers=headers) from exc
    except (DispatchRefused, TradeExecutorError) as exc:
        code = exc.code if hasattr(exc, "code") else str(exc)
        receipt("refused", code, {"trace_id": trace_id})
        raise HTTPException(status_code=409, detail={"code": code}) from exc
    except ImportError as exc:
        receipt("refused", "mt5_python_package_unavailable")
        raise HTTPException(status_code=503, detail={"code": "mt5_python_package_unavailable"}) from exc
    finally:
        if lease is not None and not lease_released and not lease_consumed:
            try:
                client.release(lease_id=lease["lease_id"],
                               owner_identity=str(terminal_identity["identity"]), trace_id=trace_id)
            except Exception:
                logger.exception("Core execution lease release failed for trace_id=%s", trace_id)
        if mt5 is not None:
            try:
                mt5.shutdown()
            except Exception:
                pass


@router.post("/governed/trade/dispatch", dependencies=_CONTROL)
def governed_trade_dispatch(payload: dict[str, Any]) -> dict[str, Any]:
    """One thin trade path: Core approval + lease, fixed caps, portable terminal, broker read-back."""
    from .trade_executor import TradeExecutorError, dispatch_trade

    try:
        result = dispatch_trade(dict(payload))
    except TradeExecutorError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "detail": exc.detail}) from exc
    return result


@router.post("/governed/flatten", dependencies=_CONTROL)
def governed_position_flatten(payload: dict[str, Any]) -> dict[str, Any]:
    """Close exactly one demo position: its own Core lease, the opening trace."""
    import json

    from .executor_core_client import CoreExecutorClient, CoreExecutorRefused
    from .governed_workflows import ActionScope, get_governed_workflow_engine
    from .mt5_dispatch import DispatchRefused
    from .trade_executor import TradeExecutorError, initialize_trade_terminal
    from .mt5_flatten import (
        CLOSE_MUTATION, build_flatten_ticket, dispatch_flatten,
        validate_flatten_ticket,
    )
    from .mt5_official_order_control import build_mt5_close_position_request

    actor = str(payload.get("actor") or "operator")[:80]
    approval_id = str(payload.get("approval_id") or "").strip()
    trace_id = str(payload.get("trace_id") or "").strip()
    environment = str(payload.get("environment") or "").strip().lower()
    symbol = str(payload.get("symbol") or "").strip()
    if environment != "demo":
        raise HTTPException(status_code=403, detail={"code": "demo_only_executor"})
    if not approval_id or not trace_id or not symbol:
        raise HTTPException(status_code=422, detail={"code": "core_approval_and_trace_required"})
    try:
        position_ticket = int(payload.get("position_ticket"))
        position_type = int(payload.get("position_type"))
        volume = float(payload.get("volume"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "position_ticket_required"}) from exc

    from .executor_view import read_view_best_effort

    timeframe = str(payload.get("timeframe") or "1m").strip() or "1m"
    # Record what the market view said at close time, but never let it refuse a
    # close: a missing, stale or unmapped view is written down, not enforced.
    close_view = read_view_best_effort(symbol, timeframe, timeout=5.0)

    try:
        client = CoreExecutorClient()
    except CoreExecutorRefused as exc:
        raise HTTPException(status_code=503, detail={"code": str(exc)}) from exc
    lease = None
    mt5 = None
    terminal_identity = None
    lease_released = False
    lease_consumed = False
    engine = get_governed_workflow_engine()

    def receipt(result: str, reason: str, detail: dict[str, Any] | None = None) -> bool:
        try:
            receipt_detail = {"reason": reason, "mcs_close_view": close_view,
                              **(detail or {})}
            engine._record_audit(
                actor=actor, action=ActionScope.TRADING_DEMO_FLATTEN,
                scope=f"demo:{symbol[:32]}", approval_reference=approval_id,
                result=result, correlation_id=trace_id,
                detail=json.dumps(receipt_detail, sort_keys=True),
            )
            return True
        except Exception:
            logger.exception("Cloud flatten receipt append failed for trace_id=%s", trace_id)
            return False

    try:
        import MetaTrader5 as mt5_module  # type: ignore
        mt5 = mt5_module
        terminal_identity = initialize_trade_terminal("demo", mt5)
        approved_ticket = None
        ticket_payload = payload.get("ticket")
        if ticket_payload is not None:
            approved_ticket = validate_flatten_ticket(
                mt5, ticket=ticket_payload, symbol=symbol,
                position_ticket=position_ticket, position_type=position_type,
                volume=volume, executing_identity=terminal_identity["identity"],
            )
        # A close is a different mutation; a submit lease must not cover it.
        lease = client.acquire(
            trace_id=trace_id, owner_identity=terminal_identity["identity"],
            approval_id=approval_id, ttl_seconds=60, mutation=CLOSE_MUTATION,
        )
        built = build_mt5_close_position_request(
            mt5, symbol=symbol, position_ticket=position_ticket,
            position_type=position_type, volume=volume, trace_id=trace_id,
        )
        if approved_ticket is not None:
            built["price"] = float(approved_ticket["price"])
            built["deviation"] = max(200, int(built.get("deviation") or 0))
            ticket = approved_ticket
        else:
            ticket = build_flatten_ticket(
                mt5, symbol=symbol, position_ticket=position_ticket,
                position_type=position_type, volume=volume,
                executing_identity=terminal_identity["identity"],
            )
        client.heartbeat(lease_id=lease["lease_id"],
                         owner_identity=terminal_identity["identity"], trace_id=trace_id)
        consumed = client.consume(
            approval_id=approval_id, ticket=ticket, trace_id=trace_id,
            lease_id=lease["lease_id"], owner_identity=terminal_identity["identity"],
            mutation=CLOSE_MUTATION,
        )
        # Consumption turns the lease into a consumed single-use lease; it is
        # not held anymore, so there is no heartbeat or release after this point.
        lease_consumed = True
        core_grant = client.execution_grant(consumed, lease, trace_id, mutation=CLOSE_MUTATION)
        result = dispatch_flatten(
            mt5, symbol=symbol, position_ticket=position_ticket,
            position_type=position_type, volume=volume, trace_id=trace_id,
            core_grant=core_grant, built_request=built,
        )
        result["approval_consumption"] = consumed
        result["execution_lease_id"] = lease["lease_id"]
        result["executor_identity"] = terminal_identity["identity"]
        result["mutation"] = CLOSE_MUTATION
        result["receipt_recorded"] = receipt(
            "flattened" if result["closed"] else "refused",
            f"broker_close_response_recorded:{result['position_state']}", result,
        )
        try:
            client.release(lease_id=lease["lease_id"],
                           owner_identity=terminal_identity["identity"], trace_id=trace_id)
            lease_released = True
            result["lease_released"] = True
        except CoreExecutorRefused:
            result["lease_released"] = False
        return result
    except CoreExecutorRefused as exc:
        receipt("refused", exc.code, {"trace_id": trace_id})
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code},
                            headers=headers) from exc
    except (DispatchRefused, TradeExecutorError) as exc:
        code = exc.code if hasattr(exc, "code") else str(exc)
        receipt("refused", code, {"trace_id": trace_id})
        raise HTTPException(status_code=409, detail={"code": code}) from exc
    except ImportError as exc:
        receipt("refused", "mt5_python_package_unavailable")
        raise HTTPException(status_code=503, detail={"code": "mt5_python_package_unavailable"}) from exc
    finally:
        if lease is not None and not lease_released:
            try:
                client.release(lease_id=lease["lease_id"],
                               owner_identity=str(terminal_identity["identity"]), trace_id=trace_id)
            except Exception:
                logger.exception("Core flatten lease release failed for trace_id=%s", trace_id)
        if mt5 is not None:
            try:
                mt5.shutdown()
            except Exception:
                pass


@router.post("/governed/intraday/cycle", dependencies=_CONTROL)
def governed_intraday_cognition_cycle(payload: dict[str, Any]) -> dict[str, Any]:
    """Run intraday pattern/GGUF cognition and advisory-only broker preflight."""
    from .intraday_cognition_engine import (
        DEFAULT_INTRADAY_TIMEFRAMES,
        fetch_mt5_intraday_candles,
        run_intraday_cognition_and_execution_cycle,
    )
    from .session_3h_adaptive_controller import ThreeHourSessionState

    symbol = str(payload.get("symbol") or "ETHUSDm")
    backend_mode = str(payload.get("backend_mode") or "paper")
    approval_id = payload.get("approval_id")
    candles_by_tf = dict(payload.get("candles_by_tf") or {})

    mt5_mod = None
    try:
        import MetaTrader5 as mt5  # type: ignore

        if mt5.initialize():
            mt5_mod = mt5
            if not candles_by_tf:
                for spec in DEFAULT_INTRADAY_TIMEFRAMES:
                    candles_by_tf[spec.label] = fetch_mt5_intraday_candles(
                        mt5, symbol=symbol, timeframe_label=spec.label, count=spec.bars_count
                    )
    except ImportError:
        mt5_mod = None

    state = ThreeHourSessionState.with_duration(
        duration_minutes=payload.get("duration_minutes"),
        duration_hours=payload.get("duration_hours"),
        opened_trades_count=int(payload.get("opened_trades_count", 0)),
        open_positions=list(payload.get("open_positions") or []),
        realized_pnl_usd=float(payload.get("realized_pnl_usd", 0.0)),
        backend=backend_mode if backend_mode in {"paper", "demo", "live"} else "paper",
    )
    try:
        return run_intraday_cognition_and_execution_cycle(
            symbol=symbol,
            candles_by_tf=candles_by_tf,
            session_state=state,
            mt5_module=mt5_mod,
            backend_mode=backend_mode,
            approval_id=str(approval_id) if approval_id else None,
        )
    finally:
        if mt5_mod is not None:
            mt5_mod.shutdown()


@router.post("/governed/session/reconnect", dependencies=_CONTROL)
def governed_session_reconnect(payload: dict[str, Any]) -> dict[str, Any]:
    """Reconnect and reconcile persisted trading session state after restart, boot, or timeout."""
    from .session_3h_adaptive_controller import (
        DEFAULT_SESSION_STATE_PATH,
        reconnect_and_reconcile_session,
    )

    reason = str(payload.get("reason") or "restart")
    state_path = str(payload.get("state_path") or DEFAULT_SESSION_STATE_PATH)
    new_duration = payload.get("duration_minutes")
    if new_duration is None and payload.get("duration_hours") is not None:
        new_duration = max(1, int(round(float(payload["duration_hours"]) * 60.0)))

    mt5_mod = None
    live_positions = payload.get("live_positions")
    if live_positions is None:
        try:
            import MetaTrader5 as mt5  # type: ignore

            if mt5.initialize():
                mt5_mod = mt5
        except ImportError:
            mt5_mod = None

    try:
        return reconnect_and_reconcile_session(
            reason=reason,
            state_path=state_path,
            live_positions=live_positions,
            mt5_module=mt5_mod,
            new_duration_minutes=int(new_duration) if new_duration is not None else None,
        )
    finally:
        if mt5_mod is not None:
            mt5_mod.shutdown()


@router.get("/trading/governed/session/latest", dependencies=_READ)
def governed_session_latest() -> dict[str, Any]:
    """Return the sanitized persisted latest session state from governed_session_state.json."""
    from .session_3h_adaptive_controller import DEFAULT_SESSION_STATE_PATH
    import json
    from pathlib import Path

    state_path = Path(DEFAULT_SESSION_STATE_PATH)
    if not state_path.is_file():
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "session_id": None,
            "session_start_utc": None,
            "session_end_utc": None,
            "protection": {"position_622748453_excluded": True},
            "note": "No persisted session state found.",
        }
    try:
        with open(state_path, "r") as f:
            raw = json.load(f)
        # Sanitize: strip any sensitive fields
        sanitized = {
            "dispatched": raw.get("dispatched", False),
            "backend_default": raw.get("backend_default", DEFAULT_TRADING_BACKEND),
            "session_id": raw.get("session_id"),
            "session_start_utc": raw.get("session_start_utc"),
            "session_end_utc": raw.get("session_end_utc"),
            "protection": {
                "position_622748453_excluded": raw.get("protection", {}).get("position_622748453_excluded", True),
            },
            "note": raw.get("note", ""),
        }
        return sanitized
    except Exception as e:
        return {
            "dispatched": False,
            "backend_default": DEFAULT_TRADING_BACKEND,
            "session_id": None,
            "session_start_utc": None,
            "session_end_utc": None,
            "protection": {"position_622748453_excluded": True},
            "note": f"Error reading session state: {str(e)[:100]}",
        }


@router.get("/governed/edge-readiness", dependencies=_READ)
def governed_edge_and_tunnel_readiness() -> dict[str, Any]:
    """Return local edge listener health, staged Quick Tunnel URL, and restart-plan readiness."""
    from .governed_workflows import build_edge_and_tunnel_readiness

    return build_edge_and_tunnel_readiness()


@router.get("/governed/mt5/verify", dependencies=_READ)
def governed_mt5_verify() -> dict[str, Any]:
    """Verify live/demo MT5 terminal connection and account mode without exposing credentials."""
    from .mt5_governance import PROTECTED_POSITION_ID
    from .mt5_live_session_runner import probe_sanitized_mt5_terminal

    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {
            "connected": False,
            "error": "MetaTrader5_not_installed",
            "excluded_position_id": PROTECTED_POSITION_ID,
        }

    probe = probe_sanitized_mt5_terminal(mt5)
    if probe.get("connected") and mt5.initialize():
        try:
            acct = mt5.account_info()
            tmode = int(getattr(acct, "trade_mode", -1)) if acct is not None else -1
            mode_label = {0: "demo", 1: "contest", 2: "live"}.get(tmode, "unknown")
            probe["trade_mode"] = tmode
            probe["account_mode"] = mode_label
        finally:
            mt5.shutdown()
    return probe


def _mode_capabilities() -> dict[str, Any]:
    """What the operator may select, derived from verified configuration only.

    Demo eligibility comes from the verified Core demo profile and nothing else.
    A terminal that happens to be connected on this host is not an account
    verification: Cloud never talks to MetaTrader, and inferring eligibility
    from a local probe made the answer depend on whichever account the machine
    had open. That is why ``governed_mt5_verify`` stays a read-only diagnostic
    endpoint and is deliberately not consulted here.
    """
    from .demo_verification import profile_status

    profile = profile_status()
    demo_eligible = bool(profile.get("eligible"))
    issues = list(profile.get("issues") or [])[:12]
    return {
        "paper": {"available": True, "blocker": None},
        "demo": {
            "available": demo_eligible,
            "blocker": None if demo_eligible else "demo_profile_not_eligible",
            "issues": issues,
        },
        "live": {
            "available": False,
            "blocker": "funded_execution_not_enabled",
        },
    }


@router.get("/governed/mode", dependencies=_READ)
def governed_trading_mode_get() -> dict[str, Any]:
    """Return the persisted governed mode (paper by default; never auto-dispatches)."""
    from .mt5_governance import PROTECTED_POSITION_ID
    from .mode_state import read_state

    state = read_state()
    return {
        "mode": state["mode"],
        "persisted": state["persisted"],
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "capabilities": _mode_capabilities(),
    }


@router.post("/governed/mode", dependencies=_CONTROL)
def governed_trading_mode_set(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    """Persist paper/demo mode. Live stays unavailable and demo needs a verified account."""
    from .mt5_governance import PROTECTED_POSITION_ID
    from .mode_state import write_mode

    requested = str(payload.get("mode") or "paper").strip().lower()
    if requested not in {"paper", "demo", "live"}:
        raise HTTPException(status_code=400, detail="Mode must be paper, demo, or live")
    if requested == "live":
        if not bool(payload.get("confirm_live", False)):
            raise HTTPException(
                status_code=400,
                detail="Explicit confirm_live=true required to switch to live mode",
            )
        raise HTTPException(
            status_code=409,
            detail={
                "code": "live_execution_unavailable",
                "detail": "Funded execution is disabled in this build; demo dispatch requires a single-use approval.",
            },
        )
    if requested == "demo" and not _mode_capabilities()["demo"]["available"]:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "demo_not_verified",
                "detail": "The Core demo account has not been verified; execution stays disabled.",
            },
        )
    record = write_mode(requested, actor=str(payload.get("actor") or "operator")[:80])
    return {
        "mode": record["mode"],
        "persisted": True,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "capabilities": _mode_capabilities(),
    }


@router.post("/governed/evidence", dependencies=_CONTROL)
def governed_bind_view_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    """Read one fresh MCS view and bind it to a Core approval.

    The returned ``action_digest`` joins Core's approval binding digest with the
    ticket, ``as_of_bar_close``, the invalidation price and the confidence band.
    The dispatch route recomputes it from a second read and refuses when any of
    those values has changed.
    """
    from .executor_view import ExecutorViewError, mcs_base_url, record_approval_evidence

    approval_id = str(payload.get("approval_id") or "").strip()
    binding_digest = str(payload.get("binding_digest") or "").strip()
    trace_id = str(payload.get("trace_id") or "").strip()
    ticket = payload.get("ticket")
    if not approval_id or not binding_digest or not trace_id or not isinstance(ticket, dict):
        raise HTTPException(
            status_code=422,
            detail={"code": "executor_view_evidence_required",
                    "detail": "approval_id, binding_digest, trace_id and ticket are required"},
        )
    symbol = str(payload.get("symbol") or ticket.get("symbol") or "").strip()
    timeframe = str(payload.get("timeframe") or "").strip() or "1h"
    try:
        return record_approval_evidence(
            approval_id=approval_id,
            binding_digest=binding_digest,
            trace_id=trace_id,
            symbol=symbol,
            timeframe=timeframe,
            ticket=ticket,
        )
    except ExecutorViewError as exc:
        logger.warning(
            "Cloud executor view refused code=%s trace_id=%s symbol=%s "
            "terminal_attached=false broker_calls=0",
            exc.code, trace_id, symbol,
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "detail": exc.detail,
                    "broker_calls": 0, "mcs_base_url": mcs_base_url()},
        ) from exc


@router.post("/governed/approval", dependencies=_CONTROL)
def governed_issue_approval(payload: dict[str, Any]) -> dict[str, Any]:
    """Retired: broker approvals are issued only by Niblit Core."""
    raise HTTPException(
        status_code=410,
        detail={"code": "approval_issuance_moved_to_core",
                "detail": "Use Core POST /api/trading/governed/approval; Cloud has no approval authority."},
    )
