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


@router.get("/market/state", dependencies=_READ)
def get_market_state(symbol: str | None = None) -> dict[str, Any]:
    from .market_intelligence import get_market_intelligence
    engine = get_market_intelligence()
    if symbol:
        state = engine.get_latest_state(symbol)
        if state is None:
            raise HTTPException(status_code=404, detail=f"No market state for {symbol}")
        return state.to_dict()
    return {s: st.to_dict() for s, st in engine.get_all_states().items()}


@router.get("/market/snapshot", dependencies=_READ)
def get_market_snapshot(symbol: str, timeframe: str = "1h") -> dict[str, Any]:
    from .market_adapter import get_market_data_adapter
    adapter = get_market_data_adapter()
    snapshot = adapter.get_snapshot(symbol, timeframe)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"No snapshot for {symbol}/{timeframe}")
    return {
        "symbol": snapshot.symbol,
        "timeframe": snapshot.timeframe,
        "candles": len(snapshot.candles),
        "latest_price": snapshot.latest_price,
        "spread": snapshot.bid_ask_spread,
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
    manifest_path = Path(
        r"D:\NiblitAIOS\integrations\freebuff\build-artifacts\repackaged-release\RELEASE-MANIFEST.json"
    )
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    return build_end_to_end_gate_readiness(
        external_token_present=bool(os.environ.get("NIBLIT_EXTERNAL_TOKEN")),
        release_manifest=manifest,
    )


@router.get("/governed/audit", dependencies=_READ)
def governed_audit_receipts(limit: int = 50) -> dict[str, Any]:
    """Return recent immutable governed-workflow audit receipts without secret material."""
    from .governed_workflows import PROTECTED_POSITION_ID, get_governed_workflow_engine

    entries = get_governed_workflow_engine().audit_log
    return {
        "excluded_position_id": PROTECTED_POSITION_ID,
        "count": len(entries),
        "receipts": entries[-max(1, int(limit)):],
    }


@router.post("/governed/preflight/screen", dependencies=_CONTROL)
def governed_preflight_screen(payload: dict[str, Any]) -> dict[str, Any]:
    """Screen candidate symbols against broker min-lot and free-margin bounds without dispatching."""
    from .mt5_official_order_control import PROTECTED_POSITION_ID, screen_affordable_symbols

    symbols = [str(s) for s in (payload.get("symbols") or ["ETHUSDm", "BTCUSDm"])]
    side = str(payload.get("side") or "buy")
    volume = float(payload.get("volume", 0.01))
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError:
        return {
            "backend_default": "paper",
            "dispatched": False,
            "excluded_position_id": PROTECTED_POSITION_ID,
            "error": "MetaTrader5_not_installed",
            "affordable_symbols": [],
            "rejected_symbols": [],
        }

    if not mt5.initialize():
        return {
            "backend_default": "paper",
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
    """Dispatch a single-use, expiring, precheck-validated demo/live order through GovernedWorkflowEngine."""
    from .governed_workflows import get_governed_workflow_engine

    engine = get_governed_workflow_engine()
    actor = str(payload.get("actor") or "operator")
    environment = str(payload.get("environment") or "paper")
    approval_id = payload.get("approval_id")
    order_request = dict(payload.get("order_request") or {})

    def _precheck(req: dict[str, Any]) -> bool:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError:
            return False
        if not mt5.initialize():
            return False
        try:
            chk = mt5.order_check(req)
            return chk is not None and int(getattr(chk, "retcode", -1)) == 0
        finally:
            mt5.shutdown()

    def _dispatch(req: dict[str, Any]) -> dict[str, Any]:
        import MetaTrader5 as mt5  # type: ignore

        if not mt5.initialize():
            return {"ok": False, "error": mt5.last_error()}
        try:
            res = mt5.order_send(req)
            return res._asdict() if hasattr(res, "_asdict") else {"raw": str(res)}
        finally:
            mt5.shutdown()

    def _reconcile(corr_id: str) -> dict[str, Any]:
        return {"executed": False, "status": "reconciliation_required", "correlation_id": corr_id}

    return engine.execute_order_dispatch(
        actor=actor,
        environment=environment,
        approval_id=str(approval_id) if approval_id else None,
        order_request=order_request,
        precheck_fn=_precheck,
        dispatch_fn=_dispatch,
        reconcile_fn=_reconcile,
    )


@router.post("/governed/intraday/cycle", dependencies=_CONTROL)
def governed_intraday_cognition_cycle(payload: dict[str, Any]) -> dict[str, Any]:
    """Run full intraday pattern/GGUF cognition, 3h session evaluation, and governed preflight/dispatch."""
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


@router.get("/governed/edge-readiness", dependencies=_READ)
def governed_edge_and_tunnel_readiness() -> dict[str, Any]:
    """Return local edge listener health, staged Quick Tunnel URL, and restart-plan readiness."""
    from .governed_workflows import build_edge_and_tunnel_readiness

    return build_edge_and_tunnel_readiness()
