"""Unit tests for Market Desk chart marker overlay and intraday review summary."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from app.trading.market_desk_strategy_session import (
    EditableSessionConfig,
    generate_marked_chart_strategy,
    run_intraday_session_review,
    update_session_config,
)
from app.trading.session_3h_adaptive_controller import ThreeHourSessionState


def test_chart_strategy_overlay_and_market_desk_state_via_node() -> None:
    cfg = update_session_config(EditableSessionConfig(), duration_minutes=180, lot_size=0.01)
    candles = [
        {"close": 2980.0},
        {"close": 2995.0},
        {"close": 3010.0},
        {"close": 3025.0},
        {"close": 3040.0},
    ]
    strategy = generate_marked_chart_strategy("ETHUSDm", "M15", candles, cfg)
    review = run_intraday_session_review(
        config=cfg,
        session_state=ThreeHourSessionState(opened_trades_count=1),
        open_positions=[
            {"ticket": "622748453", "symbol": "XAUUSD", "floating_pnl_usd": -10.0},
            {"ticket": "880101", "symbol": "ETHUSDm", "floating_pnl_usd": -0.40},
        ],
        pattern_adverse_shift=True,
        regime_confidence=0.45,
    )
    ui_dir = Path(r"D:\NiblitAIOS\repositories\niblit-ui\src\market-desk")
    script = (
        f"import {{ buildMarketDeskState }} from {json.dumps((ui_dir / 'marketDeskControls.js').as_uri())}; "
        f"import {{ formatChartStrategyOverlay, buildIntradayReviewSummary }} from {json.dumps((ui_dir / 'chartStrategyMarkers.js').as_uri())}; "
        f"const strategy = {json.dumps(strategy)}; "
        f"const review = {json.dumps(review)}; "
        "const overlay = formatChartStrategyOverlay(strategy); "
        "const summary = buildIntradayReviewSummary(review); "
        "const state = buildMarketDeskState({ strategyOverlay: strategy, intradayReview: review }); "
        "console.log(JSON.stringify({ overlay, summary, state }));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    roles = [m["role"] for m in payload["overlay"]["markers"]]
    assert roles == [
        "PATTERN_PIVOT_LOW",
        "PATTERN_PIVOT_HIGH",
        "ENTRY_SIGNAL",
        "EARLY_LOSS_CUT",
        "STOP_LOSS",
        "TAKE_PROFIT",
    ]
    assert payload["overlay"]["backendDefault"] == "paper"
    assert payload["overlay"]["dispatched"] is False
    assert payload["overlay"]["protectedPositionExcluded"] == "622748453"
    assert payload["summary"]["trackedActionsCount"] == 1
    assert payload["summary"]["earlyCutsTriggered"] == 1
    assert payload["state"]["dispatched"] is False
    assert payload["state"]["protectedPositionExcluded"] == "622748453"
