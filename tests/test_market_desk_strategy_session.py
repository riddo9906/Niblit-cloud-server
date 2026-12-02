"""Unit tests for editable session controls, chart strategy markers, and intraday review."""

from __future__ import annotations

from app.trading.market_desk_strategy_session import (
    EditableSessionConfig,
    generate_marked_chart_strategy,
    run_intraday_session_review,
    update_session_config,
)
from app.trading.session_3h_adaptive_controller import ThreeHourSessionState


def test_update_session_config_clamps_and_updates_parameters() -> None:
    base = EditableSessionConfig()
    assert base.duration_minutes == 180
    assert base.lot_size == 0.01
    assert base.max_total_trades == 3
    assert base.max_simultaneous_trades == 2
    assert base.max_active_symbols == 2
    assert base.active_symbols == ["ETHUSDm", "BTCUSDm"]

    updated = update_session_config(
        base,
        duration_minutes=240,
        lot_size=0.02,
        max_total_trades=4,
        max_simultaneous_trades=2,
        max_active_symbols=2,
        active_symbols=["ETHUSDm", "BTCUSDm", "XAUUSDm"],
        early_cut_threshold_usd=-0.50,
    )
    assert updated.duration_minutes == 240
    assert updated.lot_size == 0.02
    assert updated.max_total_trades == 4
    assert updated.active_symbols == ["ETHUSDm", "BTCUSDm"]
    assert updated.early_cut_threshold_usd == -0.50


def test_generate_marked_chart_strategy_and_intraday_review() -> None:
    cfg = EditableSessionConfig()
    candles = [
        {"close": 2990.0},
        {"close": 3005.0},
        {"close": 3020.0},
        {"close": 3035.0},
        {"close": 3050.0},
    ]
    strategy = generate_marked_chart_strategy("ETHUSDm", "M15", candles, cfg)
    assert strategy["signal"] == "BUY"
    assert strategy["backend_default"] == "paper"
    assert strategy["dispatched"] is False
    roles = [m["role"] for m in strategy["chart_markers"]]
    assert roles == [
        "PATTERN_PIVOT_LOW",
        "PATTERN_PIVOT_HIGH",
        "ENTRY_SIGNAL",
        "EARLY_LOSS_CUT",
        "STOP_LOSS",
        "TAKE_PROFIT",
    ]

    state = ThreeHourSessionState(opened_trades_count=1)
    review = run_intraday_session_review(
        config=cfg,
        session_state=state,
        open_positions=[
            {"ticket": "622748453", "symbol": "XAUUSD", "floating_pnl_usd": -12.0},
            {"ticket": "771001", "symbol": "ETHUSDm", "floating_pnl_usd": -0.45},
        ],
        pattern_adverse_shift=True,
        regime_confidence=0.40,
    )
    assert review["dispatched"] is False
    assert review["excluded_position_id"] == "622748453"
    assert review["early_cuts_triggered"] == 1
    assert [a["action"] for a in review["position_actions"]] == [
        "SKIP_PROTECTED",
        "CLOSE_EARLY_MINIMIZE_LOSS",
    ]
