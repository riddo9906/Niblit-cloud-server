"""Consolidated unit tests for Cloud structural diagnostics, GGUF, MT5, Skill Tree, and Dev Mode."""

from __future__ import annotations

from types import SimpleNamespace

from app.trading.adaptive_gguf_engine import (
    MicroLotPolicy,
    build_bidirectional_cognition_cycle,
    compute_gguf_body_floor,
    recommend_adaptive_lot,
)
from app.trading.cloud_structural_diagnostics import build_cloud_structural_diagnostic_report
from app.trading.developer_mode_config import build_developer_mode_profile
from app.trading.mt5_live_projection import (
    build_mt5_account_snapshot,
    build_mt5_order_preflight_plan,
    sanitize_mt5_positions,
)
from app.trading.mt5_official_order_control import (
    build_mt5_market_request,
    gated_order_check_and_send,
)
from app.trading.skill_tree_engine import build_skill_tree_gap_report


def test_cloud_structural_diagnostic_report():
    report = build_cloud_structural_diagnostic_report(
        task_id="diag-1",
        model_name="Qwen3-8B-Q4_K_M.gguf",
        tensor_count=10,
        metadata_field_count=5,
        file_size_bytes=1024,
        doctor_checks=[{"status": "PASS"}, {"status": "WARN"}],
    )
    assert report["gguf"]["body_floor_bytes"] == 329
    assert report["gguf"]["header_and_floor_ok"] is True
    assert report["doctor"] == {"pass": 1, "warn": 1, "fail": 0, "mutations_allowed": False}
    assert report["skill_output"]["doctor_ok"] is True
    assert report["trading_backend_default"] == "paper"
    assert report["excluded_position_id"] == "622748453"


def test_adaptive_gguf_micro_lot_and_cycle():
    assert compute_gguf_body_floor(10, 5) == 329
    policy = MicroLotPolicy(account_balance_usd=10.14)
    assert recommend_adaptive_lot(policy, closed_trades=5, win_rate=0.60, regime_confidence=0.80) == 0.01
    assert recommend_adaptive_lot(policy, closed_trades=25, win_rate=0.60, regime_confidence=0.80) == 0.02
    cycle = build_bidirectional_cognition_cycle(
        symbol="ETHUSDm",
        patterns_detected=[{"name": "bos"}],
        gguf_model="Qwen3-8B-Q4_K_M.gguf",
        tensor_count=10,
        metadata_field_count=5,
        file_size_bytes=1024,
        performance_stats={"balance_usd": 10.14, "closed_trades": 5, "win_rate": 0.60, "regime_confidence": 0.80},
    )
    assert cycle["backend_mode"] == "paper"
    assert cycle["dispatched"] is False
    assert cycle["excluded_position_id"] == "622748453"
    assert cycle["engine_to_gguf"]["max_steps_per_call"] == 16


def test_mt5_sanitization_and_gated_order_control():
    raw_positions = [
        {"ticket": "622748453", "symbol": "XAUUSD", "side": "buy", "volume": 0.1},
        {"ticket": "900001", "symbol": "ETHUSDm", "side": "buy", "volume": 0.01},
    ]
    rows = sanitize_mt5_positions(raw_positions)
    assert [r["ticket"] for r in rows] == ["900001"]
    snap = build_mt5_account_snapshot(True, "invalid", "USD", 10.14, 10.14, 9.50, 100, raw_positions)
    assert snap["backend_mode"] == "paper"
    assert snap["excluded_position_id"] == "622748453"
    assert len(snap["positions"]) == 1

    mt5 = SimpleNamespace(
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        TRADE_ACTION_DEAL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_IOC=1,
        symbol_info_tick=lambda s: SimpleNamespace(ask=3100.5, bid=3100.1),
        symbol_info=lambda s: SimpleNamespace(point=0.01),
        order_check=lambda r: SimpleNamespace(retcode=0, margin=1.5),
        order_send=lambda r: SimpleNamespace(retcode=10009),
    )
    req = build_mt5_market_request(mt5, "ETHUSDm", "buy", 0.01, sl_points=100, tp_points=200)
    res = gated_order_check_and_send(mt5, req, core_approved=False, execute_send=True)
    assert res["dispatched"] is False
    assert res["blocked_reason"] == "core_approval_and_lease_required"
    assert "order_check" not in res
    assert res["excluded_position_id"] == "622748453"
    preflight = build_mt5_order_preflight_plan("ETHUSDm", "buy", 0.01, "demo", False, True, raw_positions)
    assert preflight["dispatched"] is False
    assert preflight["requires_core_approval"] is True


def test_skill_tree_and_developer_mode():
    gap_report = build_skill_tree_gap_report(
        task_id="st-1",
        model_name="Qwen3-8B-Q4_K_M.gguf",
        installed_skills=["mt5-account-and-market-reader"],
        available_tools=["niblit_system_status"],
        observed_gaps=[
            {
                "gap_id": "gap-1",
                "action_type": "skill",
                "target_path": "D:/BountyForge/.agents/skills/skill-tree/SKILL.md",
                "rationale": "Stage skill tree gap check",
            }
        ],
    )
    assert gap_report["self_grant_permitted"] is False
    assert gap_report["approval_request"]["status"] == "awaiting_operator_approval"
    assert gap_report["protected_position_excluded"] == "622748453"

    dev = build_developer_mode_profile(max_steps=99, base_lot=0.01)
    assert dev["max_steps_per_call"] == 16
    assert dev["trading_backend"] == "paper"
    assert dev["auth_configuration"]["stores_plaintext_secrets"] is False
    assert dev["excluded_position_id"] == "622748453"


def test_master_release_readiness():
    from app.trading.master_release_readiness import build_master_release_readiness

    summary = build_master_release_readiness(
        release_tag="phase6-r2",
        model_name="Qwen3-8B-Q4_K_M.gguf",
        tensor_count=10,
        metadata_field_count=5,
        file_size_bytes=1024,
        doctor_checks=[{"status": "PASS"}, {"status": "WARN"}],
        parity_roots_matched=3,
        total_parity_roots=3,
    )
    assert summary["release_tag"] == "phase6-r2"
    assert summary["trading_backend_default"] == "paper"
    assert summary["dispatched_default"] is False
    assert summary["excluded_position_id"] == "622748453"
    assert summary["skill_mirror_parity"] == "3/3"
    assert summary["diagnostics"]["gguf"]["header_and_floor_ok"] is True
    assert len(summary["gated_prerequisites"]) == 3


def test_live_trading_test_harness():
    from app.trading.live_trading_test_harness import run_guarded_live_test_preflight

    mt5 = SimpleNamespace(
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        TRADE_ACTION_DEAL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_IOC=1,
        symbol_info_tick=lambda s: SimpleNamespace(ask=3100.5, bid=3100.1),
        symbol_info=lambda s: SimpleNamespace(point=0.01),
        order_check=lambda r: SimpleNamespace(retcode=0, margin=1.5),
        order_send=lambda r: SimpleNamespace(retcode=10009),
    )
    out = run_guarded_live_test_preflight(
        mt5_module=mt5,
        symbol="ETHUSDm",
        side="buy",
        balance_usd=10.14,
        closed_trades=0,
        win_rate=0.0,
        regime_confidence=0.50,
        core_approved=False,
        execute_live_send=True,
        active_tickets=["622748453", "900001"],
    )
    assert out["recommended_lot"] == 0.01
    assert out["non_protected_tickets"] == ["900001"]
    assert out["excluded_position_id"] == "622748453"
    assert out["default_backend_mode"] == "paper"
    assert out["preflight_and_gate"]["dispatched"] is False
    # order_check is a read-only preflight, so it runs without a Core grant.
    assert out["preflight_and_gate"]["preflight"] is True
    assert out["preflight_and_gate"]["order_check"]["retcode"] == 0
    # The send gate is separate and refuses without the grant.
    assert out["preflight_and_gate"]["gate"]["blocked_reason"] == "core_approval_and_lease_required"


def test_session_3h_adaptive_controller():
    from app.trading.session_3h_adaptive_controller import (
        ThreeHourSessionState,
        can_open_session_trade,
        evaluate_adaptive_loss_cut,
        evaluate_session_cycle,
    )

    state = ThreeHourSessionState(
        opened_trades_count=1,
        open_positions=[
            {"ticket": "622748453", "symbol": "XAUUSDm", "profit": 2.50},
            {"ticket": "910001", "symbol": "ETHUSDm", "profit": -0.40},
        ],
    )
    assert state.backend == "paper"
    assert state.lot_size == 0.01

    eth_gate = can_open_session_trade(state, "ETHUSDm")
    assert eth_gate["permitted"] is True
    assert eth_gate["active_open_trades"] == 1
    assert eth_gate["volume_lots"] == 0.01
    assert eth_gate["dispatched"] is False
    assert eth_gate["requires_core_approval"] is True
    assert eth_gate["excluded_position_id"] == "622748453"

    blocked_symbol = can_open_session_trade(state, "XAUUSDm")
    assert blocked_symbol["permitted"] is False

    state_full_concurrent = ThreeHourSessionState(
        opened_trades_count=2,
        open_positions=[
            {"ticket": "910001", "symbol": "ETHUSDm", "profit": 0.10},
            {"ticket": "910002", "symbol": "BTCUSDm", "profit": -0.10},
        ],
    )
    assert can_open_session_trade(state_full_concurrent, "BTCUSD")["permitted"] is False

    state_max_total = ThreeHourSessionState(opened_trades_count=3, open_positions=[])
    assert can_open_session_trade(state_max_total, "ETHUSD")["permitted"] is False

    skip_protected = evaluate_adaptive_loss_cut(
        {"ticket": "622748453", "symbol": "XAUUSDm"},
        current_pnl_usd=-5.0,
        pattern_adverse_shift=True,
        regime_confidence=0.2,
    )
    assert skip_protected["action"] == "SKIP_PROTECTED"

    cut_early = evaluate_adaptive_loss_cut(
        {"ticket": "910001", "symbol": "ETHUSDm"},
        current_pnl_usd=-0.40,
        pattern_adverse_shift=True,
        regime_confidence=0.45,
    )
    assert cut_early["action"] == "CLOSE_EARLY_MINIMIZE_LOSS"
    assert cut_early["dispatched"] is False
    assert cut_early["requires_core_approval"] is True

    hold_tight = evaluate_adaptive_loss_cut(
        {"ticket": "910002", "symbol": "BTCUSDm"},
        current_pnl_usd=-0.10,
        pattern_adverse_shift=False,
        regime_confidence=0.60,
    )
    assert hold_tight["action"] == "HOLD_OR_TIGHTEN_SL"
    assert hold_tight["tighten_sl_recommended"] is True
    assert hold_tight["dispatched"] is False

    cycle = evaluate_session_cycle(
        state,
        "BTCUSDm",
        {"pattern_adverse_shift": True, "regime_confidence": 0.42},
    )
    assert cycle["backend"] == "paper"
    assert cycle["dispatched"] is False
    assert cycle["entry_gate"]["permitted"] is True
    assert [d["action"] for d in cycle["loss_cut_decisions"]] == [
        "SKIP_PROTECTED",
        "CLOSE_EARLY_MINIMIZE_LOSS",
    ]


def test_official_volume_and_margin_preflight_guard():
    from app.trading.mt5_official_order_control import (
        gated_order_check_and_send,
        screen_affordable_symbols,
        validate_symbol_volume_and_margin,
    )

    sym_specs = {
        "ETHUSDm": SimpleNamespace(point=0.01, volume_min=0.10, volume_max=100.0, volume_step=0.01),
        "BTCUSDm": SimpleNamespace(point=0.01, volume_min=0.01, volume_max=100.0, volume_step=0.01),
        "EURUSDm": SimpleNamespace(point=0.00001, volume_min=0.01, volume_max=100.0, volume_step=0.01),
    }
    ticks = {
        "ETHUSDm": SimpleNamespace(ask=1669.91, bid=1668.91),
        "BTCUSDm": SimpleNamespace(ask=59876.51, bid=59870.11),
        "EURUSDm": SimpleNamespace(ask=1.0550, bid=1.0548),
    }

    def _order_check(req):
        sym = req["symbol"]
        if sym == "BTCUSDm":
            return SimpleNamespace(retcode=10019, margin=299.38, margin_free=-289.24)
        if sym == "ETHUSDm":
            return SimpleNamespace(retcode=10019, margin=83.50, margin_free=-73.36)
        return SimpleNamespace(retcode=0, margin=0.55, margin_free=9.59)

    mt5 = SimpleNamespace(
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        TRADE_ACTION_DEAL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_IOC=1,
        account_info=lambda: SimpleNamespace(margin_free=10.14),
        symbol_info=lambda s: sym_specs.get(s),
        symbol_info_tick=lambda s: ticks.get(s),
        order_check=_order_check,
        order_send=lambda r: SimpleNamespace(retcode=10009),
    )

    # 1. ETHUSDm at 0.01 lot caught before order_check as INVALID_VOLUME_BELOW_MIN
    eth_min = validate_symbol_volume_and_margin(mt5, "ETHUSDm", "buy", volume=0.01)
    assert eth_min["ok"] is False
    assert eth_min["reason"] == "INVALID_VOLUME_BELOW_MIN"
    assert eth_min["dispatched"] is False

    # 2. BTCUSDm at 0.01 lot caught as INSUFFICIENT_FREE_MARGIN (retcode 10019)
    btc = validate_symbol_volume_and_margin(mt5, "BTCUSDm", "buy", volume=0.01)
    assert btc["ok"] is False
    assert btc["reason"] == "INSUFFICIENT_FREE_MARGIN"
    assert btc["dispatched"] is False

    # 3. gated_order_check_and_send blocks dispatch when order_check retcode != 0 even if approved
    blocked_send = gated_order_check_and_send(
        mt5,
        {"symbol": "BTCUSDm", "volume": 0.01},
        core_approved=True,
        execute_send=True,
    )
    assert blocked_send["dispatched"] is False
    assert blocked_send["blocked_reason"] == "core_approval_and_lease_required"
    assert "order_check" not in blocked_send

    # 4. Screen symbols: EURUSDm passes preflight while ETHUSDm & BTCUSDm are rejected
    screened = screen_affordable_symbols(mt5, ["ETHUSDm", "BTCUSDm", "EURUSDm"], requested_volume=0.01)
    assert screened["backend_default"] == "paper"
    assert screened["dispatched"] is False
    assert screened["excluded_position_id"] == "622748453"
    assert [x["symbol"] for x in screened["affordable_symbols"]] == ["EURUSDm"]
    assert [x["symbol"] for x in screened["rejected_symbols"]] == ["ETHUSDm", "BTCUSDm"]


def test_sltp_close_builders_gguf_fallback_and_boot_reconcile(tmp_path):
    import pytest
    from app.trading.mt5_official_order_control import (
        build_mt5_close_position_request,
        build_mt5_sltp_modify_request,
    )
    from app.trading.intraday_cognition_engine import query_local_gguf_team_advisor
    from app.trading.session_3h_adaptive_controller import (
        ThreeHourSessionState,
        auto_reconcile_on_boot_if_present,
        save_session_state,
    )

    mt5 = SimpleNamespace(
        TRADE_ACTION_SLTP=6,
        TRADE_ACTION_DEAL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_IOC=1,
        symbol_info_tick=lambda s: SimpleNamespace(bid=1668.91, ask=1669.91),
    )

    with pytest.raises(ValueError):
        build_mt5_sltp_modify_request(mt5, "XAUUSDm", "622748453", sl=2500.0)
    with pytest.raises(ValueError):
        build_mt5_close_position_request(mt5, "XAUUSDm", "622748453", 0, 0.01)

    sltp = build_mt5_sltp_modify_request(mt5, "ETHUSDm", 910001, sl=1665.0, tp=1690.0)
    assert sltp["action"] == 6
    assert sltp["position"] == 910001
    assert sltp["sl"] == 1665.0

    close_req = build_mt5_close_position_request(mt5, "ETHUSDm", 910001, 0, 0.01)
    assert close_req["action"] == 1
    assert close_req["type"] == 1
    assert close_req["position"] == 910001
    assert close_req["price"] == 1668.91

    gguf_res = query_local_gguf_team_advisor(
        {"symbol": "ETHUSDm", "consensus": "HOLD", "signals": []},
        endpoint_url="http://127.0.0.1:59999/v1/chat/completions",
        timeout_seconds=0.2,
        fallback_endpoint_url="http://127.0.0.1:59998/v1/chat/completions",
        fallback_timeout_seconds=0.2,
    )
    assert gguf_res["advisory_only"] is True
    assert gguf_res["verdict"] == "HOLD"
    assert gguf_res["source"] == "deterministic_gguf_fallback"

    state_file = str(tmp_path / "boot_state.json")
    assert auto_reconcile_on_boot_if_present(state_path=state_file) is None
    save_session_state(ThreeHourSessionState(duration_minutes=90), state_path=state_file)
    boot = auto_reconcile_on_boot_if_present(state_path=state_file)
    assert boot is not None
    assert boot["reconcile_reason"] == "boot"
    assert boot["duration_minutes"] == 90
    assert boot["excluded_position_id"] == "622748453"
