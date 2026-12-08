"""Unit tests for approval_gate_manifest and remaining external/approval gates."""

from __future__ import annotations

from app.trading.approval_gate_manifest import (
    build_prerequisite_gate_manifest,
    evaluate_order_authorization_gate,
    evaluate_ui_launch_and_capture_gate,
)


def test_default_gate_manifest_locks_all_three_gates(monkeypatch) -> None:
    monkeypatch.delenv("NIBLIT_UI_EXE", raising=False)
    manifest = build_prerequisite_gate_manifest()
    assert manifest["backend_default"] == "paper"
    assert manifest["dispatched"] is False
    assert manifest["excluded_position_id"] == "622748453"
    assert manifest["all_gates_satisfied"] is False

    restart_gate = manifest["gates"]["external_token_and_service_restart"]
    assert restart_gate["satisfied"] is False
    assert restart_gate["token_provisioned"] is False
    assert restart_gate["restart_approved"] is False
    assert restart_gate["target_pids"] == [4820, 7636]

    order_gate = manifest["gates"]["niblit_core_order_authorization"]
    assert order_gate["satisfied"] is False
    assert order_gate["allow_order_send"] is False
    assert order_gate["excluded_position_id"] == "622748453"

    ui_gate = manifest["gates"]["ui_launch_and_screenshot_approval"]
    assert ui_gate["satisfied"] is False
    assert ui_gate["ui_exe_configured"] is False
    assert "ui_exe_path" not in ui_gate


def test_ui_gate_reads_the_executable_path_from_configuration(monkeypatch) -> None:
    """The gate reports a configured path and never invents a host build path."""
    monkeypatch.setenv("NIBLIT_UI_EXE", r"C:\builds\niblit-ui.exe")
    ui_gate = evaluate_ui_launch_and_capture_gate()
    assert ui_gate["ui_exe_configured"] is True
    assert ui_gate["ui_exe_path"] == r"C:\builds\niblit-ui.exe"

    manifest = build_prerequisite_gate_manifest()
    reported = manifest["gates"]["ui_launch_and_screenshot_approval"]
    assert reported["ui_exe_configured"] is True
    assert reported["ui_exe_path"] == r"C:\builds\niblit-ui.exe"

    monkeypatch.delenv("NIBLIT_UI_EXE", raising=False)
    explicit = evaluate_ui_launch_and_capture_gate(ui_exe_path=r"E:\explicit\niblit-ui.exe")
    assert explicit["ui_exe_configured"] is True
    assert explicit["ui_exe_path"] == r"E:\explicit\niblit-ui.exe"


def test_partial_and_full_gate_manifest_flags() -> None:
    partial = build_prerequisite_gate_manifest(
        external_token_provisioned=True,
        service_restart_approved=False,
        niblit_core_order_authorized=True,
        ui_launch_approved=False,
    )
    assert partial["gates"]["external_token_and_service_restart"]["satisfied"] is False
    assert partial["gates"]["niblit_core_order_authorization"]["satisfied"] is True
    assert partial["gates"]["ui_launch_and_screenshot_approval"]["satisfied"] is False
    assert partial["all_gates_satisfied"] is False
    assert partial["dispatched"] is False

    complete = build_prerequisite_gate_manifest(
        external_token_provisioned=True,
        service_restart_approved=True,
        niblit_core_order_authorized=True,
        ui_launch_approved=True,
    )
    assert complete["all_gates_satisfied"] is True
    assert complete["backend_default"] == "paper"
    assert complete["dispatched"] is False


def test_order_and_ui_gate_helpers_respect_guardrails() -> None:
    blocked_order = evaluate_order_authorization_gate(
        niblit_core_order_authorized=True,
        order_check_passed=True,
        candidate_position_id="622748453",
    )
    assert blocked_order["protected_position_skipped"] is True
    assert blocked_order["ready_for_order_send"] is False
    assert blocked_order["dispatched"] is False
    assert blocked_order["backend_default"] == "paper"

    ready_order = evaluate_order_authorization_gate(
        niblit_core_order_authorized=True,
        order_check_passed=True,
        candidate_position_id="999001",
    )
    assert ready_order["protected_position_skipped"] is False
    assert ready_order["ready_for_order_send"] is True
    assert ready_order["dispatched"] is False

    ui_state = evaluate_ui_launch_and_capture_gate(
        ui_launch_approved=False,
        screenshot_approved=False,
        running_pid=10636,
    )
    assert ui_state["already_running"] is True
    assert ui_state["running_pid"] == 10636
    assert ui_state["satisfied"] is False
    assert ui_state["dispatched"] is False
    assert ui_state["backend_default"] == "paper"
    # No executable is configured in this test, so no host path is reported.
    assert ui_state["ui_exe_configured"] is False
    assert "ui_exe_path" not in ui_state
