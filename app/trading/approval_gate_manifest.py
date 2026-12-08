"""Structured gate manifest for external and operator-approved prerequisites."""

from __future__ import annotations

import os
from typing import Any, Dict

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
    UI_EXE_ENV,
)


def evaluate_order_authorization_gate(
    *,
    niblit_core_order_authorized: bool = False,
    order_check_passed: bool = True,
    candidate_position_id: str | None = None,
) -> Dict[str, Any]:
    """Evaluate order authorization without mutating backend_default='paper' or dispatched=False."""
    pos_str = str(candidate_position_id) if candidate_position_id is not None else ""
    protected_hit = pos_str == PROTECTED_POSITION_ID
    ready_for_order_send = bool(
        niblit_core_order_authorized and order_check_passed and not protected_hit
    )
    return {
        "gate": "niblit_core_order_authorization",
        "satisfied": bool(niblit_core_order_authorized),
        "allow_order_send": bool(niblit_core_order_authorized),
        "order_check_passed": bool(order_check_passed),
        "protected_position_skipped": protected_hit,
        "ready_for_order_send": ready_for_order_send,
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
    }


def evaluate_ui_launch_and_capture_gate(
    *,
    ui_launch_approved: bool = False,
    screenshot_approved: bool = False,
    running_pid: int | None = None,
    ui_exe_path: str | None = None,
) -> Dict[str, Any]:
    """Evaluate UI launch/screenshot gate state without assuming a host layout.

    The executable path is configuration (``NIBLIT_UI_EXE``), never a baked-in
    build directory, so every machine gets the same answer. When no path is
    configured the field is omitted and ``ui_exe_configured`` is False.
    """
    active_pid = int(running_pid) if running_pid is not None else None
    configured_ui_exe = (
        str(ui_exe_path).strip()
        if ui_exe_path is not None
        else (os.environ.get(UI_EXE_ENV) or "").strip()
    )
    gate: Dict[str, Any] = {
        "gate": "ui_launch_and_screenshot_approval",
        "satisfied": bool(ui_launch_approved or screenshot_approved),
        "ui_launch_approved": bool(ui_launch_approved),
        "screenshot_approved": bool(screenshot_approved),
        "already_running": active_pid is not None,
        "running_pid": active_pid,
        "ui_exe_configured": bool(configured_ui_exe),
    }
    if configured_ui_exe:
        gate["ui_exe_path"] = configured_ui_exe
    gate["backend_default"] = "paper"
    gate["dispatched"] = False
    gate["excluded_position_id"] = PROTECTED_POSITION_ID
    return gate


def build_prerequisite_gate_manifest(
    external_token_provisioned: bool = False,
    service_restart_approved: bool = False,
    niblit_core_order_authorized: bool = False,
    ui_launch_approved: bool = False,
    *,
    screenshot_approved: bool = False,
    running_ui_pid: int | None = None,
    order_check_passed: bool = True,
    ui_exe_path: str | None = None,
) -> Dict[str, Any]:
    """Return structured status for all three remaining external and approval-gated prerequisites."""
    order_gate = evaluate_order_authorization_gate(
        niblit_core_order_authorized=niblit_core_order_authorized,
        order_check_passed=order_check_passed,
    )
    ui_gate = evaluate_ui_launch_and_capture_gate(
        ui_launch_approved=ui_launch_approved,
        screenshot_approved=screenshot_approved,
        running_pid=running_ui_pid,
        ui_exe_path=ui_exe_path,
    )
    gates = {
        "external_token_and_service_restart": {
            "satisfied": bool(external_token_provisioned and service_restart_approved),
            "token_provisioned": bool(external_token_provisioned),
            "restart_approved": bool(service_restart_approved),
            "target_pids": [4820, 7636],
        },
        "niblit_core_order_authorization": {
            "satisfied": order_gate["satisfied"],
            "allow_order_send": order_gate["allow_order_send"],
            "order_check_passed": order_gate["order_check_passed"],
            "ready_for_order_send": order_gate["ready_for_order_send"],
            "excluded_position_id": PROTECTED_POSITION_ID,
        },
        "ui_launch_and_screenshot_approval": {
            "satisfied": ui_gate["satisfied"],
            "ui_launch_approved": ui_gate["ui_launch_approved"],
            "screenshot_approved": ui_gate["screenshot_approved"],
            "already_running": ui_gate["already_running"],
            "running_pid": ui_gate["running_pid"],
            "ui_exe_configured": ui_gate["ui_exe_configured"],
            **({"ui_exe_path": ui_gate["ui_exe_path"]} if "ui_exe_path" in ui_gate else {}),
        },
    }
    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "gates": gates,
        "all_gates_satisfied": all(item["satisfied"] for item in gates.values()),
    }
