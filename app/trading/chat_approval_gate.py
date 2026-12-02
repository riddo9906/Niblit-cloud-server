"""Governed approval request builder for create/write/edit/skill actions."""

from __future__ import annotations

from typing import Any, Dict, List


def create_skill_or_file_approval_request(
    task_id: str,
    model_name: str,
    actions: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Package create/write/edit/skill operations for explicit operator approval before execution."""
    valid_kinds = {"create", "write", "edit", "skill"}
    staged = [
        {
            "action_type": str(item.get("action_type", "")),
            "path": str(item.get("path", "")),
            "rationale": str(item.get("rationale", "")),
        }
        for item in actions
        if item.get("action_type") in valid_kinds and item.get("path")
    ]
    return {
        "task_id": task_id,
        "model_name": model_name,
        "approval_required": True,
        "status": "awaiting_operator_approval",
        "staged_actions": staged,
    }
