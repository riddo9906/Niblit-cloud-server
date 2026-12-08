"""Skill Tree gap analyzer & governed enhancement proposal builder."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.chat_approval_gate import create_skill_or_file_approval_request

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_TRADING_BACKEND,
    PROTECTED_POSITION_ID,
)


def build_skill_tree_gap_report(
    task_id: str,
    model_name: str,
    installed_skills: List[str],
    available_tools: List[str],
    observed_gaps: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Identify skill/tool/capability gaps and stage governed proposals for approval."""
    staged_actions: List[Dict[str, str]] = []
    gap_items: List[Dict[str, str]] = []

    for gap in observed_gaps:
        target_path = gap.get("target_path", "")
        action_type = gap.get("action_type", "skill")
        gap_id = gap.get("gap_id", "gap-unspecified")
        rationale = gap.get("rationale", "Address documented capability or skill gap")
        gap_items.append(
            {
                "gap_id": gap_id,
                "action_type": action_type,
                "target_path": target_path,
                "rationale": rationale,
            }
        )
        if target_path:
            staged_actions.append(
                {
                    "action_type": action_type,
                    "path": target_path,
                    "rationale": rationale,
                }
            )

    approval_request = create_skill_or_file_approval_request(
        task_id=task_id,
        model_name=model_name,
        actions=staged_actions,
    )
    return {
        "task_id": task_id,
        "model_name": model_name,
        "installed_skills_count": len(installed_skills),
        "available_tools_count": len(available_tools),
        "gaps": gap_items,
        "approval_request": approval_request,
        "self_grant_permitted": False,
        "trading_backend_default": DEFAULT_TRADING_BACKEND,
        "protected_position_excluded": PROTECTED_POSITION_ID,
    }
