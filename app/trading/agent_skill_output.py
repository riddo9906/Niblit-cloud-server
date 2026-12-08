"""Structured output formatter for Niblit agent skills, GGUF audits, and doctor runs."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.mt5_governance import PROTECTED_POSITION_ID  # single governance source


def build_agent_skill_task_output(
    task_id: str,
    skill_name: str,
    findings: List[str],
    doctor_ok: bool,
) -> Dict[str, Any]:
    """Format structured GGUF, cognition, and BountyForge doctor output for agent skills."""
    return {
        "task_id": task_id,
        "skill_name": skill_name,
        "doctor_ok": bool(doctor_ok),
        "findings_count": len(findings),
        "findings": list(findings),
        "paper_default_enforced": True,
        "protected_position_excluded": PROTECTED_POSITION_ID,
    }
