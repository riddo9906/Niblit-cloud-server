"""Read-only structural debug diagnostic aggregator for GGUF and BountyForge doctor."""

from __future__ import annotations

from typing import Any, Dict, List

from app.trading.bountyforge_doctor_bridge import build_bountyforge_doctor_command, summarize_doctor_probe
from app.trading.gguf_capability_ops import build_gguf_agent_capability_manifest, compute_gguf_body_floor


def build_structural_debug_snapshot(
    gguf_files: List[str],
    tensor_count: int = 10,
    metadata_field_count: int = 5,
    probe_exit_code: int = 0,
    probe_stdout: str = "",
    probe_stderr: str = "",
) -> Dict[str, Any]:
    """Assemble read-only structural debug metadata for GGUF floors, capabilities, and bfg doctor."""
    return {
        "gguf_body_floor_bytes": compute_gguf_body_floor(tensor_count, metadata_field_count),
        "gguf_manifest": build_gguf_agent_capability_manifest(gguf_files),
        "doctor_command": build_bountyforge_doctor_command(),
        "doctor_summary": summarize_doctor_probe(probe_exit_code, probe_stdout, probe_stderr),
    }
