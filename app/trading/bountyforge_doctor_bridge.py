"""Read-only BountyForge doctor command builder and structural debug helper."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any, Dict, List

from app.trading.mt5_governance import DEFAULT_TRADING_BACKEND


def build_bountyforge_doctor_command(
    bfg_script: str = r"D:\BountyForge\bountyforge-0.2.0-windows\bin\bfg.js",
    models_dir: str = r"D:\models",
) -> List[str]:
    """Build a non-mutating BountyForge doctor command with workflow mutations disabled."""
    node_bin = shutil.which("node") or "node"
    return [node_bin, bfg_script, "doctor", "--models-dir", models_dir]


def summarize_doctor_probe(exit_code: int, stdout: str, stderr: str) -> Dict[str, Any]:
    """Normalize structural doctor probe output without exposing secrets or mutating state."""
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    errors = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    return {
        "ok": exit_code == 0,
        "exit_code": int(exit_code),
        "checks_observed": len(lines),
        "sample_lines": lines[:12],
        "stderr_lines": errors[:8],
    }


def run_bountyforge_doctor_readonly(timeout_sec: int = 15) -> Dict[str, Any]:
    """Execute read-only BountyForge doctor diagnostic with mutations disabled."""
    cmd = build_bountyforge_doctor_command()
    env = {
        **dict(os.environ),
        "BOUNTYFORGE_ALLOW_WORKFLOW_MUTATIONS": "0",
        "MODELS_DIR": r"D:\models",
        "NIBLIT_TRADING_BACKEND": DEFAULT_TRADING_BACKEND,
    }
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, env=env)
    return summarize_doctor_probe(proc.returncode, proc.stdout, proc.stderr)
