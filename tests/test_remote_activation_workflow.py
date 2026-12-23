from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(r"D:\NiblitAIOS\integrations\freebuff\scripts")
WORKFLOW_SCRIPT = SCRIPTS_DIR / "remote_activation_workflow.py"
if not WORKFLOW_SCRIPT.is_file():
    pytest.skip(
        "remote activation workflow is only available on the Niblit Windows host",
        allow_module_level=True,
    )

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from remote_activation_workflow import inspect_sqlite_ledger, run_readiness_workflow  # type: ignore


def test_remote_activation_workflow_dry_run_and_ledger_check(tmp_path):
    if not str(tmp_path).lower().startswith("d:\\"):
        pytest.skip("remote activation workflow requires pytest's temporary directory on D:")
    ledger_path = Path(r"D:\NiblitAIOS\data\governed-workflows\governed-ledger.sqlite3")
    if ledger_path.is_file():
        ledger = inspect_sqlite_ledger(ledger_path)
        assert ledger["ok"] is True
        assert ledger["journal_mode"] == "wal"

    report = run_readiness_workflow(
        ledger_path=ledger_path,
        observed_listeners={8801: 18468, 8794: 4404},
    )
    assert report["mode"] == "dry_run_read_only"
    assert report["execution_authorized"] is False
    assert report["restart_allowed"] is False
    assert report["backend_default"] == "paper"
    assert report["dispatched"] is False
    assert report["excluded_position_id"] == "622748453"
    assert report["remote_activation_ready"] is False
    assert report["pinned_service_check"]["niblit-core"]["matches"] is True
    assert report["pinned_service_check"]["niblit-mcp-gateway"]["matches"] is True
