from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(r"D:\NiblitAIOS\integrations\freebuff\scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from remote_activation_workflow import inspect_sqlite_ledger, run_readiness_workflow  # type: ignore


def test_remote_activation_workflow_dry_run_and_ledger_check(tmp_path):
    assert str(tmp_path).lower().startswith("d:\\")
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
