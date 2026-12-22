#!/usr/bin/env python3
"""Archive Cloud approvals rows to JSON, verify the exact count, then drop the table."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.trading.governed_ledger import archive_cloud_approvals

DEFAULT_DATABASE = Path(r"D:\NiblitAIOS\data\governed-workflows\governed-ledger.sqlite3")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--archive", type=Path, default=None)
    args = parser.parse_args()
    archive = args.archive or args.database.with_name(
        "governed-ledger-approvals-archive-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
    )
    try:
        result = archive_cloud_approvals(args.database, archive)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps({"ok": True, **result}, sort_keys=True))
    if result["dropped"] and result["archived_rows"] != result["source_rows"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
