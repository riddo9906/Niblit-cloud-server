"""Durable audit-only SQLite ledger for Cloud. Cloud has no approval authority."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def calculate_entry_hash(previous_hash: str, payload: dict[str, Any]) -> str:
    envelope = {"prev_hash": previous_hash, "record": payload}
    return hashlib.sha256(canonical_json(envelope).encode("utf-8")).hexdigest()


def _verify_chain_rows(rows: list[tuple[str, str, str]]) -> dict[str, Any]:
    previous = GENESIS_HASH
    for sequence, (raw_payload, stored_previous, stored_hash) in enumerate(rows, start=1):
        payload = json.loads(raw_payload)
        expected = calculate_entry_hash(previous, payload)
        if stored_previous != previous or stored_hash != expected:
            return {"valid": False, "records": len(rows), "failed_sequence": sequence,
                    "head_hash": previous}
        previous = stored_hash
    return {"valid": True, "records": len(rows), "failed_sequence": None,
            "head_hash": previous}


def archive_cloud_approvals(database_path: str | Path, archive_path: str | Path) -> dict[str, Any]:
    """Archive every Cloud approvals row to JSON and drop the table only after count match."""
    db_path = Path(database_path)
    out_path = Path(archive_path)
    db = sqlite3.connect(str(db_path), timeout=15, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        audit_before = _verify_chain_rows(
            db.execute("SELECT payload,prev_hash,entry_hash FROM audit ORDER BY seq").fetchall()
        )
        if not audit_before["valid"]:
            raise RuntimeError("cloud_audit_chain_invalid_before_archive")
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='approvals'"
        ).fetchone() is not None
        if not exists:
            return {"dropped": False, "source_rows": 0, "archived_rows": 0,
                    "archive_path": str(out_path), "audit_records": audit_before["records"]}
        rows = db.execute("SELECT approval_id,payload,consumed FROM approvals ORDER BY rowid").fetchall()
        source_rows = len(rows)
        records = [
            {"approval_id": row["approval_id"], "payload": json.loads(row["payload"]),
             "consumed": bool(row["consumed"])}
            for row in rows
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        document = {
            "schema": "cloud-approvals-archive-v1",
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "source_database": str(db_path),
            "source_rows": source_rows,
            "rows": records,
        }
        out_path.write_text(json.dumps(document, sort_keys=True, indent=2), encoding="utf-8")
        # Verify the archived file on disk before any destructive step.
        reread = json.loads(out_path.read_text(encoding="utf-8"))
        archived_rows = len(reread.get("rows") or [])
        if archived_rows != source_rows or int(reread.get("source_rows", -1)) != source_rows:
            raise RuntimeError("cloud_approval_archive_count_mismatch")
        db.execute("BEGIN IMMEDIATE")
        try:
            current_rows = db.execute("SELECT COUNT(*) FROM approvals").fetchone()[0]
            if int(current_rows) != source_rows:
                raise RuntimeError("cloud_approval_source_count_changed")
            db.execute("DROP TABLE approvals")
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        audit_after = _verify_chain_rows(
            db.execute("SELECT payload,prev_hash,entry_hash FROM audit ORDER BY seq").fetchall()
        )
        if not audit_after["valid"] or audit_after["head_hash"] != audit_before["head_hash"]:
            raise RuntimeError("cloud_audit_chain_changed_during_archive")
        return {"dropped": True, "source_rows": source_rows,
                "archived_rows": archived_rows, "archive_path": str(out_path),
                "audit_records": audit_after["records"]}
    finally:
        db.close()


class DurableGovernedLedger:
    """SQLite WAL audit ledger. Caller supplies an explicit path; no secrets are stored."""

    def __init__(self, database_path: str | Path) -> None:
        raw_path = str(database_path).strip()
        if not raw_path:
            raise ValueError("durable governed ledger path is required")
        self.path = Path(raw_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), timeout=15, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL UNIQUE)")
        self._db.execute("CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END")
        self._db.execute("CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END")
        # A pre-migration database may still contain an approvals table. Cloud must
        # never read, write, or rely on it; the migration script archives and drops it.
        self._head_hash = self.verify_audit_chain(raise_on_error=True)["head_hash"]

    @staticmethod
    def _removed(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("cloud_approval_authority_removed")

    load_approvals = _removed
    save_approval = _removed
    create_approval = _removed
    consume_approval = _removed

    def append_audit(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute("SELECT entry_hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
                previous = row[0] if row else GENESIS_HASH
                digest = calculate_entry_hash(previous, payload)
                self._db.execute(
                    "INSERT INTO audit(payload,prev_hash,entry_hash) VALUES(?,?,?)",
                    (canonical_json(payload), previous, digest),
                )
                self._db.execute("COMMIT")
                self._head_hash = digest
                return {**payload, "prev_hash": previous, "entry_hash": digest}
            except Exception:
                self._db.execute("ROLLBACK")
                raise

    def read_audit(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT payload,prev_hash,entry_hash FROM audit ORDER BY seq").fetchall()
            return [{**json.loads(payload), "prev_hash": previous, "entry_hash": digest} for payload, previous, digest in rows]

    def verify_audit_chain(self, *, raise_on_error: bool = False) -> dict[str, Any]:
        with self._lock:
            rows = self._db.execute("SELECT payload,prev_hash,entry_hash FROM audit ORDER BY seq").fetchall()
            result = _verify_chain_rows(rows)
            if not result["valid"] and raise_on_error:
                raise ValueError(
                    f"governed audit hash chain verification failed at sequence {result['failed_sequence']}"
                )
            return result

    def close(self) -> None:
        with self._lock:
            self._db.close()
