"""Optional D:-backed SQLite persistence for governed approvals and audit receipts."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def calculate_entry_hash(previous_hash: str, payload: dict[str, Any]) -> str:
    envelope = {"prev_hash": previous_hash, "record": payload}
    return hashlib.sha256(canonical_json(envelope).encode("utf-8")).hexdigest()


class DurableGovernedLedger:
    """SQLite WAL ledger. Caller supplies an explicit D: path; no secret values are stored."""

    def __init__(self, database_path: str | Path) -> None:
        raw_path = str(database_path)
        if not raw_path[:3].lower() == "d:\\":
            raise ValueError("durable governed ledger must be located on D:\\")
        self.path = Path(raw_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), timeout=15, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("CREATE TABLE IF NOT EXISTS approvals (approval_id TEXT PRIMARY KEY, payload TEXT NOT NULL, consumed INTEGER NOT NULL DEFAULT 0)")
        self._db.execute("CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL UNIQUE)")
        self._db.execute("CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END")
        self._db.execute("CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit ledger is append-only'); END")
        self._head_hash = self.verify_audit_chain(raise_on_error=True)["head_hash"]

    def load_approvals(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT payload, consumed FROM approvals ORDER BY rowid").fetchall()
            return [{**json.loads(payload), "consumed": bool(consumed)} for payload, consumed in rows]

    def save_approval(self, payload: dict[str, Any], consumed: bool = False) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO approvals(approval_id,payload,consumed) VALUES(?,?,?) "
                "ON CONFLICT(approval_id) DO UPDATE SET payload=excluded.payload, consumed=excluded.consumed",
                (payload["approval_id"], canonical_json(payload), int(consumed)),
            )

    def create_approval(self, payload: dict[str, Any]) -> bool:
        """Insert a new approval mirror without ever resetting an existing one."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._db.execute(
                    "INSERT INTO approvals(approval_id,payload,consumed) VALUES(?,?,0)",
                    (payload["approval_id"], canonical_json(payload)),
                )
                self._db.execute("COMMIT")
                return True
            except sqlite3.IntegrityError:
                self._db.execute("ROLLBACK")
                return False
            except Exception:
                self._db.execute("ROLLBACK")
                raise

    def consume_approval(self, approval_id: str) -> bool:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._db.execute("UPDATE approvals SET consumed=1 WHERE approval_id=? AND consumed=0", (approval_id,))
                self._db.execute("COMMIT")
                return cursor.rowcount == 1
            except Exception:
                self._db.execute("ROLLBACK")
                raise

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
            previous = GENESIS_HASH
            for sequence, (raw_payload, stored_previous, stored_hash) in enumerate(rows, start=1):
                payload = json.loads(raw_payload)
                expected = calculate_entry_hash(previous, payload)
                if stored_previous != previous or stored_hash != expected:
                    result = {"valid": False, "records": len(rows), "failed_sequence": sequence, "head_hash": previous}
                    if raise_on_error:
                        raise ValueError(f"governed audit hash chain verification failed at sequence {sequence}")
                    return result
                previous = stored_hash
            return {"valid": True, "records": len(rows), "failed_sequence": None, "head_hash": previous}

    def close(self) -> None:
        with self._lock:
            self._db.close()
