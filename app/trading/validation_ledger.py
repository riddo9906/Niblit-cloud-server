"""Append-only persistence for GGUF inference records.

The in-memory history list died with the process, which made every model
influenced decision unauditable. Records are written here instead, keyed by
``validation_id`` and linked to the pipeline cycle (``decision_id``) that
consumed them.

Writes never fabricate a success: :meth:`ValidationLedger.record` returns
``False`` when persistence failed and the caller must surface that.

Schema evolution follows SQLite's documented ``PRAGMA user_version``
convention: each migration is one numbered script, applied inside a single
transaction and recorded in ``user_version`` only after it commits. Re-running
against an already-migrated database is a no-op, and a database created by an
older release is upgraded in place.

Rows are appended, never overwritten: ``INSERT`` is used instead of
``INSERT OR REPLACE``, and re-recording an identical row is idempotent while a
conflicting payload for an existing id is a rejected write.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MIGRATIONS: tuple[str, ...] = (
    # ── v1: model validation records ─────────────────────────────────────────
    """
CREATE TABLE IF NOT EXISTS gguf_validations (
    validation_id   TEXT PRIMARY KEY,
    decision_id     TEXT NOT NULL DEFAULT '',
    symbol          TEXT NOT NULL DEFAULT '',
    side            TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL,
    approved        INTEGER NOT NULL,
    confidence      REAL NOT NULL,
    risk_level      TEXT NOT NULL DEFAULT '',
    model_id        TEXT NOT NULL DEFAULT '',
    weights_sha256  TEXT NOT NULL DEFAULT '',
    prompt_sha256   TEXT NOT NULL DEFAULT '',
    response_sha256 TEXT NOT NULL DEFAULT '',
    producer        TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    expires_at      REAL NOT NULL DEFAULT 0,
    payload         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gguf_validations_decision
    ON gguf_validations (decision_id);
CREATE INDEX IF NOT EXISTS idx_gguf_validations_created
    ON gguf_validations (created_at);
""",
    # ── v2: reasoning proposals ──────────────────────────────────────────────
    """
CREATE TABLE IF NOT EXISTS reasoning_proposals (
    proposal_id     TEXT PRIMARY KEY,
    decision_id     TEXT NOT NULL DEFAULT '',
    correlation_id  TEXT NOT NULL DEFAULT '',
    symbol          TEXT NOT NULL DEFAULT '',
    side            TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL,
    abstained       INTEGER NOT NULL,
    contract        TEXT NOT NULL,
    model_id        TEXT NOT NULL DEFAULT '',
    prompt_sha256   TEXT NOT NULL DEFAULT '',
    response_sha256 TEXT NOT NULL DEFAULT '',
    weights_sha256  TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    expires_at      REAL NOT NULL DEFAULT 0,
    payload         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reasoning_proposals_decision
    ON reasoning_proposals (decision_id);
CREATE INDEX IF NOT EXISTS idx_reasoning_proposals_created
    ON reasoning_proposals (created_at);
""",
)
SCHEMA_VERSION = len(_MIGRATIONS)


def default_ledger_path() -> Path:
    override = os.environ.get("NIBLIT_TRADING_LEDGER_DB")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "data" / "trading_ledger.sqlite3"


class ValidationLedger:
    """SQLite-backed record of every model validation attempt."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else default_ledger_path()
        self._lock = threading.Lock()
        self._initialised = False

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        if not self._initialised:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._migrate(conn)
            self._initialised = True
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Apply unapplied migrations, one transaction per version."""
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise sqlite3.DatabaseError(
                f"ledger schema version {version} is newer than supported "
                f"{SCHEMA_VERSION}"
            )
        for target in range(version + 1, SCHEMA_VERSION + 1):
            script = _MIGRATIONS[target - 1]
            conn.executescript(
                "BEGIN IMMEDIATE;\n" + script +
                f"\nPRAGMA user_version={target};\nCOMMIT;"
            )
            logger.info("ValidationLedger: migrated to schema v%s", target)

    def record(self, validation: Any, *, symbol: str = "", side: str = "") -> bool:
        """Persist one validation. Returns False when the write failed."""
        payload = validation.to_dict()
        row = (
            payload.get("validation_id", ""),
            payload.get("decision_id", ""),
            symbol or "",
            side or "",
            payload.get("status", ""),
            1 if payload.get("approved") else 0,
            float(payload.get("confidence", 0.0)),
            payload.get("risk_level", ""),
            payload.get("model_id", ""),
            payload.get("weights_sha256", ""),
            payload.get("prompt_sha256", ""),
            payload.get("response_sha256", ""),
            payload.get("producer", ""),
            float(payload.get("created_at", 0.0)),
            float(payload.get("expires_at", 0.0)),
            json.dumps(payload, sort_keys=True),
        )
        encoded = row[-1]
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO gguf_validations ("
                    "validation_id, decision_id, symbol, side, status, approved,"
                    " confidence, risk_level, model_id, weights_sha256,"
                    " prompt_sha256, response_sha256, producer, created_at,"
                    " expires_at, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    row,
                )
            return True
        except sqlite3.IntegrityError:
            existing = self.lookup(validation_id=str(payload.get("validation_id", "")))
            if existing is not None and json.dumps(existing, sort_keys=True) == encoded:
                return True
            logger.error("ValidationLedger: conflicting record for %s", row[0])
            return False
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: write failed: %s", exc)
            return False

    def lookup(
        self,
        *,
        validation_id: str = "",
        decision_id: str = "",
    ) -> dict[str, Any] | None:
        if not validation_id and not decision_id:
            return None
        query = "SELECT payload FROM gguf_validations WHERE validation_id = ?"
        param: str = validation_id
        if not validation_id:
            query = ("SELECT payload FROM gguf_validations WHERE decision_id = ?"
                     " ORDER BY created_at DESC LIMIT 1")
            param = decision_id
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(query, (param,)).fetchone()
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: read failed: %s", exc)
            return None
        if row is None:
            return None
        try:
            return json.loads(row["payload"])
        except (TypeError, ValueError):
            return None

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload FROM gguf_validations"
                    " ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: read failed: %s", exc)
            return []
        records: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                records.append(json.loads(row["payload"]))
            except (TypeError, ValueError):
                continue
        return records

    # ── Reasoning proposals ─────────────────────────────────────────────────

    def record_proposal(
        self, document: dict[str, Any], *, symbol: str = "", side: str = ""
    ) -> bool:
        """Persist one reasoning proposal. Returns False when the write failed."""
        row = (
            str(document.get("proposal_id", "")),
            str(document.get("decision_id", "")),
            str(document.get("correlation_id", "")),
            symbol or "",
            side or "",
            str(document.get("status", "")),
            1 if document.get("abstained") else 0,
            str(document.get("contract", "")),
            str(document.get("model_id", "")),
            str(document.get("prompt_sha256", "")),
            str(document.get("response_sha256", "")),
            str(document.get("weights_sha256", "")),
            float(document.get("created_at", 0.0)),
            float(document.get("expires_at", 0.0)),
            json.dumps(document, sort_keys=True),
        )
        encoded = row[-1]
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO reasoning_proposals ("
                    "proposal_id, decision_id, correlation_id, symbol, side, status,"
                    " abstained, contract, model_id, prompt_sha256, response_sha256,"
                    " weights_sha256, created_at, expires_at, payload)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    row,
                )
            return True
        except sqlite3.IntegrityError:
            existing = self.lookup_proposal(proposal_id=row[0])
            if existing is not None and json.dumps(existing, sort_keys=True) == encoded:
                return True
            logger.error("ValidationLedger: conflicting proposal %s", row[0])
            return False
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: proposal write failed: %s", exc)
            return False

    def lookup_proposal(
        self, *, proposal_id: str = "", decision_id: str = ""
    ) -> dict[str, Any] | None:
        if not proposal_id and not decision_id:
            return None
        query = "SELECT payload FROM reasoning_proposals WHERE proposal_id = ?"
        param = proposal_id
        if not proposal_id:
            query = (
                "SELECT payload FROM reasoning_proposals WHERE decision_id = ?"
                " ORDER BY created_at DESC LIMIT 1"
            )
            param = decision_id
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(query, (param,)).fetchone()
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: proposal read failed: %s", exc)
            return None
        if row is None:
            return None
        try:
            return json.loads(row["payload"])
        except (TypeError, ValueError):
            return None

    def recent_proposals(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload FROM reasoning_proposals"
                    " ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        except sqlite3.Error as exc:
            logger.error("ValidationLedger: proposal read failed: %s", exc)
            return []
        records: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                records.append(json.loads(row["payload"]))
            except (TypeError, ValueError):
                continue
        return records

    def schema_version(self) -> int:
        try:
            with self._lock, self._connect() as conn:
                return int(conn.execute("PRAGMA user_version").fetchone()[0])
        except sqlite3.Error:
            return 0

    def count(self) -> int:
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS n FROM gguf_validations").fetchone()
        except sqlite3.Error:
            return 0
        return int(row["n"]) if row else 0


_ledger: ValidationLedger | None = None
_ledger_lock = threading.Lock()


def get_validation_ledger() -> ValidationLedger:
    global _ledger
    with _ledger_lock:
        if _ledger is None:
            _ledger = ValidationLedger()
    return _ledger


def reset_validation_ledger(path: Path | str | None = None) -> ValidationLedger:
    """Replace the singleton (tests, or a deliberate ledger relocation)."""
    global _ledger
    with _ledger_lock:
        _ledger = ValidationLedger(path)
    return _ledger
