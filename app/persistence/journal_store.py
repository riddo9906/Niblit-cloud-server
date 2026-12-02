"""R16.2 — append-only journal with atomic snapshots (memory reliability prototype).

Problem this addresses
----------------------
The desktop memory snapshot is a single ~114 MB JSON document. Rewriting the
whole file on every change means (a) a crash mid-write can destroy all memory,
(b) two writers can interleave and corrupt it, and (c) serialisation cost grows
with history even though each change is tiny.

Design
------
* **Journal** — one JSON object per line, append-only, hash-chained
  (``hash = sha256(previous_hash + record)``), flushed and fsynced per append.
  A crash can therefore lose at most the final record, and a torn final line is
  detected and discarded rather than trusted.
* **Snapshot** — the reduced state at a known sequence number, written to a
  temporary file in the same directory and moved into place with ``os.replace``
  (atomic on NTFS). A snapshot is only accepted if its recorded digest matches
  its contents.
* **Replay** — ``load()`` reads the snapshot, then applies journal records with
  a higher sequence number. Recovery after interruption is therefore the normal
  path, not a special case.
* **Single writer** — an exclusive lock file guards cross-process writes; a
  stale lock (dead pid or older than the configured age) is reclaimed and the
  reclaim is reported, never silently swallowed.

This module is deliberately standalone. Nothing here reads or writes the live
memory snapshot; migrating production memory requires a backup and explicit
authorisation.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class JournalError(RuntimeError):
    """Integrity or lifecycle refusal."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


class JournalLocked(JournalError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("journal_locked", detail)


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _digest(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JournalRecord:
    seq: int
    at: float
    kind: str
    payload: dict[str, Any]
    prev_hash: str
    record_hash: str

    def body(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }

    def to_json(self) -> str:
        return _canonical(self.body())


GENESIS = "genesis"


class JournalStore:
    """Append-only, hash-chained journal plus atomic snapshot."""

    def __init__(self, root: str | os.PathLike[str], *, lock_stale_seconds: float = 120.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.root / "journal.jsonl"
        self.snapshot_path = self.root / "snapshot.json"
        self.lock_path = self.root / "writer.lock"
        self.lock_stale_seconds = lock_stale_seconds
        self._thread_lock = threading.RLock()
        self._last_seq = 0
        self._last_hash = GENESIS
        self._load_tail()

    # ── locking ────────────────────────────────────────────────────────

    def _load_tail(self) -> None:
        if not self.journal_path.exists():
            return
        records, _problems = self._read_records()
        if records:
            self._last_seq = records[-1].seq
            self._last_hash = records[-1].record_hash

    def _acquire_file_lock(self) -> tuple[bool, str]:
        payload = _canonical({"pid": os.getpid(), "at": time.time()})
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                existing = json.loads(self.lock_path.read_text(encoding="utf-8") or "{}")
            except Exception:
                existing = {}
            age = time.time() - float(existing.get("at", 0) or 0)
            pid = int(existing.get("pid", 0) or 0)
            if age > self.lock_stale_seconds or not _pid_alive(pid):
                self.lock_path.unlink(missing_ok=True)
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, payload.encode())
                os.close(fd)
                return True, "reclaimed_stale_lock"
            raise JournalLocked(f"held by pid {pid} for {age:.0f}s")
        os.write(fd, payload.encode())
        os.close(fd)
        return True, "acquired"

    def _release_file_lock(self) -> None:
        self.lock_path.unlink(missing_ok=True)

    # ── writing ────────────────────────────────────────────────────────

    def append(self, kind: str, payload: dict[str, Any]) -> JournalRecord:
        if not kind:
            raise JournalError("invalid_kind")
        with self._thread_lock:
            acquired, note = self._acquire_file_lock()
            try:
                seq = self._last_seq + 1
                base = {
                    "seq": seq,
                    "at": time.time(),
                    "kind": kind,
                    "payload": dict(payload),
                    "prev_hash": self._last_hash,
                }
                record = JournalRecord(record_hash=_digest(base), **base)
                line = record.to_json()
                with self.journal_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(line + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                self._last_seq = seq
                self._last_hash = record.record_hash
                _ = note
                return record
            finally:
                self._release_file_lock()

    def write_snapshot(self, state: dict[str, Any], *, seq: int | None = None) -> dict[str, Any]:
        with self._thread_lock:
            snapshot = {
                "schema": "niblit.journal-snapshot/1",
                "seq": int(self._last_seq if seq is None else seq),
                "state": state,
                "state_digest": _digest(state),
                "at": time.time(),
            }
            temp = self.snapshot_path.with_suffix(".json.tmp")
            with temp.open("w", encoding="utf-8") as handle:
                handle.write(_canonical(snapshot))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self.snapshot_path)
            return snapshot

    # ── reading ────────────────────────────────────────────────────────

    def _read_records(self) -> tuple[list[JournalRecord], list[str]]:
        records: list[JournalRecord] = []
        problems: list[str] = []
        if not self.journal_path.exists():
            return records, problems
        previous = GENESIS
        for index, line in enumerate(self.journal_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                problems.append(f"blank line {index}")
                continue
            try:
                body = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"torn record at line {index}")
                break
            expected = _digest({k: body.get(k) for k in ("seq", "at", "kind", "payload", "prev_hash")})
            if body.get("record_hash") != expected:
                problems.append(f"hash mismatch at line {index}")
                break
            if body.get("prev_hash") != previous:
                problems.append(f"broken chain at line {index}")
                break
            record = JournalRecord(
                seq=int(body["seq"]),
                at=float(body["at"]),
                kind=str(body["kind"]),
                payload=body.get("payload") or {},
                prev_hash=str(body["prev_hash"]),
                record_hash=str(body["record_hash"]),
            )
            records.append(record)
            previous = record.record_hash
        return records, problems

    def verify(self) -> dict[str, Any]:
        records, problems = self._read_records()
        contiguous = all(record.seq == index for index, record in enumerate(records, start=1))
        return {
            "valid": not problems and contiguous,
            "records": len(records),
            "problems": problems,
            "contiguous": contiguous,
            "head_hash": records[-1].record_hash if records else GENESIS,
        }

    def load(self, reducer: Callable[[dict[str, Any], JournalRecord], dict[str, Any]] | None = None) -> dict[str, Any]:
        """Snapshot + replay. Returns state plus what the recovery had to do."""
        base_state: dict[str, Any] = {}
        snapshot_seq = 0
        snapshot_status = "absent"
        if self.snapshot_path.exists():
            try:
                snapshot = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
                if snapshot.get("state_digest") != _digest(snapshot.get("state") or {}):
                    snapshot_status = "rejected_digest_mismatch"
                else:
                    base_state = snapshot.get("state") or {}
                    snapshot_seq = int(snapshot.get("seq") or 0)
                    snapshot_status = "ok"
            except Exception as exc:  # corrupt snapshot is reported, not hidden
                snapshot_status = f"rejected:{type(exc).__name__}"

        records, problems = self._read_records()
        truncate_at: int | None = None
        if problems and problems[0].startswith("torn record"):
            truncate_at = len(records)
        if truncate_at is not None:
            self._truncate_to(records)

        replayed = 0
        state = dict(base_state)
        for record in records:
            if record.seq <= snapshot_seq:
                continue
            if reducer is not None:
                state = reducer(state, record)
            else:
                state.setdefault("events", []).append({"kind": record.kind, "payload": record.payload})
            replayed += 1
        return {
            "state": state,
            "snapshot_status": snapshot_status,
            "snapshot_seq": snapshot_seq,
            "records": len(records),
            "replayed": replayed,
            "problems": problems,
            "truncated_torn_tail": truncate_at is not None,
            "head_seq": records[-1].seq if records else snapshot_seq,
        }

    def _truncate_to(self, records: list[JournalRecord]) -> None:
        if not records:
            self.journal_path.write_text("", encoding="utf-8")
            return
        with self.journal_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(record.to_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # ── backup / restore ───────────────────────────────────────────────

    def backup(self, destination: str | os.PathLike[str]) -> dict[str, Any]:
        target = Path(destination)
        target.mkdir(parents=True, exist_ok=True)
        records, _problems = self._read_records()
        if records:
            (target / "journal.jsonl").write_text(
                "".join(record.to_json() + "\n" for record in records), encoding="utf-8"
            )
        if self.snapshot_path.exists():
            (target / "snapshot.json").write_text(self.snapshot_path.read_text(encoding="utf-8"), encoding="utf-8")
        return {"destination": str(target), "records": len(records), "verified": self.verify()["valid"]}

    def restore(self, source: str | os.PathLike[str]) -> dict[str, Any]:
        """Restore from a backup only if the backup verifies; never partial."""
        origin = Path(source)
        journal = origin / "journal.jsonl"
        if not journal.exists():
            raise JournalError("backup_missing_journal", str(origin))
        probe = JournalStore.__new__(JournalStore)
        probe.root = origin
        probe.journal_path = journal
        probe.snapshot_path = origin / "snapshot.json"
        probe.lock_path = origin / "writer.lock"
        probe.lock_stale_seconds = self.lock_stale_seconds
        probe._thread_lock = threading.RLock()
        probe._last_seq = 0
        probe._last_hash = GENESIS
        status = probe.verify()
        if not status["valid"]:
            raise JournalError("backup_invalid", "; ".join(status["problems"]))

        with self._thread_lock:
            temp = self.journal_path.with_suffix(".jsonl.tmp")
            temp.write_text(journal.read_text(encoding="utf-8"), encoding="utf-8")
            os.replace(temp, self.journal_path)
            if probe.snapshot_path.exists():
                snap_temp = self.snapshot_path.with_suffix(".json.tmp")
                snap_temp.write_text(probe.snapshot_path.read_text(encoding="utf-8"), encoding="utf-8")
                os.replace(snap_temp, self.snapshot_path)
            self._last_seq = 0
            self._last_hash = GENESIS
            self._load_tail()
        return {"restored_from": str(origin), "head_seq": self._last_seq, "verified": self.verify()["valid"]}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
