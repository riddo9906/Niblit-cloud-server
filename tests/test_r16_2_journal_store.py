"""R16.2 — append-only journal + atomic snapshot reliability prototype.

The tests use an isolated temporary directory. The live memory snapshot is
never read or written: migrating it needs a backup and explicit authorisation.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from app.persistence import journal_store
from app.persistence.journal_store import JournalError, JournalLocked, JournalStore


@pytest.fixture
def store(tmp_path) -> JournalStore:
    return JournalStore(tmp_path / "memory")


def test_append_and_replay(store):
    store.append("memory.add", {"text": "one"})
    store.append("memory.add", {"text": "two"})
    store.append("memory.add", {"text": "three"})
    result = store.load()
    assert result["records"] == 3
    assert result["replayed"] == 3
    assert [event["payload"]["text"] for event in result["state"]["events"]] == ["one", "two", "three"]
    assert store.verify()["valid"] is True


def test_snapshot_reduces_replay(store):
    for index in range(4):
        store.append("memory.add", {"n": index})
    store.write_snapshot({"counter": 4, "events": []})
    store.append("memory.add", {"n": 4})

    def reducer(state, record):
        state["counter"] += 1
        return state

    result = store.load(reducer)
    assert result["snapshot_status"] == "ok"
    assert result["snapshot_seq"] == 4
    assert result["replayed"] == 1
    assert result["state"]["counter"] == 5


def test_snapshot_is_atomic_and_leaves_no_temp_file(store):
    store.write_snapshot({"value": 1})
    assert store.snapshot_path.exists()
    assert not (store.root / "snapshot.json.tmp").exists()
    snapshot = json.loads(store.snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["schema"] == "niblit.journal-snapshot/1"
    assert snapshot["state_digest"]


def test_corrupt_snapshot_is_rejected_but_journal_still_loads(store):
    store.append("memory.add", {"n": 1})
    store.snapshot_path.write_text('{"schema": "broken", "state": {}}', encoding="utf-8")
    result = store.load()
    assert result["snapshot_status"].startswith("rejected")
    assert result["replayed"] == 1


def test_torn_tail_is_discarded_and_recovery_continues(store):
    store.append("memory.add", {"n": 1})
    store.append("memory.add", {"n": 2})
    with store.journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"seq": 3, "at": 1.0, "kind": "memory.ad')  # interruption mid-write

    recovered = JournalStore(store.root).load()
    assert recovered["truncated_torn_tail"] is True
    assert recovered["records"] == 2
    assert recovered["state"]["events"][-1]["payload"]["n"] == 2

    store.append("memory.add", {"n": 3})
    assert store.verify() == {**store.verify(), "valid": True, "records": 3}


def test_hash_chain_detects_edited_history(store):
    store.append("memory.add", {"n": 1})
    store.append("memory.add", {"n": 2})
    lines = store.journal_path.read_text(encoding="utf-8").splitlines()
    body = json.loads(lines[0])
    body["payload"]["n"] = 99
    lines[0] = json.dumps(body, sort_keys=True, separators=(",", ":"))
    store.journal_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = store.verify()
    assert report["valid"] is False
    assert any("hash mismatch" in problem for problem in report["problems"])


def test_broken_link_is_detected(store):
    store.append("memory.add", {"n": 1})
    store.append("memory.add", {"n": 2})
    lines = store.journal_path.read_text(encoding="utf-8").splitlines()
    del lines[0]
    store.journal_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = store.verify()
    assert report["valid"] is False


def test_concurrent_writer_is_locked_out(store, monkeypatch):
    # Exercise the live-lock branch deterministically on Windows and POSIX;
    # OS-specific os.kill(pid, 0) behavior is covered by the platform itself.
    monkeypatch.setattr(journal_store, "_pid_alive", lambda _pid: True)
    store.lock_path.write_text(json.dumps({"pid": os.getpid(), "at": time.time()}), encoding="utf-8")
    with pytest.raises(JournalLocked):
        store.append("memory.add", {"n": 1})
    assert not store.journal_path.exists() or store.journal_path.read_text(encoding="utf-8") == ""


def test_stale_lock_is_reclaimed(store):
    store.lock_path.write_text(json.dumps({"pid": 999_999, "at": time.time() - 1000}), encoding="utf-8")
    store.append("memory.add", {"n": 1})
    assert store.verify()["valid"] is True
    assert not store.lock_path.exists()


def test_backup_and_restore_round_trip(store, tmp_path):
    store.append("memory.add", {"n": 1})
    store.append("memory.add", {"n": 2})
    backup = store.backup(tmp_path / "backup")
    assert backup["verified"] is True

    store.append("memory.add", {"n": 3})
    assert store.verify()["records"] == 3

    restored = store.restore(tmp_path / "backup")
    assert restored["verified"] is True
    assert restored["head_seq"] == 2
    store.append("memory.add", {"n": 4})
    assert store.verify()["records"] == 3


def test_restore_refuses_a_corrupt_backup(store, tmp_path):
    store.append("memory.add", {"n": 1})
    store.backup(tmp_path / "backup")
    journal = tmp_path / "backup" / "journal.jsonl"
    body = json.loads(journal.read_text(encoding="utf-8").splitlines()[0])
    body["payload"]["n"] = 42
    journal.write_text(json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(JournalError) as exc:
        store.restore(tmp_path / "backup")
    assert exc.value.code == "backup_invalid"


def test_restore_requires_a_journal(store, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(JournalError) as exc:
        store.restore(tmp_path / "empty")
    assert exc.value.code == "backup_missing_journal"


def test_sequence_continues_after_reopen(tmp_path):
    first = JournalStore(tmp_path / "memory")
    first.append("memory.add", {"n": 1})
    second = JournalStore(tmp_path / "memory")
    record = second.append("memory.add", {"n": 2})
    assert record.seq == 2
    assert second.verify()["records"] == 2
