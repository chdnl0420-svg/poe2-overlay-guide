import ctypes
import json
import os
from ctypes import wintypes

import pytest

from play_runtime.vision_decision_journal import DecisionJournal


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
def test_reader_lock_defers_log_without_stopping_and_restores_order_after_restart(tmp_path):
    path = tmp_path / "decisions.jsonl"
    journal = DecisionJournal(path)
    journal.append({"n": 1})
    win = ctypes.WinDLL("kernel32", use_last_error=True)
    win.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    win.CreateFileW.restype = wintypes.HANDLE
    win.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = win.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value
    try:
        journal.append({"n": 1})
        journal.append({"n": 2})
        journal.append({"n": 3})
        assert journal.pending
        assert [json.loads(line)["n"] for line in path.read_text().splitlines()] == [1]
        before_unlock = DecisionJournal(path)
        events = []
        assert before_unlock.replay(events.append)
        assert [e["n"] for e in events] == [1, 1, 2, 3]
    finally:
        win.CloseHandle(handle)
    reopened = DecisionJournal(path)
    reopened.append({"n": 4})
    assert not reopened.pending
    assert [json.loads(line)["n"] for line in path.read_text().splitlines()] == [1, 1, 2, 3, 4]


def test_separate_identical_events_are_kept_across_a_flush(tmp_path):
    path = tmp_path / "decisions.jsonl"
    journal = DecisionJournal(path)
    journal.append({"n": 1})
    journal._defer()
    journal.append({"n": 1})
    journal.flush(force=True)
    assert [json.loads(line)["n"] for line in path.read_text().splitlines()] == [1, 1]


def test_history_in_an_uncommitted_batch_is_replayed_once(tmp_path):
    path = tmp_path / "decisions.jsonl"
    journal = DecisionJournal(path)
    done = b'{"n":1,"journal_row_id":"first"}\n'
    path.write_bytes(done)
    journal.draining.write_bytes(done)
    journal.waiting.write_bytes(b'{"n":1,"journal_row_id":"second"}\n')
    events = []
    assert journal.replay(events.append)
    assert [r["journal_row_id"] for r in events] == ["first", "second"]


def test_rotation_lock_preserves_the_old_log_and_spooled_row(tmp_path, monkeypatch):
    path = tmp_path / "decisions.jsonl"
    with path.open("wb") as f:
        f.truncate(16 * 1024 * 1024)
    journal = DecisionJournal(path)
    replace = os.replace
    def lock_archive(source, target):
        if source == path:
            raise PermissionError("busy")
        return replace(source, target)
    monkeypatch.setattr(os, "replace", lock_archive)
    journal.append({"n": 9})
    assert journal.pending and path.stat().st_size == 16 * 1024 * 1024
    monkeypatch.setattr(os, "replace", replace)
    journal.flush(force=True)
    committed = json.loads(path.read_text())
    assert committed["n"] == 9 and len(committed["journal_row_id"]) == 32
    assert path.with_suffix(".previous.jsonl").stat().st_size == 16 * 1024 * 1024


def test_interrupted_drain_does_not_duplicate_already_committed_rows(tmp_path):
    path = tmp_path / "decisions.jsonl"
    batch = b'{"n":2,"journal_row_id":"pending-2"}\n'
    path.write_bytes(b'{"n":1}\n' + batch)
    path.with_suffix(".draining.jsonl").write_bytes(batch)
    path.with_suffix(".waiting.jsonl").write_bytes(b'{"n":3}\n')
    journal = DecisionJournal(path)
    journal.append({"n": 4})
    assert not journal.pending
    assert [json.loads(line)["n"] for line in path.read_text().splitlines()] == [1, 2, 3, 4]
