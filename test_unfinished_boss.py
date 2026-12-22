import json
import time
from datetime import datetime

from play_runtime import tab_atlas
from play_runtime.atlas_store import AtlasStore


def encounter(monkeypatch):
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **kw: None)
    atlas = tab_atlas.TabAtlas()
    atlas.frames = 10
    atlas.aligned = True
    atlas.bounds = (900, 900, 1300, 1200)
    atlas.position = (1000, 1000)
    atlas.trail[995:1006, 995:1006] = 255
    atlas.note_boss("A", "area__1", time.time())
    atlas.position = (1200, 1000)
    return atlas


def lost(atlas, start, safe=True):
    for offset in (0, 1, 2):
        atlas.boss_loss("A", "area__1", start + offset, safe)


def test_pause_resumes_same_return(monkeypatch):
    a = encounter(monkeypatch)
    now = time.time()
    lost(a, now)
    destination = a.destination_id
    assert destination and a.retrying
    execution = a.execution = object()
    for offset, safe, aligned in ((2.1, False, True), (2.2, True, False), (2.3, True, True)):
        a.aligned = aligned
        a.boss_loss("A", "area__1", now + offset, safe)
        assert a.retrying and a.destination_id == destination
        assert a.goal == (1000, 1000) and a.execution is execution
    a.set_destination((1100, 1050), now + 3, "frontier")
    assert a.encounter and a.retrying and a.destination_id == destination
    a.set_destination(None, now + 4, "stalled")
    lost(a, now + 5)
    assert not a.retrying and a.boss_outcome == "stalled"


def test_walkout_and_search(monkeypatch):
    a = encounter(monkeypatch)
    now = time.time()
    a.note_boss("A", "area__1", now, nearby=False)
    lost(a, now, False)
    assert not a.retrying
    lost(a, now + 3)
    assert a.retrying and a.goal == (1000, 1000)
    a.position = a.goal
    a.set_destination(None, now + 6, "arrived")
    lost(a, now + 12)
    assert not a.retrying and not a.encounter


def test_restore_and_reacquire(tmp_path, monkeypatch):
    a = encounter(monkeypatch)
    store = AtlasStore(tmp_path)
    assert store.save("A", "area__1", a)
    b = store.load("A", "area__1")
    now = time.time()
    lost(b, now)
    assert not b.retrying
    b.cache_restore = b.relocating = False
    b.aligned = True
    lost(b, now + 3)
    assert b.retrying
    b.note_boss("A", "area__1", now + 6, nearby=False)
    assert not b.retrying and b.goal is None
    b.boss_loss("A", "area__2", now + 7, True)
    assert not b.encounter


def test_audit_recovery(tmp_path, monkeypatch):
    a = encounter(monkeypatch)
    store = AtlasStore(tmp_path)
    record = dict(event="boss_return_saved", zone="A", instance="area__1",
                  time=datetime.now().astimezone().isoformat(), point=[1000, 1000])
    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps(record) + "\n")
    assert store.audit_boss("A", "area__1", a, time.time()) is not None
    assert store.audit_boss("A", "area__2", a, time.time()) is None
    assert store.audit_boss("A", "area__1", a, time.time() - 60) is None
    a.trail.fill(0)
    assert store.audit_boss("A", "area__1", a, time.time()) is None
    a.trail[995:1006, 995:1006] = 255
    with audit.open("a") as stream:
        stream.write(json.dumps(dict(event="boss_return_result")) + "\n")
    assert store.audit_boss("A", "area__1", a, time.time()) is None


def test_verified_kill_persists(tmp_path, monkeypatch):
    a = encounter(monkeypatch)
    now = time.time()
    lost(a, now)
    a.finish_boss(now + 3, "verified_kill")
    assert not a.retrying and not a.goal
    store = AtlasStore(tmp_path)
    assert store.save("A", "area__1", a)
    restored = store.load("A", "area__1")
    assert restored.boss_outcome == "verified_kill" and restored.encounter is None
