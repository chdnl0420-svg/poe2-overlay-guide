import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.vision_score_run import ScoreRun


class _FakeEncoder:
    def encode(self, _frame):
        return np.zeros(96, dtype=np.float32)


def test_v11502_overtime_limit_is_mean_plus_300_and_clamp_preserved_on_reload(tmp_path):
    from play_runtime.vision_expedition import Expedition

    exp = Expedition(tmp_path / "exp")
    exp.private_hub = "HideoutShrine:1"
    exp.seen.update(("MapA:1", "MapB:1", "MapC:1"))
    exp.cleared.update(("MapA:1", "MapB:1"))
    exp.play_seconds = {"MapA:1": 700.0, "MapB:1": 800.0, "MapC:1": 950.0}
    exp.unfinished = exp.zone = "MapC:1"
    exp.save()

    reloaded = Expedition(tmp_path / "exp")
    assert reloaded.mean_duration() == pytest.approx(750.0)
    assert reloaded.play_seconds["MapC:1"] == pytest.approx(950.0)
    assert not reloaded.is_overtime("MapC:1")
    assert reloaded.record_time("MapC:1", 1.0) == pytest.approx(0.0)

    reloaded.play_seconds["MapC:1"] = 1050.0
    assert reloaded.record_time("MapC:1", 1.0) == pytest.approx(-0.02)
    assert reloaded.is_overtime("MapC:1")

    exp_max = Expedition(tmp_path / "exp_max")
    exp_max.seen.update(("M1:1", "M2:1"))
    exp_max.cleared.add("M1:1")
    exp_max.play_seconds = {"M1:1": 2400.0, "M2:1": 1100.0}
    exp_max.unfinished = exp_max.zone = "M2:1"
    exp_max.save()

    exp_max2 = Expedition(tmp_path / "exp_max")
    assert exp_max2.mean_duration() == pytest.approx(900.0)
    assert exp_max2.play_seconds["M2:1"] == pytest.approx(1100.0)
    assert not exp_max2.is_overtime("M2:1")
    assert exp_max2.record_time("M2:1", 1.0) == pytest.approx(0.0)

    exp_max2.play_seconds["M2:1"] = 1200.0
    assert exp_max2.is_overtime("M2:1")
    assert exp_max2.record_time("M2:1", 1.0) == pytest.approx(-0.02)


def test_v11502_field_loot_full_screen_and_multiline_waystones(monkeypatch):
    from play_runtime.vision_score_scene import Reader, options

    r = Reader()
    f = np.zeros((576, 960, 3), dtype=np.uint8)
    r.bind(f, f)
    plates = [
        (190, 350, 80, 20),
        (760, 340, 80, 20),
        (440, 470, 80, 20),
        (40, 490, 80, 20),
        (720, 500, 80, 20),
    ]
    monkeypatch.setattr("play_runtime.vision_io_core.flat_drop_plates", lambda *_: plates)

    def fake_region(_f, box, _s):
        x0, y0, x1, y1 = box
        cx = (x0 + x1) // 2
        if cx == 230:
            return [{"text": "화려한"}, {"text": "경로석 (2등급)"}]
        if cx == 800:
            return [{"text": "엑잘티드"}, {"text": "오브"}]
        if cx == 480:
            return [{"text": "2"}, {"text": "카오스 오브"}]
        return [{"text": "경로석 (1등급)"}]

    monkeypatch.setattr(r, "region", fake_region)
    sc = r.field(f, True, False)
    loot_pts = {t.point for t in sc.targets if t.name == "loot"}
    assert (230, 360) in loot_pts
    assert (800, 350) in loot_pts
    assert (480, 480) in loot_pts
    assert (80, 500) not in loot_pts
    assert (760, 510) not in loot_pts

    opts = options(sc, ())
    assert any(o.kind == "click" and o.label == "loot" and o.point == (230, 360) for o in opts)
    assert any(o.kind == "click" and o.label == "loot" and o.point == (800, 350) for o in opts)

    monkeypatch.setattr("play_runtime.vision_io_core.flat_drop_plates", lambda *_: [(440, 180, 90, 20)])
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "엑잘티드 오브 팝니다"}])
    assert [t for t in r.field(f, True, False).targets if t.name == "loot"] == []
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "경로석 팝니다"}])
    assert [t for t in r.field(f, True, False).targets if t.name == "loot"] == []
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "WTB waystone"}])
    assert [t for t in r.field(f, True, False).targets if t.name == "loot"] == []
    monkeypatch.setattr(r, "region", lambda *_: [{"text": None}, {"text": "경로석 (1등급)"}])
    assert len([t for t in r.field(f, True, False).targets if t.name == "loot"]) == 1
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "경로석"}])
    assert [t for t in r.field(f, True, False).targets if t.name == "loot"] == []
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "마법"}, {"text": "플라스크"}])
    assert [t for t in r.field(f, True, False).targets if t.name == "loot"] == []


def test_v11502_click_loot_rewards_pickup_and_approach_and_penalizes_stationary_noop(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import Scene, Target, options

    run = ScoreRun(tmp_path / "run", _FakeEncoder(), "loot-reward")
    zone = run.book.zone = run.book.unfinished = "MapSteppe:1"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up",)

    s_flicker = Scene("field", (Target("loot", (760, 350)),), life=1.0, inventory_closed=True)
    f_opts = options(s_flicker, bounds)
    f_idx = next(i for i, o in enumerate(f_opts) if o.kind == "click" and o.label == "loot" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: f_idx)
    off0 = run.offer(frame, scene=s_flicker, captured=5.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off0, True, 5.03)
    s_picked = Scene("field", (), life=1.0, inventory_closed=True)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=s_picked, captured=5.8, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(run.proposal, True, 5.83)
    run.offer(frame, scene=s_picked, captured=6.5, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.totals.get("loot", 0.0) == 0.0

    s_drop = Scene("field", (Target("loot", (490, 255)),), life=1.0, inventory_closed=True)
    opts = options(s_drop, bounds)
    loot_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.label == "loot" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: loot_idx)
    off1 = run.offer(frame, scene=s_drop, captured=10.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off1, True, 10.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=s_picked, captured=10.8, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.totals.get("loot", 0.0) == 0.0
    run.ack(run.proposal, True, 10.83)
    run.offer(frame, scene=s_picked, captured=11.5, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.totals.get("loot", 0.0) == pytest.approx(0.85)

    s_far = Scene("field", (Target("loot", (760, 350)),), life=1.0, inventory_closed=True)
    far_opts = options(s_far, bounds)
    far_loot_idx = next(i for i, o in enumerate(far_opts) if o.kind == "click" and o.label == "loot" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: far_loot_idx)
    off2 = run.offer(frame, scene=s_far, captured=12.5, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off2, True, 12.53)
    s_near = Scene("field", (Target("loot", (560, 260)),), life=1.0, inventory_closed=True)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=s_near, captured=13.3, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.last_rewards.get("loot_approach", 0.0) > 0.0
    run.ack(run.proposal, True, 13.33)
    run.offer(frame, scene=s_picked, captured=14.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(run.proposal, True, 14.03)
    run.offer(frame, scene=s_picked, captured=14.7, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.totals.get("loot", 0.0) > 1.0

    s_stuck = Scene("field", (Target("loot", (510, 260)),), life=1.0, inventory_closed=True)
    stuck_opts = options(s_stuck, bounds)
    stuck_idx = next(i for i, o in enumerate(stuck_opts) if o.kind == "click" and o.label == "loot" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: stuck_idx)
    off3 = run.offer(frame, scene=s_stuck, captured=15.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off3, True, 15.03)
    off4 = run.offer(frame, scene=s_stuck, captured=15.8, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.last_rewards.get("interface_waste", 0.0) < 0.0
    run.ack(off4, True, 15.83)
    run.offer(frame, scene=s_stuck, captured=16.6, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.last_rewards.get("interface_waste", 0.0) <= -0.4
    run.close()


def test_v11502_compact_boss_bar_triggers_boss_visible_and_grace_prevents_overtime_cutoff(tmp_path, monkeypatch):
    from play_runtime.vision_enemy_focus import EnemyFocus
    from play_runtime.vision_score_scene import Scene, Target

    focus = EnemyFocus()
    frame = np.zeros((576, 960, 3), np.uint8)
    wide_header = ((40, 12, 15), np.ones((15, 126), bool), 260)
    _, signals = focus.observe(frame, [], None, 0j, 1.0, wide_header)
    assert "boss_visible" in signals

    run = ScoreRun(tmp_path / "boss_run", _FakeEncoder(), "boss-grace")
    run.book.private_hub = "HideoutShrine:1"
    run.book.cleared.update(("MapA:1", "MapB:1"))
    zone = run.book.zone = run.book.unfinished = "MapSteppe:3007297734"
    run.book.seen.update(("MapA:1", "MapB:1", zone))
    run.book.play_seconds.update({"MapA:1": 200.0, "MapB:1": 200.0, zone: 600.0})
    run.book.kind = "combat"
    controls = {"move_up": "w", "mouse_right": "Ice_Shot"}

    monkeypatch.setattr("play_runtime.vision_score_run.EnemyFocus.observe", lambda *a: (None, ("boss_visible",)))
    boss_scene = Scene("field", (Target("button", (752, 523)), Target("ring", (500, 220))), life=1.0, inventory_closed=True)
    off_boss = run.offer(frame, scene=boss_scene, captured=10.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert "boss_visible" in off_boss.signals
    assert "map_overtime" not in off_boss.signals
    run.ack(off_boss, True, 10.03)

    monkeypatch.setattr("play_runtime.vision_score_run.EnemyFocus.observe", lambda *a: (None, ()))
    off_grace = run.offer(frame, scene=boss_scene, captured=13.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert "map_overtime" not in off_grace.signals
    assert "map_overtime" not in run.last_rewards
    run.ack(off_grace, True, 13.03)

    off_after = run.offer(frame, scene=boss_scene, captured=30.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert "map_overtime" in off_after.signals
    run.close()


def test_v11502_find_poe2_log_file_detects_no_space_kakaogames_path(monkeypatch):
    import log_watcher

    target = str(Path(r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt")).lower()
    monkeypatch.setattr(Path, "is_file", lambda self: str(self).lower() == target)
    monkeypatch.setattr(Path, "stat", lambda self: SimpleNamespace(st_mtime=datetime.datetime(2026, 12, 30, 12, 0).timestamp()))
    found = log_watcher.find_poe2_log_file()
    assert found is not None
    assert str(found).lower() == target
