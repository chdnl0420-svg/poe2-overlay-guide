from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import types

import numpy as np
import pytest

import log_watcher
from play_runtime import panels, poe2_quest_goal_matcher as goals, story_travel
from play_runtime.vision_activity_recorder import ActivityRecorder
import play_runtime.vision_town_recording as town_mod
from play_runtime.vision_town_recording import TownRecorder
import ui_header_detector


_EXPECTED_ACTIVITY_KEYS = frozenset({
    "frame",
    "version",
    "session_id",
    "t",
    "utc_ms",
    "zone",
    "kind",
    "context",
    "actions",
    "cursor",
    "target",
    "quest_target",
    "activity",
})
_VALID_ACTIVITY_REASONS = frozenset({"action", "cursor", "scene", "context"})


def _fmt_log_ts(utc_ms: int) -> str:
    return datetime.fromtimestamp(utc_ms / 1000.0).strftime("%Y/%m/%d %H:%M:%S")


def _scene_line(zone_name: str, utc_ms: int, pid: int = 9001) -> str:
    return (
        f"{_fmt_log_ts(utc_ms)} 532340375 775ae813 "
        f"[INFO Client {pid}] [SCENE] Set Source [{zone_name}]\n"
    )


def _safe_frame(fill: int = 85) -> np.ndarray:
    return np.full((576, 960, 3), fill, dtype=np.uint8)


def _hud_animated_frame(base: np.ndarray, step: int) -> np.ndarray:
    out = base.copy()
    v1 = (40 + step * 37) % 255
    v2 = (90 + step * 53) % 255
    out[451:576, 836:958] = (v1, v2, (v1 + v2) % 255)
    out[451:576, 448:836] = (v2, v1, 120)
    out[558:576, 448:960] = v1
    out[:60, 40:280] = v2
    out[260:380, 40:260] = v1
    out[100:239, 769:958] = v2
    return out


def _chat_frame(base: np.ndarray) -> np.ndarray:
    out = base.copy()
    out[418:442, 16:360] = 45
    out[418:420, 16:360] = 160
    out[440:442, 16:360] = 160
    return out


def _read_activity_rows(rec: ActivityRecorder) -> list[dict]:
    path = rec.folder / "manifest.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_town_rows(root: Path) -> list[tuple[Path, list[dict]]]:
    base = root / "town_recordings"
    if not base.is_dir():
        return []
    out = []
    for session_dir in sorted(base.iterdir()):
        manifest = session_dir / "manifest.jsonl"
        if session_dir.is_dir() and manifest.is_file():
            rows = [
                json.loads(line)
                for line in manifest.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            out.append((session_dir, rows))
    return out


@pytest.fixture(autouse=True)
def _offline_isolation(monkeypatch):
    def _forbid(*args, **kwargs):
        raise AssertionError("Test must never read real user paths or WinRT OCR")

    monkeypatch.setattr(goals, "find_poe2_log_path", _forbid)
    monkeypatch.setattr(log_watcher, "find_poe2_log_file", _forbid)
    monkeypatch.setattr(panels, "passive_text", _forbid)
    monkeypatch.setattr(panels, "_map_title", _forbid)
    monkeypatch.setattr(town_mod, "_find_log_path", lambda: None)


def _patch_headers(monkeypatch, visible=()):
    def _detect(_frame):
        return SimpleNamespace(visible_panels=set(visible))

    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", _detect)
    monkeypatch.setattr(town_mod, "detect_ui_headers", _detect)


def test_activity_boundary_59_9_60_and_greater_than_60_monotonic(tmp_path, monkeypatch):
    _patch_headers(monkeypatch, visible=())
    frame = _safe_frame(90)
    rec = ActivityRecorder(tmp_path)
    try:
        r0 = rec.observe(frame, 10.0, "field", [], [0.5, 0.5], utc_ms=1_000_000)
        r_mid = rec.observe(frame, 40.0, "field", [], [0.5, 0.5], utc_ms=1_030_000)
        r_599 = rec.observe(frame, 69.9, "field", [], [0.5, 0.5], utc_ms=1_059_900)
        r_600 = rec.observe(frame, 70.0, "field", [], [0.5, 0.5], utc_ms=1_060_000)
        r_601 = rec.observe(frame, 70.01, "field", [], [0.5, 0.5], utc_ms=1_060_010)
        r_650 = rec.observe(frame, 75.0, "field", [], [0.5, 0.5], utc_ms=1_065_000)
        r_resume = rec.observe(frame, 80.0, "field", ["skill_1"], [0.5, 0.5], utc_ms=1_070_000)
        r_release = rec.observe(frame, 80.1, "field", [], [0.5, 0.5], utc_ms=1_070_100)
        r_after_599 = rec.observe(frame, 140.0, "field", [], [0.5, 0.5], utc_ms=1_130_000)
        r_after_600 = rec.observe(frame, 140.1, "field", [], [0.5, 0.5], utc_ms=1_130_100)
        r_after_601 = rec.observe(frame, 140.2, "field", [], [0.5, 0.5], utc_ms=1_130_200)
    finally:
        rec.close()

    assert r0 is not None
    assert r_mid is not None
    assert r_599 is not None
    assert r_600 is None
    assert r_601 is None
    assert r_650 is None
    assert r_resume is not None
    assert r_release is not None
    assert r_after_599 is not None
    assert r_after_600 is None
    assert r_after_601 is None

    rows = _read_activity_rows(rec)
    assert [r["t"] for r in rows] == [10.0, 40.0, 69.9, 80.0, 80.1, 140.0]
    for row in rows:
        assert set(row.keys()) == _EXPECTED_ACTIVITY_KEYS
        assert set(row["activity"]) <= _VALID_ACTIVITY_REASONS


def test_activity_1px_cursor_held_inputs_locomotion_ui_and_wheel_active_tick(tmp_path, monkeypatch):
    _patch_headers(monkeypatch, visible=())
    frame = _safe_frame(80)
    moved_scene = frame.copy()
    moved_scene[150:290, 500:760] = 200

    rec = ActivityRecorder(tmp_path)
    try:
        assert rec.observe(frame, 1.0, "field", [], [0.5, 0.5], utc_ms=10_000) is not None
        assert rec.observe(frame, 61.1, "field", [], [0.5, 0.5], utc_ms=70_100) is None

        r_1px = rec.observe(frame, 62.0, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=71_000)
        assert r_1px is not None
        assert r_1px["actions"] == []
        assert "cursor" in r_1px["activity"]

        assert rec.observe(frame, 121.9, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=130_900) is not None
        assert rec.observe(frame, 122.0, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=131_000) is None
        assert rec.observe(frame, 122.1, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=131_100) is None

        r_wheel = rec.observe(
            frame,
            123.0,
            "field",
            [],
            [0.5 + 1.0 / 960.0, 0.5],
            utc_ms=132_000,
            active_tick=True,
        )
        assert r_wheel is not None
        assert r_wheel["actions"] == []
        assert "action" in r_wheel["activity"]

        assert rec.observe(frame, 182.9, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=191_900) is not None
        assert rec.observe(frame, 183.0, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=192_000) is None
        assert rec.observe(frame, 183.1, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=192_100) is None

        for step in range(80):
            t_cur = 184.0 + step * 1.0
            r_hold = rec.observe(
                frame,
                t_cur,
                "field",
                ["mouse_right"],
                [0.5 + 1.0 / 960.0, 0.5],
                utc_ms=193_000 + step * 1000,
            )
            assert r_hold is not None
            assert r_hold["actions"] == ["mouse_right"]

        assert rec.observe(frame, 264.0, "field", ["dodge"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=273_000) is not None
        assert rec.observe(frame, 265.0, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=274_000) is not None
        assert rec.observe(frame, 325.1, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=334_100) is None

        r_loco = rec.observe(moved_scene, 326.0, "field", [], [0.5 + 1.0 / 960.0, 0.5], utc_ms=335_000)
        assert r_loco is not None
        assert "scene" in r_loco["activity"]

        r_drag1 = rec.observe(moved_scene, 327.0, "inventory", ["mouse_left"], [0.7, 0.5], utc_ms=336_000)
        r_drag2 = rec.observe(moved_scene, 390.0, "inventory", ["mouse_left"], [0.7, 0.5], utc_ms=399_000)
        assert r_drag1 is not None and r_drag2 is not None
    finally:
        rec.close()


def test_activity_hud_animations_and_static_ui_suppress_after_60s_but_cursor_resumes(tmp_path, monkeypatch):
    _patch_headers(monkeypatch, visible=())
    base = _safe_frame(95)
    rec = ActivityRecorder(tmp_path)
    try:
        assert rec.observe(base, 1.0, "field", [], [0.5, 0.5], utc_ms=10_000) is not None
        for idx in range(1, 60):
            anim = _hud_animated_frame(base, idx)
            row = rec.observe(anim, 1.0 + idx * 1.0, "field", [], [0.5, 0.5], utc_ms=10_000 + idx * 1000)
            assert row is not None
        assert rec.observe(_hud_animated_frame(base, 60), 60.9, "field", [], [0.5, 0.5], utc_ms=70_900) is not None
        assert rec.observe(_hud_animated_frame(base, 61), 61.0, "field", [], [0.5, 0.5], utc_ms=71_000) is None
        assert rec.observe(_hud_animated_frame(base, 62), 62.0, "field", [], [0.5, 0.5], utc_ms=72_000) is None

        _patch_headers(monkeypatch, visible=("inventory",))
        assert rec.observe(base, 70.0, "inventory", [], [0.70, 0.50], utc_ms=80_000) is not None
        assert rec.observe(_hud_animated_frame(base, 70), 129.9, "inventory", [], [0.70, 0.50], utc_ms=139_900) is not None
        assert rec.observe(_hud_animated_frame(base, 71), 130.0, "inventory", [], [0.70, 0.50], utc_ms=140_000) is None
        assert rec.observe(_hud_animated_frame(base, 72), 130.1, "inventory", [], [0.70, 0.50], utc_ms=140_100) is None

        r_ui_1px = rec.observe(base, 131.0, "inventory", [], [0.70 + 1.0 / 1920.0, 0.50], utc_ms=141_000)
        assert r_ui_1px is not None
        assert r_ui_1px["actions"] == []
        assert "cursor" in r_ui_1px["activity"]

        assert rec.observe(base, 191.1, "inventory", [], [0.70 + 1.0 / 1920.0, 0.50], utc_ms=201_100) is None
        r_ui_wheel = rec.observe(
            base,
            192.0,
            "inventory",
            [],
            [0.70 + 1.0 / 1920.0, 0.50],
            utc_ms=202_000,
            active_tick=True,
        )
        assert r_ui_wheel is not None
        assert r_ui_wheel["actions"] == []
    finally:
        rec.close()


def test_activity_temporal_linkage_reset_and_stale_pre_context_exclusion(tmp_path, monkeypatch):
    _patch_headers(monkeypatch, visible=())
    frame = _safe_frame(100)
    chat = _chat_frame(frame)
    rec = ActivityRecorder(tmp_path)
    try:
        assert rec.observe(frame, 1.0, "field", [], [0.5, 0.5], utc_ms=10_000) is not None
        assert rec.observe(frame, 62.0, "field", [], [0.5, 0.5], utc_ms=71_000) is None
        assert rec.observe(frame, 63.0, "field", ["skill_2"], [0.5, 0.5], utc_ms=72_000) is not None
        assert rec.observe(frame, 63.1, "field", [], [0.5, 0.5], utc_ms=72_100) is not None

        assert rec.observe(frame, 124.0, "field", [], [0.5, 0.5], utc_ms=133_000) is None
        assert rec.observe(frame, 124.2, "field", ["skill_3"], [0.5, 0.5], utc_ms=133_200) is not None
        assert rec.observe(frame, 124.3, "field", [], [0.5, 0.5], utc_ms=133_300) is not None

        assert rec.observe(frame, 185.0, "field", [], [0.5, 0.5], utc_ms=194_000) is None
        assert rec.observe(chat, 185.1, "field", [], [0.5, 0.5], utc_ms=194_100) is None
        assert rec.observe(frame, 185.2, "field", [], [0.5, 0.5], utc_ms=194_200) is not None

        assert rec.observe(frame, 245.1, "field", [], [0.5, 0.5], utc_ms=254_100) is not None
        assert rec.observe(frame, 245.2, "field", [], [0.5, 0.5], utc_ms=254_200) is None
        assert rec.observe(frame, 245.3, "field", [], [0.5, 0.5], utc_ms=254_300) is None

        rec.reset()
        assert rec.observe(frame, 246.0, "field", [], [0.5, 0.5], utc_ms=255_000) is not None
        assert rec.observe(frame, 305.9, "field", [], [0.5, 0.5], utc_ms=314_900) is not None
        assert rec.observe(frame, 306.1, "field", [], [0.5, 0.5], utc_ms=315_100) is None

        assert rec.observe(frame, 307.0, "field", [], [0.5, 0.5], utc_ms=316_000, active_tick="yes") is None
    finally:
        rec.close()

    rows = _read_activity_rows(rec)
    times = [r["t"] for r in rows]
    assert 62.0 not in times
    assert 63.0 in times
    assert 124.0 in times
    assert 124.2 in times
    assert 185.0 not in times
    assert 185.2 in times
    assert 245.3 not in times
    assert 246.0 in times
    assert 305.9 in times
    assert 306.1 not in times


def test_town_recorder_60s_retention_active_tick_1px_cursor_hud_and_no_synthetic_positive(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 5_000), encoding="utf-8")
    _patch_headers(monkeypatch, visible=())
    monkeypatch.setattr(panels, "waypoint_layout", lambda _f: False)

    base = _safe_frame(65)
    base[130:210, 220:320] = (80, 120, 160)
    moved = base.copy()
    moved[130:210, 320:420] = (180, 90, 60)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        assert rec.observe(base, 1.0, "town", [], [0.5, 0.5], utc_ms=base_ms, active_tick=True)["zone"] == "지구라트 야영지"
        assert rec.observe(moved, 2.0, "town", [], [0.52, 0.5], utc_ms=base_ms + 1_000)["zone"] == "지구라트 야영지"
        assert _read_town_rows(tmp_path) == []

        rec.observe(base, 10.0, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 9_000)
        rec.observe(base, 10.2, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 9_200)
        rec.observe(base, 69.9, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 68_900)
        rec.observe(base, 70.0, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 69_000)
        rec.observe(base, 70.1, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 69_100)
        rec.observe(_hud_animated_frame(base, 5), 71.0, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 70_000)

        rec.observe(base, 72.0, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 71_000)
        rec.observe(base, 132.1, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 131_100)

        rec.observe(
            base,
            133.0,
            "town",
            ["move_up"],
            [0.5 + 1.0 / 960.0, 0.5],
            utc_ms=base_ms + 132_000,
            active_tick=True,
        )
        rec.observe(base, 192.9, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 191_900)
        rec.observe(base, 193.0, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 192_000)
        rec.observe(base, 193.1, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 192_100)
        rec.observe(moved, 194.0, "town", ["move_up"], [0.5 + 1.0 / 960.0, 0.5], utc_ms=base_ms + 193_000)

        assert rec.observe(moved, 195.0, "town", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 194_000, active_tick="bad") == {}
    finally:
        rec.close()

    sessions = _read_town_rows(tmp_path)
    assert len(sessions) == 1
    rows = sessions[0][1]
    assert [r["t"] for r in rows] == [10.0, 10.2, 69.9, 72.0, 133.0, 192.9, 194.0]
    assert all(r["kind"] == "town_move" for r in rows)
    assert all(r["actions"] == ["move_up"] for r in rows)


def test_town_only_one_approved_waypoint_link_and_wheel_never_synthesizes_waypoint(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 5_000), encoding="utf-8")

    state = {"panels": {"waypoint"}, "wp_layout": True, "wp_menu": True}
    ocr_calls = []

    monkeypatch.setattr(
        town_mod, "detect_ui_headers", lambda _f: SimpleNamespace(visible_panels=set(state["panels"]))
    )
    monkeypatch.setattr(panels, "waypoint_layout", lambda _f: state["wp_layout"])
    monkeypatch.setattr(story_travel, "waypoint_menu", lambda _f: state["wp_menu"])

    def _tooltip(_f, pt):
        ocr_calls.append(pt)
        return ["밀림 유적"]

    monkeypatch.setattr(story_travel, "tooltip", _tooltip)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        rec.observe(_safe_frame(70), 10.0, "waypoint", [], [0.45, 0.35], utc_ms=base_ms, active_tick=True)
        rec.observe(_safe_frame(71), 10.5, "waypoint", [], [0.45, 0.35], utc_ms=base_ms + 500, active_tick=True)
        assert ocr_calls == []
        assert _read_town_rows(tmp_path) == []

        m1 = rec.observe(_safe_frame(72), 11.0, "waypoint", ["mouse_left"], [0.42, 0.38], utc_ms=base_ms + 1_000)
        assert m1["target"] == "밀림 유적"
        assert len(ocr_calls) == 1

        rec.observe(_safe_frame(73), 11.2, "waypoint", [], [0.42, 0.38], utc_ms=base_ms + 1_200)
        rec.observe(
            _safe_frame(74),
            11.5,
            "waypoint",
            ["mouse_left"],
            [0.42, 0.38],
            utc_ms=base_ms + 1_500,
            active_tick=True,
        )
        assert len(ocr_calls) == 1

        state["panels"] = set()
        state["wp_layout"] = False
        state["wp_menu"] = False
        with log.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", base_ms + 3_000))
        m_arr = rec.observe(_safe_frame(75), 14.0, "field", [], [0.5, 0.5], utc_ms=base_ms + 4_000)
        assert m_arr["target"] == "밀림 유적"
    finally:
        rec.close()

    sessions = _read_town_rows(tmp_path)
    assert len(sessions) == 1
    assert [r["kind"] for r in sessions[0][1]] == ["waypoint_open", "waypoint_select", "area_transition"]


def test_activity_forwards_active_tick_to_aware_town_and_preserves_legacy_mocks(tmp_path, monkeypatch):
    _patch_headers(monkeypatch, visible=())
    frame = _safe_frame(110)

    aware_calls = []

    class AwareTownRecorder:
        def __init__(self, root):
            self.root = root

        def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None, active_tick=False):
            aware_calls.append((kind, t, active_tick))
            return {"zone": "지구라트 야영지", "target": None, "quest_target": None}

    fake_mod = types.ModuleType("play_runtime.vision_town_recording")
    fake_mod.TownRecorder = AwareTownRecorder
    monkeypatch.setitem(sys.modules, "play_runtime.vision_town_recording", fake_mod)

    rec = ActivityRecorder(tmp_path / "aware")
    try:
        assert rec.observe(frame, 1.0, "town", [], [0.5, 0.5], utc_ms=1000) is not None
        assert rec.observe(frame, 2.0, "town", [], [0.5, 0.5], utc_ms=2000, active_tick=True) is not None
    finally:
        rec.close()

    assert aware_calls == [("town", 1.0, False), ("town", 2.0, True)]

    legacy_calls = []

    class LegacyTownRecorder:
        def __init__(self, root):
            self.root = root

        def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
            legacy_calls.append((kind, t, utc_ms))
            return {"zone": "지구라트 야영지", "target": None, "quest_target": None}

    fake_legacy = types.ModuleType("play_runtime.vision_town_recording")
    fake_legacy.TownRecorder = LegacyTownRecorder
    monkeypatch.setitem(sys.modules, "play_runtime.vision_town_recording", fake_legacy)

    rec2 = ActivityRecorder(tmp_path / "legacy")
    try:
        assert rec2.observe(frame, 3.0, "town", [], [0.5, 0.5], utc_ms=3000, active_tick=True) is not None
    finally:
        rec2.close()

    assert legacy_calls == [("town", 3.0, 3000)]


def test_town_goal_expiry_does_not_extend_activity_idle_window(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 5_000), encoding="utf-8")
    (tmp_path / "town_goal.json").write_text(
        json.dumps(
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "observed_at": datetime.fromtimestamp((base_ms - 5_000) / 1000.0, tz=timezone.utc).isoformat(),
                "quest_target": "아자크 습지대",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _patch_headers(monkeypatch, visible=())
    monkeypatch.setattr(panels, "waypoint_layout", lambda _f: False)
    monkeypatch.setattr(town_mod, "_find_log_path", lambda: log)

    frame = _safe_frame(90)
    rec = ActivityRecorder(tmp_path)
    try:
        r0 = rec.observe(frame, 10.0, "town", [], [0.5, 0.5], utc_ms=base_ms)
        assert r0 is not None and r0["quest_target"] == "아자크 습지대"
        r_exp = rec.observe(frame, 55.0, "town", [], [0.5, 0.5], utc_ms=base_ms + 45_000)
        assert r_exp is not None and r_exp["quest_target"] is None
        assert rec.observe(frame, 69.9, "town", [], [0.5, 0.5], utc_ms=base_ms + 59_900) is not None
        assert rec.observe(frame, 70.0, "town", [], [0.5, 0.5], utc_ms=base_ms + 60_000) is None
        assert rec.observe(frame, 70.1, "town", [], [0.5, 0.5], utc_ms=base_ms + 60_100) is None
    finally:
        rec.close()
