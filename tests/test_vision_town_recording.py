from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import panels, poe2_quest_goal_matcher as goals, story_travel
import log_watcher


def _fmt_log_ts(utc_ms: int) -> str:
    return datetime.fromtimestamp(utc_ms / 1000.0).strftime("%Y/%m/%d %H:%M:%S")


def _scene_line(zone_name: str, utc_ms: int, pid: int = 12345) -> str:
    return (
        f"{_fmt_log_ts(utc_ms)} 532340375 775ae813 "
        f"[INFO Client {pid}] [SCENE] Set Source [{zone_name}]\n"
    )


def _frame(seed: int = 0) -> np.ndarray:
    arr = np.full((576, 960, 3), 24, dtype=np.uint8)
    arr[120:200, 180 + (seed * 17) % 300 : 240 + (seed * 17) % 300] = (
        (40 + seed * 31) % 255,
        (90 + seed * 19) % 255,
        (140 + seed * 13) % 255,
    )
    return arr


def _read_manifests(root: Path) -> list[tuple[Path, list[dict]]]:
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
def _isolate_offline_environment(monkeypatch):
    """Guarantee tests never read user config, real KakaoClient logs, or real WinRT OCR."""
    def _forbid(*args, **kwargs):
        raise AssertionError("Test must not read user config or real system log paths")

    monkeypatch.setattr(goals, "find_poe2_log_path", _forbid)
    monkeypatch.setattr(log_watcher, "find_poe2_log_file", _forbid)
    monkeypatch.setattr(panels, "passive_text", _forbid)
    monkeypatch.setattr(panels, "_map_title", _forbid)


def _patch_ui(monkeypatch, *, visible_panels=(), waypoint_layout_ok=False,
              waypoint_menu_fn=None, tooltip_fn=None):
    import play_runtime.vision_town_recording as mod

    monkeypatch.setattr(
        mod,
        "detect_ui_headers",
        lambda frame: SimpleNamespace(visible_panels=set(visible_panels)),
    )
    monkeypatch.setattr(panels, "waypoint_layout", lambda frame: waypoint_layout_ok)
    if waypoint_menu_fn is not None:
        monkeypatch.setattr(story_travel, "waypoint_menu", waypoint_menu_fn)
    if tooltip_fn is not None:
        monkeypatch.setattr(story_travel, "tooltip", tooltip_fn)


def test_town_move_records_contract_dedupes_and_sanitizes(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 5_000), encoding="utf-8")
    _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        # Idle frame (no actions) is never recorded as town_move
        meta_idle = rec.observe(_frame(0), 1.0, "town", [], [0.5, 0.5], utc_ms=base_ms)
        assert meta_idle == {
            "zone": "지구라트 야영지",
            "target": None,
            "quest_target": None,
        }
        assert _read_manifests(tmp_path) == []

        # Valid town_move with unpermitted keys stripped
        f1 = _frame(1)
        meta1 = rec.observe(
            f1,
            1.2,
            "town",
            ["move_up", "escape", "ctrl", "chat_secret", "move_up"],
            [0.5, 0.4],
            utc_ms=base_ms + 200,
        )
        assert meta1 == {
            "zone": "지구라트 야영지",
            "target": None,
            "quest_target": None,
        }

        rec.observe(f1, 1.4, "town", ["move_up"], [0.5, 0.4], utc_ms=base_ms + 400)
        rec.observe(f1, 61.3, "town", ["move_up"], [0.5, 0.4], utc_ms=base_ms + 60_300)
        rec.observe(_frame(2), 61.5, "town", ["move_up"], [0.5, 0.4], utc_ms=base_ms + 60_500)

        sessions = _read_manifests(tmp_path)
        assert len(sessions) == 1
        session_dir, rows = sessions[0]
        assert len(session_dir.name) == 32
        int(session_dir.name, 16)
        assert len(rows) == 3
        assert [r["t"] for r in rows] == [1.2, 1.4, 61.5]

        row0 = rows[0]
        assert row0["version"] == 1
        assert row0["session_id"] == session_dir.name
        assert row0["t"] == 1.2
        assert row0["utc_ms"] == base_ms + 200
        assert row0["zone"] == "지구라트 야영지"
        assert row0["kind"] == "town_move"
        assert row0["frame"] == "frames/00000001.jpg"
        assert row0["actions"] == ["move_up"]
        assert row0["cursor"] == [0.5, 0.4]
        assert row0["target"] is None
        assert row0["quest_target"] is None
        assert (session_dir / "frames/00000001.jpg").is_file()
        assert (session_dir / "frames/00000002.jpg").is_file()
        assert "chat_secret" not in (session_dir / "manifest.jsonl").read_text(encoding="utf-8")
    finally:
        rec.close()


def test_hideout_canonical_zone_recorded(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("해안 은신처", base_ms - 2_000), encoding="utf-8")
    _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        meta = rec.observe(_frame(1), 2.0, "hideout", ["move_left"], [0.3, 0.3], utc_ms=base_ms)
        assert meta == {"zone": "은신처", "target": None, "quest_target": None}
        sessions = _read_manifests(tmp_path)
        assert len(sessions) == 1
        assert sessions[0][1][0]["zone"] == "은신처"
        assert sessions[0][1][0]["kind"] == "town_move"
    finally:
        rec.close()


def test_quest_target_verified_from_town_goal_json_only_when_fresh_and_matching(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 3_000), encoding="utf-8")
    _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)
    goal_file = tmp_path / "town_goal.json"

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        # Missing goal file -> no guessing from current location
        m0 = rec.observe(_frame(1), 1.0, "town", ["move_up"], None, utc_ms=base_ms)
        assert m0["quest_target"] is None and m0["target"] is None

        # Valid version=1, matching zone, age = 10s (within 0..45)
        iso_ok = datetime.fromtimestamp((base_ms - 10_000) / 1000.0, tz=timezone.utc).isoformat()
        goal_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "zone": "지구라트 야영지",
                    "observed_at": iso_ok,
                    "quest_target": "아자크 습지대",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        m1 = rec.observe(_frame(2), 2.0, "town", ["move_down"], None, utc_ms=base_ms)
        assert m1 == {
            "zone": "지구라트 야영지",
            "target": None,
            "quest_target": "아자크 습지대",
        }

        # Stale observed_at (age = 46s > 45s) -> rejected
        iso_stale = datetime.fromtimestamp((base_ms - 46_000) / 1000.0, tz=timezone.utc).isoformat()
        goal_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "zone": "지구라트 야영지",
                    "observed_at": iso_stale,
                    "quest_target": "아자크 습지대",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        m2 = rec.observe(_frame(3), 3.0, "town", ["move_left"], None, utc_ms=base_ms)
        assert m2["quest_target"] is None

        # Future observed_at (age < 0) -> rejected
        iso_future = datetime.fromtimestamp((base_ms + 5_000) / 1000.0, tz=timezone.utc).isoformat()
        goal_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "zone": "지구라트 야영지",
                    "observed_at": iso_future,
                    "quest_target": "아자크 습지대",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        m3 = rec.observe(_frame(4), 4.0, "town", ["move_right"], None, utc_ms=base_ms)
        assert m3["quest_target"] is None

        # Wrong version -> rejected
        goal_file.write_text(
            json.dumps(
                {
                    "version": 2,
                    "zone": "지구라트 야영지",
                    "observed_at": iso_ok,
                    "quest_target": "아자크 습지대",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        m4 = rec.observe(_frame(5), 5.0, "town", ["move_up"], None, utc_ms=base_ms)
        assert m4["quest_target"] is None

        # Mismatched zone -> rejected
        goal_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "zone": "클리어펠 야영지",
                    "observed_at": iso_ok,
                    "quest_target": "아자크 습지대",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        m5 = rec.observe(_frame(6), 6.0, "town", ["move_down"], None, utc_ms=base_ms)
        assert m5["quest_target"] is None
    finally:
        rec.close()


def test_linked_waypoint_open_select_and_verified_area_transition(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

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

    state = {"panels": set(), "wp_layout": False, "wp_menu": False, "tooltip": []}
    ocr_calls = []

    def _wp_menu(frame):
        ocr_calls.append("menu")
        return state["wp_menu"]

    def _tooltip(frame, pt):
        ocr_calls.append(("tooltip", pt))
        return list(state["tooltip"])

    import play_runtime.vision_town_recording as mod

    monkeypatch.setattr(
        mod, "detect_ui_headers", lambda f: SimpleNamespace(visible_panels=set(state["panels"]))
    )
    monkeypatch.setattr(panels, "waypoint_layout", lambda f: state["wp_layout"])
    monkeypatch.setattr(story_travel, "waypoint_menu", _wp_menu)
    monkeypatch.setattr(story_travel, "tooltip", _tooltip)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        # 1. Town move (no OCR!)
        rec.observe(_frame(1), 10.0, "town", ["move_up"], [0.5, 0.4], utc_ms=base_ms)
        assert ocr_calls == []

        # 2. Waypoint open (no click -> no OCR, buffered until verified selection!)
        state["panels"] = {"waypoint"}
        state["wp_layout"] = True
        m_open = rec.observe(_frame(2), 12.0, "waypoint", [], [0.45, 0.35], utc_ms=base_ms + 2_000)
        assert m_open == {
            "zone": "지구라트 야영지",
            "target": None,
            "quest_target": "아자크 습지대",
        }
        assert ocr_calls == []
        # Still only 1 row (town_move) on disk because destination not yet verified
        assert len(_read_manifests(tmp_path)[0][1]) == 1

        # 3. Left click on verified destination tooltip "밀림 유적"
        state["wp_menu"] = True
        state["tooltip"] = ["밀림 유적", "RAW_OCR_SECRET_NOISE"]
        m_sel = rec.observe(
            _frame(3),
            12.5,
            "waypoint",
            ["mouse_left"],
            [0.42, 0.38],
            utc_ms=base_ms + 2_500,
        )
        assert m_sel == {
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "아자크 습지대",
        }
        assert len(ocr_calls) == 2

        # Held mouse_left on next frame does NOT re-invoke OCR
        rec.observe(
            _frame(4),
            12.7,
            "waypoint",
            ["mouse_left"],
            [0.42, 0.38],
            utc_ms=base_ms + 2_700,
        )
        assert len(ocr_calls) == 2

        # 4. Loading transition: (null) then NEW matching destination in KakaoClient.txt
        state["panels"] = set()
        state["wp_layout"] = False
        state["wp_menu"] = False
        with log.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("(null)", base_ms + 3_000))
        m_tr = rec.observe(_frame(5), 13.0, "transition", [], None, utc_ms=base_ms + 3_000)
        assert m_tr == {}

        log_arrival_ms = base_ms + 4_000
        with log.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", log_arrival_ms))

        # Still loading screen -> must NOT write area_transition yet
        assert rec.observe(_frame(6), 14.0, "transition", [], None, utc_ms=base_ms + 4_100) == {}

        # 5. Live verified destination field frame -> writes area_transition in SAME session!
        m_arr = rec.observe(_frame(7), 15.2, "field", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 5_200)
        assert m_arr == {
            "zone": "밀림 유적",
            "target": "밀림 유적",
            "quest_target": None,
        }

        sessions = _read_manifests(tmp_path)
        assert len(sessions) == 1
        session_dir, rows = sessions[0]
        assert [r["kind"] for r in rows] == [
            "town_move",
            "waypoint_open",
            "waypoint_select",
            "area_transition",
        ]
        assert [r["frame"] for r in rows] == [
            "frames/00000001.jpg",
            "frames/00000002.jpg",
            "frames/00000003.jpg",
            "frames/00000004.jpg",
        ]
        assert all(r["session_id"] == session_dir.name for r in rows)
        assert all(r["version"] == 1 for r in rows)

        wp_open, wp_sel, tr = rows[1], rows[2], rows[3]
        assert wp_open["t"] == 12.0 and wp_open["target"] is None
        assert wp_sel["t"] == 12.5 and wp_sel["target"] == "밀림 유적"
        assert wp_sel["quest_target"] == "아자크 습지대"
        assert wp_sel["actions"] == ["mouse_left"]

        assert tr["zone"] == "밀림 유적"
        assert tr["target"] == "밀림 유적"
        assert tr["from_zone"] == "지구라트 야영지"
        assert tr["open_t"] == 12.0
        assert tr["select_t"] == 12.5
        assert tr["verified"] is True
        assert tr["actions"] == []
        assert tr["log_utc_ms"] == log_arrival_ms

        raw_manifest = (session_dir / "manifest.jsonl").read_text(encoding="utf-8")
        assert "RAW_OCR_SECRET_NOISE" not in raw_manifest
        assert "Set Source" not in raw_manifest
    finally:
        rec.close()


def test_menu_navigation_without_verified_destination_never_positive_training(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 2_000), encoding="utf-8")

    tooltip_lines = []
    wp_menu_ok = True
    _patch_ui(
        monkeypatch,
        visible_panels=("waypoint",),
        waypoint_layout_ok=True,
        waypoint_menu_fn=lambda f: wp_menu_ok,
        tooltip_fn=lambda f, pt: list(tooltip_lines),
    )

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        # Open waypoint and browse without clicking
        rec.observe(_frame(1), 1.0, "waypoint", [], [0.5, 0.5], utc_ms=base_ms)
        rec.observe(_frame(2), 1.5, "waypoint", [], [0.3, 0.4], utc_ms=base_ms + 500)

        # Click empty tooltip
        tooltip_lines[:] = []
        rec.observe(_frame(3), 2.0, "waypoint", ["mouse_left"], [0.3, 0.4], utc_ms=base_ms + 1_000)

        # Release and click locked destination
        rec.observe(_frame(4), 2.2, "waypoint", [], [0.3, 0.4], utc_ms=base_ms + 1_200)
        tooltip_lines[:] = ["밀림 유적", "잠김"]
        rec.observe(_frame(5), 2.5, "waypoint", ["mouse_left"], [0.3, 0.4], utc_ms=base_ms + 1_500)

        # Release and click ambiguous tooltip (2 zones)
        rec.observe(_frame(6), 2.7, "waypoint", [], [0.3, 0.4], utc_ms=base_ms + 1_700)
        tooltip_lines[:] = ["밀림 유적", "들끓는 불모지"]
        rec.observe(_frame(7), 3.0, "waypoint", ["mouse_left"], [0.3, 0.4], utc_ms=base_ms + 2_000)

        # Release and click current zone itself
        rec.observe(_frame(8), 3.2, "waypoint", [], [0.3, 0.4], utc_ms=base_ms + 2_200)
        tooltip_lines[:] = ["지구라트 야영지"]
        rec.observe(_frame(9), 3.5, "waypoint", ["mouse_left"], [0.3, 0.4], utc_ms=base_ms + 2_500)

        # Release and click top act tab area (y < 64) even if tooltip mocked
        rec.observe(_frame(10), 3.7, "waypoint", [], [0.5, 0.08], utc_ms=base_ms + 2_700)
        tooltip_lines[:] = ["밀림 유적"]
        rec.observe(_frame(11), 4.0, "waypoint", ["mouse_left"], [0.5, 0.08], utc_ms=base_ms + 3_000)

        # World map (kind="map") -> never positive training
        rec.observe(_frame(12), 4.5, "map", ["mouse_left"], [0.4, 0.4], utc_ms=base_ms + 3_500)

        assert _read_manifests(tmp_path) == []
    finally:
        rec.close()


@pytest.mark.parametrize(
    "failure_case",
    [
        "unrelated_field",
        "unconfirmed_origin",
        "stale_existing_log",
        "stale_log_timestamp",
        "future_log_timestamp",
        "spoofed_chat_log",
        "debug_log",
        "destination_mismatch",
        "intermediate_wrong_zone",
        "wrong_tab_ui_on_arrival",
        "wrong_waypoint_menu_title",
        "regressed_t",
        "reset_interruption",
        "other_ui_interruption",
        "transition_timeout",
        "log_truncated_rotation",
    ],
)
def test_no_transition_credit_on_all_rejection_conditions(tmp_path, monkeypatch, failure_case):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    state = {"panels": set(), "wp_layout": False, "wp_menu": False, "tooltip": []}

    import play_runtime.vision_town_recording as mod

    monkeypatch.setattr(
        mod, "detect_ui_headers", lambda f: SimpleNamespace(visible_panels=set(state["panels"]))
    )
    monkeypatch.setattr(panels, "waypoint_layout", lambda f: state["wp_layout"])
    monkeypatch.setattr(story_travel, "waypoint_menu", lambda f: state["wp_menu"])
    monkeypatch.setattr(story_travel, "tooltip", lambda f, pt: list(state["tooltip"]))

    if failure_case == "unconfirmed_origin":
        log.write_text(_scene_line("CharacterSelect", base_ms - 1_000), encoding="utf-8")
    elif failure_case == "stale_existing_log":
        log.write_text(
            _scene_line("밀림 유적", base_ms - 20_000)
            + _scene_line("지구라트 야영지", base_ms - 5_000),
            encoding="utf-8",
        )
    else:
        log.write_text(_scene_line("지구라트 야영지", base_ms - 5_000), encoding="utf-8")

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        if failure_case == "unrelated_field":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 1_000))
            rec.observe(_frame(1), 5.0, "field", ["move_up"], [0.5, 0.5], utc_ms=base_ms + 1_500)
            assert _read_manifests(tmp_path) == []
            return

        # Open waypoint and click "밀림 유적"
        state["panels"] = {"waypoint"}
        state["wp_layout"] = True
        rec.observe(_frame(1), 10.0, "waypoint", [], [0.4, 0.4], utc_ms=base_ms)
        state["wp_menu"] = failure_case != "wrong_waypoint_menu_title"
        state["tooltip"] = ["밀림 유적"]
        rec.observe(_frame(2), 10.5, "waypoint", ["mouse_left"], [0.4, 0.4], utc_ms=base_ms + 500)

        state["panels"] = set()
        state["wp_layout"] = False
        state["wp_menu"] = False

        if failure_case == "unconfirmed_origin":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "stale_existing_log":
            # No new log line written after select
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "stale_log_timestamp":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms - 60_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "future_log_timestamp":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 30_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "spoofed_chat_log":
            ts = _fmt_log_ts(base_ms + 2_000)
            with log.open("a", encoding="utf-8") as fp:
                fp.write(f"{ts} 123 abc [INFO Client 1] #Troll: [SCENE] Set Source [밀림 유적]\n")
                fp.write(f"{ts} 123 abc [INFO Client 1] : [SCENE] Set Source [밀림 유적]\n")
                fp.write(f"{ts} 123 abc [INFO Client 1] : You have entered 밀림 유적.\n")
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "debug_log":
            ts = _fmt_log_ts(base_ms + 2_000)
            with log.open("a", encoding="utf-8") as fp:
                fp.write(f"{ts} 123 abc [DEBUG Client 1] [SCENE] Set Source [밀림 유적]\n")
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "destination_mismatch":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("들끓는 불모지", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "intermediate_wrong_zone":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("들끓는 불모지", base_ms + 1_500))
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "wrong_tab_ui_on_arrival":
            state["panels"] = {"inventory"}
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "wrong_waypoint_menu_title":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "regressed_t":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            assert rec.observe(_frame(3), 10.2, "field", [], None, utc_ms=base_ms + 2_500) == {}
            # Even a subsequent monotonic frame must not recover dropped transition
            rec.observe(_frame(4), 12.0, "field", [], None, utc_ms=base_ms + 3_000)
        elif failure_case == "reset_interruption":
            rec.reset()
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "other_ui_interruption":
            assert rec.observe(_frame(3), 11.0, "inventory", [], None, utc_ms=base_ms + 1_000) == {}
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 2_000))
            rec.observe(_frame(4), 12.0, "field", [], None, utc_ms=base_ms + 2_500)
        elif failure_case == "transition_timeout":
            with log.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line("밀림 유적", base_ms + 60_000))
            rec.observe(_frame(3), 70.5, "field", [], None, utc_ms=base_ms + 60_500)
        elif failure_case == "log_truncated_rotation":
            # Overwrite with a shorter log containing the destination -> reset invalidates
            log.write_text(_scene_line("밀림 유적", base_ms + 2_000), encoding="utf-8")
            rec.observe(_frame(3), 12.0, "field", [], None, utc_ms=base_ms + 2_500)

        all_rows = [row for _, rows in _read_manifests(tmp_path) for row in rows]
        assert not any(r["kind"] == "area_transition" for r in all_rows)
    finally:
        rec.close()


def test_slow_ocr_is_isolated_non_blocking_and_reset_discards_inflight(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 3_000), encoding="utf-8")

    started = threading.Event()
    release = threading.Event()

    def _slow_tooltip(frame, pt):
        started.set()
        release.wait(timeout=2.0)
        return ["밀림 유적"]

    _patch_ui(
        monkeypatch,
        visible_panels=("waypoint",),
        waypoint_layout_ok=True,
        waypoint_menu_fn=lambda f: True,
        tooltip_fn=_slow_tooltip,
    )

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        rec.observe(_frame(1), 1.0, "waypoint", [], [0.4, 0.4], utc_ms=base_ms)
        t0 = time.monotonic()
        rec.observe(_frame(2), 1.5, "waypoint", ["mouse_left"], [0.4, 0.4], utc_ms=base_ms + 500)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.15, f"observe blocked capture for {elapsed:.3f}s"
        assert started.wait(timeout=0.5)

        # Reset while OCR is still in flight -> result must be discarded!
        rec.reset()
        release.set()
        time.sleep(0.05)

        with log.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", base_ms + 2_000))
        _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)
        rec.observe(_frame(3), 3.0, "field", [], None, utc_ms=base_ms + 2_500)
        assert _read_manifests(tmp_path) == []
    finally:
        release.set()
        rec.close()


def test_slow_ocr_completes_later_and_links_transition(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 3_000), encoding="utf-8")

    release = threading.Event()

    def _slow_tooltip(frame, pt):
        release.wait(timeout=2.0)
        return ["밀림 유적"]

    state = {"panels": {"waypoint"}, "wp_layout": True}
    import play_runtime.vision_town_recording as mod

    monkeypatch.setattr(
        mod, "detect_ui_headers", lambda f: SimpleNamespace(visible_panels=set(state["panels"]))
    )
    monkeypatch.setattr(panels, "waypoint_layout", lambda f: state["wp_layout"])
    monkeypatch.setattr(story_travel, "waypoint_menu", lambda f: True)
    monkeypatch.setattr(story_travel, "tooltip", _slow_tooltip)

    rec = TownRecorder(tmp_path, log_path=log)
    try:
        rec.observe(_frame(1), 1.0, "waypoint", [], [0.4, 0.4], utc_ms=base_ms)
        rec.observe(_frame(2), 1.5, "waypoint", ["mouse_left"], [0.4, 0.4], utc_ms=base_ms + 500)
        assert _read_manifests(tmp_path) == []

        release.set()
        time.sleep(0.05)

        state["panels"] = set()
        state["wp_layout"] = False
        with log.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", base_ms + 2_000))
        m = rec.observe(_frame(3), 3.0, "field", [], None, utc_ms=base_ms + 2_500)
        assert m == {"zone": "밀림 유적", "target": "밀림 유적", "quest_target": None}

        sessions = _read_manifests(tmp_path)
        assert len(sessions) == 1
        assert [r["kind"] for r in sessions[0][1]] == [
            "waypoint_open",
            "waypoint_select",
            "area_transition",
        ]
    finally:
        release.set()
        rec.close()


def test_invalid_inputs_and_closed_recorder_are_safe(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    base_ms = 1_798_031_200_000
    log = tmp_path / "KakaoClient.txt"
    log.write_text(_scene_line("지구라트 야영지", base_ms - 2_000), encoding="utf-8")
    _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)

    rec = TownRecorder(tmp_path, log_path=log)
    assert rec.observe(np.zeros((100, 100, 3), np.uint8), 1.0, "town", ["move_up"], None, utc_ms=base_ms) == {}
    assert rec.observe(_frame(1), float("nan"), "town", ["move_up"], None, utc_ms=base_ms) == {}
    assert rec.observe(_frame(1), True, "town", ["move_up"], None, utc_ms=base_ms) == {}
    assert rec.observe(_frame(1), 1.0, "town", ["move_up"], None, utc_ms=-5) == {}
    rec.close()
    rec.close()  # idempotent
    assert rec.observe(_frame(1), 2.0, "town", ["move_up"], None, utc_ms=base_ms) == {}
    assert _read_manifests(tmp_path) == []


def test_fixed_single_arg_interface_default_utc_ms_and_partial_log_line(tmp_path, monkeypatch):
    from play_runtime.vision_town_recording import TownRecorder

    now_ms = int(time.time() * 1000)
    log = tmp_path / "KakaoClient.txt"
    chat_noise = (
        f"{_fmt_log_ts(now_ms - 6_000)} 111 aaa [INFO Client 9] "
        "@From SecretBuyerName: wtb mirror\n"
    )
    log.write_text(chat_noise + _scene_line("클리어펠 야영지", now_ms - 5_000), encoding="utf-8")

    # Verify TownRecorder(root) discovers log via existing app helpers (mocked to temp path)
    monkeypatch.setattr(goals, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(log_watcher, "find_poe2_log_file", lambda: log)
    _patch_ui(monkeypatch, visible_panels=(), waypoint_layout_ok=False)

    rec = TownRecorder(tmp_path)
    try:
        meta = rec.observe(_frame(1), 1.0, "town", ["move_right"], [0.6, 0.5])
        assert meta == {"zone": "클리어펠 야영지", "target": None, "quest_target": None}

        # Partial log line appended without newline should not break or lose the transition
        full_line = _scene_line("클리어펠", now_ms)
        half = len(full_line) // 2
        with log.open("a", encoding="utf-8") as fp:
            fp.write(full_line[:half])
        assert rec.observe(_frame(2), 1.5, "town", ["move_right"], [0.6, 0.5])["zone"] == "클리어펠 야영지"

        with log.open("a", encoding="utf-8") as fp:
            fp.write(full_line[half:])
        m_field = rec.observe(_frame(3), 2.0, "field", [], None)
        assert m_field == {"zone": "클리어펠", "target": None, "quest_target": None}

        # Verify no chat names or raw logs leaked to disk or tracker state
        sessions = _read_manifests(tmp_path)
        assert len(sessions) == 1
        manifest_text = (sessions[0][0] / "manifest.jsonl").read_text(encoding="utf-8")
        assert "SecretBuyerName" not in manifest_text
        assert "wtb mirror" not in manifest_text
        assert isinstance(sessions[0][1][0]["utc_ms"], int)
        assert sessions[0][1][0]["utc_ms"] > 0
        assert "SecretBuyerName" not in repr(rec._log._events)
    finally:
        rec.close()

