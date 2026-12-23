from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

import overlay_ui
from play_runtime import vision_town_goal
import quest_tracker_ocr
from quest_tracker_ocr import QuestTrackerWatcher
from win_utils import WindowRectInfo


def _make_crop(seed: int = 1, bar_y: int = 80) -> np.ndarray:
    img = np.full((340, 640, 3), 18, dtype=np.uint8)
    img[bar_y : bar_y + 28, 220 : 580] = (230, 220, 195)
    img[bar_y + 44 : bar_y + 64, 260 : 560] = (200 + (seed % 40), 210, 185)
    return img


def _make_full_frame(seed: int = 1, bar_y: int = 240) -> np.ndarray:
    img = np.full((720, 1280, 3), 18, dtype=np.uint8)
    img[bar_y : bar_y + 28, 920 : 1220] = (230, 220, 195)
    img[bar_y + 44 : bar_y + 64, 950 : 1210] = (200 + (seed % 40), 210, 185)
    return img


def _write_log(path: Path, lines: List[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _poe_rect(hwnd: int = 4242, minimized: bool = False, fg: bool = True) -> WindowRectInfo:
    return WindowRectInfo(
        hwnd=hwnd,
        title="Path of Exile 2",
        class_name="POEWindowClass",
        left=0,
        top=0,
        right=1280,
        bottom=720,
        width=1280,
        height=720,
        is_minimized=minimized,
        is_foreground=fg,
    )


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def overlay_win(qapp, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(overlay_ui, "load_user_state", lambda: {"guide_active": True})
    monkeypatch.setattr(overlay_ui, "save_user_state", lambda _st: None)
    monkeypatch.setattr(overlay_ui, "find_poe2_log_file", lambda _extra=None: None)
    monkeypatch.setattr(overlay_ui.updater, "check_for_update", lambda *a, **k: None)

    win = overlay_ui.Poe2OverlayWindow()
    for attr in (
        "log_timer",
        "hotkey_timer",
        "clip_timer",
        "hover_timer",
        "poe_timer",
        "passive_detect_timer",
        "gem_cutting_timer",
        "ai_nav_timer",
        "quest_tracker_timer",
        "stitched_map_ui_timer",
        "mcp_cmd_timer",
        "update_timer",
    ):
        timer = getattr(win, attr, None)
        if timer is not None:
            timer.stop()

    win.learning_page.root = tmp_path / "learning_root"
    win.learning_page.root.mkdir(parents=True, exist_ok=True)
    win.show_zone_tutorial = False

    yield win

    win._quitting = True
    win.close()
    qapp.processEvents()


class TestQuestTrackerWatcherRefreshAndStaleRejection:
    def test_same_ongoing_quest_refreshes_observed_without_duplicate_change_signal(self, monkeypatch) -> None:
        crop = _make_crop(seed=1)
        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        mono_now = [100.0]
        wall_now = [1_700_000_000.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_now[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_now[0])

        extract_calls = []
        changed_events = []
        observed_events = []

        def fake_extractor(_img: np.ndarray, _key: str):
            extract_calls.append(mono_now[0])
            return list(quests)

        watcher = QuestTrackerWatcher(extractor=fake_extractor, max_stale_sec=20.0)

        assert watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(extract_calls) == 1
        assert len(changed_events) == 1
        assert len(observed_events) == 1
        assert observed_events[0][1] == 1_700_000_000.0

        mono_now[0] = 108.0
        wall_now[0] = 1_700_000_008.0
        assert not watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(extract_calls) == 1
        assert len(changed_events) == 1
        assert len(observed_events) == 1

        mono_now[0] = 121.0
        wall_now[0] = 1_700_000_021.0
        assert watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(extract_calls) == 2
        assert len(changed_events) == 1
        assert len(observed_events) == 2
        assert observed_events[1][1] == 1_700_000_021.0
        assert observed_events[1][0] == quests

    def test_empty_ocr_notifies_observed_without_fixing_sig_or_triggering_change(self, monkeypatch) -> None:
        crop = _make_crop(seed=2)
        wall_now = [1_700_000_100.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_now[0])

        calls = []
        changed_events = []
        observed_events = []

        def flaky(_img: np.ndarray, _key: str):
            calls.append(1)
            if len(calls) == 1:
                return []
            return [{"title": "소집", "objective": "클리어펠로 이동하기"}]

        watcher = QuestTrackerWatcher(extractor=flaky, max_stale_sec=20.0)
        assert watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(changed_events) == 0
        assert observed_events == [([], 1_700_000_100.0)]

        wall_now[0] = 1_700_000_104.0
        assert watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(calls) == 2
        assert len(changed_events) == 1
        assert len(observed_events) == 2
        assert observed_events[1][0][0]["objective"] == "클리어펠로 이동하기"

    def test_transient_empty_ocr_clears_sig_for_immediate_republish_on_return(self, monkeypatch) -> None:
        crop_a = _make_crop(seed=4, bar_y=80)
        crop_blank = _make_crop(seed=5, bar_y=200)
        mono_now = [100.0]
        wall_now = [1_700_000_200.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_now[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_now[0])

        quest = [{"title": "소집", "objective": "클리어펠로 이동하기"}]
        mode = ["quest"]
        changed_events = []
        observed_events = []

        def extractor(_img: np.ndarray, _key: str):
            return list(quest) if mode[0] == "quest" else []

        watcher = QuestTrackerWatcher(extractor=extractor, max_stale_sec=20.0)
        assert watcher.process_frame(
            crop_a, "", changed_events.append, already_cropped=True, blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(changed_events) == 1
        assert len(observed_events) == 1

        mode[0] = "empty"
        mono_now[0] = 104.0
        wall_now[0] = 1_700_000_204.0
        assert watcher.process_frame(
            crop_blank, "", changed_events.append, already_cropped=True, blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert observed_events[-1] == ([], 1_700_000_204.0)

        mode[0] = "quest"
        mono_now[0] = 108.0
        wall_now[0] = 1_700_000_208.0
        assert watcher.process_frame(
            crop_a, "", changed_events.append, already_cropped=True, blocking=True,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert len(changed_events) == 1
        assert len(observed_events) == 3
        assert observed_events[-1] == (quest, 1_700_000_208.0)

    def test_reset_rejects_inflight_async_ocr_result(self) -> None:
        crop = _make_crop(seed=3)
        started = threading.Event()
        release = threading.Event()
        changed_events = []
        observed_events = []

        def slow_extractor(_img: np.ndarray, _key: str):
            started.set()
            release.wait(timeout=2.0)
            return [{"title": "수수께끼의 그늘", "objective": "그렐우드로 이동하기"}]

        watcher = QuestTrackerWatcher(extractor=slow_extractor, max_stale_sec=20.0)
        assert watcher.process_frame(
            crop,
            "",
            changed_events.append,
            already_cropped=True,
            blocking=False,
            on_quests_observed=lambda q, ts: observed_events.append((q, ts)),
        )
        assert started.wait(timeout=2.0)
        watcher.reset()
        release.set()

        deadline = time.monotonic() + 2.0
        while watcher._busy and time.monotonic() < deadline:
            time.sleep(0.01)

        assert changed_events == []
        assert observed_events == []
        assert watcher._last_sig is None
        assert watcher._last_success_ts == 0.0


class TestOverlayTownGoalPublishingAndInvalidation:
    def _configure_live_town(
        self,
        win: overlay_ui.Poe2OverlayWindow,
        tmp_path: Path,
        zone_name: str,
        *,
        hwnd: int = 4242,
        frame: Optional[np.ndarray] = None,
    ) -> Path:
        log_path = _write_log(
            tmp_path / "KakaoClient.txt",
            [f"2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [{zone_name}]"],
        )
        win._attach_log_file(log_path, emit_tutorial=False)
        win._last_poe_rect = _poe_rect(hwnd=hwnd)
        return log_path

    def test_publishes_verified_town_goal_while_recording_with_guide_off_and_updates_quest_guide_area(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        self._configure_live_town(win, tmp_path, "클리어펠 야영지")
        win.guide_active = False
        monkeypatch.setattr(win.learning_page, "is_recording", lambda: True)
        monkeypatch.setattr(win.learning_page, "is_training", lambda: False)
        monkeypatch.setattr(win.learning_page, "is_playing", lambda: False)

        now_ts = [1_700_000_500.0]
        monkeypatch.setattr(overlay_ui.time, "time", lambda: now_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: now_ts[0])

        quests = [
            {
                "title": "수수께끼의 그늘",
                "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기",
                "chat": "#secret user_token_123",
                "account_id": "ACC-SECRET",
            }
        ]
        win.quest_tracker_watcher = QuestTrackerWatcher(
            extractor=lambda _img, _k: list(quests),
            max_stale_sec=20.0,
        )

        frame = _make_full_frame(seed=10)
        orig_process = win.quest_tracker_watcher.process_frame

        def sync_process(*args, **kwargs):
            kwargs["blocking"] = True
            return orig_process(*args, **kwargs)

        monkeypatch.setattr(win.quest_tracker_watcher, "process_frame", sync_process)
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: True)
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: frame)

        before_buttons = len(win.in_app_quest_guide.findChildren(QtWidgets.QPushButton))
        before_checks = len(win.in_app_quest_guide.findChildren(QtWidgets.QCheckBox))
        before_tabs = len(win.nav_buttons)

        win._poll_quest_tracker()
        qapp.processEvents()

        goal_file = win.learning_page.root / "town_goal.json"
        assert goal_file.is_file()
        payload = json.loads(goal_file.read_text(encoding="utf-8"))
        assert payload == {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_500.0,
        }
        raw_text = goal_file.read_text(encoding="utf-8")
        assert "#secret" not in raw_text
        assert "ACC-SECRET" not in raw_text

        summary_text = win.in_app_quest_guide.lbl_route_summary.text()
        assert "클리어펠" in summary_text
        assert "그렐우드" in summary_text
        assert len(win.in_app_quest_guide.findChildren(QtWidgets.QPushButton)) == before_buttons
        assert len(win.in_app_quest_guide.findChildren(QtWidgets.QCheckBox)) == before_checks
        assert len(win.nav_buttons) == before_tabs

    def test_ongoing_same_quest_refreshes_inside_45s_and_never_extends_stale_cache(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        self._configure_live_town(win, tmp_path, "클리어펠 야영지")
        win.guide_active = False
        monkeypatch.setattr(win.learning_page, "is_playing", lambda: True)
        monkeypatch.setattr(win.learning_page, "is_recording", lambda: True)
        monkeypatch.setattr(win.learning_page, "is_training", lambda: False)

        mono_ts = [200.0]
        wall_ts = [1_700_001_000.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])

        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        changed_count = []
        win.active_quests_changed.connect(lambda q: changed_count.append(q))

        watcher = QuestTrackerWatcher(extractor=lambda _img, _k: list(quests), max_stale_sec=20.0)
        orig_process = watcher.process_frame
        monkeypatch.setattr(
            watcher,
            "process_frame",
            lambda *a, **k: orig_process(*a, **{**k, "blocking": True}),
        )
        win.quest_tracker_watcher = watcher

        frame = _make_full_frame(seed=11)
        capture_result = [frame]
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: True)
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: capture_result[0])

        goal_file = win.learning_page.root / "town_goal.json"

        win._poll_quest_tracker()
        qapp.processEvents()
        assert len(changed_count) == 1
        assert json.loads(goal_file.read_text(encoding="utf-8"))["observed_at"] == 1_700_001_000.0

        mono_ts[0] = 208.0
        wall_ts[0] = 1_700_001_008.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert json.loads(goal_file.read_text(encoding="utf-8"))["observed_at"] == 1_700_001_000.0

        mono_ts[0] = 221.0
        wall_ts[0] = 1_700_001_021.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert len(changed_count) == 1
        assert json.loads(goal_file.read_text(encoding="utf-8"))["observed_at"] == 1_700_001_021.0

        capture_result[0] = None
        mono_ts[0] = 267.0
        wall_ts[0] = 1_700_001_067.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()
        assert "대기" in win.in_app_quest_guide.lbl_route_summary.text()

    def test_invalidation_on_simulation_inactive_window_mismatch_and_no_evidence(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        log_path = self._configure_live_town(win, tmp_path, "클리어펠 야영지")

        wall_ts = [1_700_002_000.0]
        mono_ts = [300.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])

        ocr_output = [[{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]]
        watcher = QuestTrackerWatcher(extractor=lambda _img, _k: list(ocr_output[0]), max_stale_sec=20.0)
        orig_process = watcher.process_frame
        monkeypatch.setattr(
            watcher,
            "process_frame",
            lambda *a, **k: orig_process(*a, **{**k, "blocking": True}),
        )
        win.quest_tracker_watcher = watcher

        fg_active = [True]
        frame = _make_full_frame(seed=12)
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: fg_active[0])
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: frame)

        goal_file = win.learning_page.root / "town_goal.json"

        win._poll_quest_tracker()
        qapp.processEvents()
        assert goal_file.is_file()

        win._on_sim_zone_changed(0)
        qapp.processEvents()
        assert not goal_file.exists()
        assert "시뮬레이터" in win.in_app_quest_guide.lbl_route_summary.text()

        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()

        win._attach_log_file(log_path, emit_tutorial=False)
        wall_ts[0] += 5.0
        mono_ts[0] += 5.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert goal_file.is_file()

        fg_active[0] = False
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()
        assert "비활성" in win.in_app_quest_guide.lbl_route_summary.text()

        fg_active[0] = True
        wall_ts[0] += 5.0
        mono_ts[0] += 5.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert goal_file.is_file()

        _write_log(
            log_path,
            [
                "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]",
                "2026/04/01 12:01:00 200 [INFO Client 1] [SCENE] Set Source [클리어펠]",
            ],
        )
        wall_ts[0] += 5.0
        mono_ts[0] += 5.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()
        assert "불일치" in win.in_app_quest_guide.lbl_route_summary.text()

        _write_log(
            log_path,
            ["2026/04/01 12:02:00 300 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]"],
        )
        win._attach_log_file(log_path, emit_tutorial=False)
        ocr_output[0] = [{"title": "채팅", "objective": "#유저: 그렐우드로 이동하기"}]
        wall_ts[0] += 5.0
        mono_ts[0] += 5.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()
        assert "대기" in win.in_app_quest_guide.lbl_route_summary.text()

    def test_rejects_stale_async_callback_on_scene_or_active_window_change(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        log_path = self._configure_live_town(win, tmp_path, "클리어펠 야영지", hwnd=4242)

        wall_ts = [1_700_003_000.0]
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: True)

        goal_file = win.learning_page.root / "town_goal.json"
        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]

        stale_token = win._quest_scene_token
        _write_log(
            log_path,
            ["2026/04/01 12:05:00 400 [INFO Client 1] [SCENE] Set Source [클리어펠]"],
        )
        win._poll_log()
        qapp.processEvents()
        assert win.current_zone_name == "클리어펠"

        win._on_quest_observation_ready(
            stale_token,
            4242,
            "클리어펠 야영지",
            str(log_path),
            quests,
            wall_ts[0],
            "클리어펠 야영지",
        )
        assert not goal_file.exists()

        _write_log(
            log_path,
            ["2026/04/01 12:06:00 500 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]"],
        )
        win._poll_log()
        qapp.processEvents()
        current_token = win._quest_scene_token
        win._last_poe_rect = _poe_rect(hwnd=9999)

        win._on_quest_observation_ready(
            current_token,
            4242,
            "클리어펠 야영지",
            str(log_path),
            quests,
            wall_ts[0],
            "클리어펠 야영지",
        )
        assert not goal_file.exists()

        win._last_poe_rect = _poe_rect(hwnd=4242)
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: False)
        win._on_quest_observation_ready(
            win._quest_scene_token,
            4242,
            "클리어펠 야영지",
            str(log_path),
            quests,
            wall_ts[0],
            "클리어펠 야영지",
        )
        assert not goal_file.exists()

    def test_game_field_town_transitions_invalidate_and_republish_only_on_fresh_ocr(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        log_path = self._configure_live_town(win, tmp_path, "클리어펠 야영지")

        mono_ts = [400.0]
        wall_ts = [1_700_004_000.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])

        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        watcher = QuestTrackerWatcher(extractor=lambda _img, _k: list(quests), max_stale_sec=20.0)
        orig_process = watcher.process_frame
        monkeypatch.setattr(
            watcher,
            "process_frame",
            lambda *a, **k: orig_process(*a, **{**k, "blocking": True}),
        )
        win.quest_tracker_watcher = watcher

        frame = _make_full_frame(seed=15)
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: True)
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: frame)

        goal_file = win.learning_page.root / "town_goal.json"

        win._poll_quest_tracker()
        qapp.processEvents()
        assert json.loads(goal_file.read_text(encoding="utf-8"))["zone"] == "클리어펠 야영지"
        assert json.loads(goal_file.read_text(encoding="utf-8"))["target"] == "클리어펠"

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write("2026/04/01 12:01:00 200 [INFO Client 1] [SCENE] Set Source [클리어펠]\n")
        win._poll_log()
        qapp.processEvents()
        assert not goal_file.exists()

        mono_ts[0] += 4.0
        wall_ts[0] += 4.0
        win._poll_quest_tracker()
        qapp.processEvents()
        field_goal = json.loads(goal_file.read_text(encoding="utf-8"))
        assert field_goal["zone"] == "클리어펠"
        assert field_goal["target"] == "그렐우드"
        assert field_goal["quest_target"] == "그렐우드"

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write("2026/04/01 12:02:00 300 [INFO Client 1] [SCENE] Set Source [그렐우드]\n")
        win._poll_log()
        qapp.processEvents()
        assert not goal_file.exists()

        mono_ts[0] += 4.0
        wall_ts[0] += 4.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write("2026/04/01 12:03:00 400 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]\n")
        win._poll_log()
        qapp.processEvents()
        assert not goal_file.exists()

        mono_ts[0] += 4.0
        wall_ts[0] += 4.0
        win._poll_quest_tracker()
        qapp.processEvents()
        town_goal = json.loads(goal_file.read_text(encoding="utf-8"))
        assert town_goal["zone"] == "클리어펠 야영지"
        assert town_goal["target"] == "클리어펠"
        assert town_goal["quest_target"] == "그렐우드"

    def test_bounded_log_read_overhead_on_steady_polls(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        self._configure_live_town(win, tmp_path, "클리어펠 야영지")

        mono_ts = [500.0]
        wall_ts = [1_700_005_000.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])

        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        watcher = QuestTrackerWatcher(extractor=lambda _img, _k: list(quests), max_stale_sec=20.0)
        orig_process = watcher.process_frame
        monkeypatch.setattr(
            watcher,
            "process_frame",
            lambda *a, **k: orig_process(*a, **{**k, "blocking": True}),
        )
        win.quest_tracker_watcher = watcher

        frame = _make_full_frame(seed=20)
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: True)
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: frame)

        latest_calls = []
        orig_latest = vision_town_goal.latest_zone

        def spy_latest(path, zones):
            latest_calls.append(path)
            return orig_latest(path, zones)

        monkeypatch.setattr(vision_town_goal, "latest_zone", spy_latest)

        win._poll_quest_tracker()
        qapp.processEvents()
        assert len(latest_calls) == 1

        for step in (4.0, 8.0, 12.0, 16.0):
            mono_ts[0] = 500.0 + step
            wall_ts[0] = 1_700_005_000.0 + step
            win._poll_quest_tracker()
            qapp.processEvents()

        assert len(latest_calls) == 1

    def test_poll_poe2_window_inactive_and_log_session_end_invalidate_goal(
        self,
        overlay_win,
        qapp,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        win = overlay_win
        log_path = self._configure_live_town(win, tmp_path, "클리어펠 야영지", hwnd=4242)

        mono_ts = [600.0]
        wall_ts = [1_700_006_000.0]
        monkeypatch.setattr(quest_tracker_ocr.time, "monotonic", lambda: mono_ts[0])
        monkeypatch.setattr(quest_tracker_ocr.time, "time", lambda: wall_ts[0])
        monkeypatch.setattr(overlay_ui.time, "time", lambda: wall_ts[0])

        quests = [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        watcher = QuestTrackerWatcher(extractor=lambda _img, _k: list(quests), max_stale_sec=20.0)
        orig_process = watcher.process_frame
        monkeypatch.setattr(
            watcher,
            "process_frame",
            lambda *a, **k: orig_process(*a, **{**k, "blocking": True}),
        )
        win.quest_tracker_watcher = watcher

        frame = _make_full_frame(seed=25)
        fg_state = [True]
        win_state = [_poe_rect(hwnd=4242, minimized=False, fg=True)]
        monkeypatch.setattr(overlay_ui, "find_poe2_window", lambda exclude_hwnd=0: win_state[0])
        monkeypatch.setattr(win, "_is_poe2_active_foreground", lambda: fg_state[0])
        monkeypatch.setattr(overlay_ui, "get_client_rect_physical", lambda _h: (0, 0, 1280, 720))
        monkeypatch.setattr(overlay_ui, "capture_rect_physical_bgr", lambda *a, **k: frame)

        goal_file = win.learning_page.root / "town_goal.json"

        win._poll_poe2_window()
        win._poll_quest_tracker()
        qapp.processEvents()
        assert goal_file.is_file()

        fg_state[0] = False
        win._poll_poe2_window()
        qapp.processEvents()
        assert not goal_file.exists()

        fg_state[0] = True
        wall_ts[0] += 5.0
        mono_ts[0] += 5.0
        win._poll_poe2_window()
        win._poll_quest_tracker()
        qapp.processEvents()
        assert goal_file.is_file()

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write("2026/04/01 12:10:00 700 [INFO Client 1] [SCENE] Set Source [login]\n")
        wall_ts[0] += 4.0
        mono_ts[0] += 4.0
        win._poll_quest_tracker()
        qapp.processEvents()
        assert not goal_file.exists()

