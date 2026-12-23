from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import types

import cv2
import numpy as np
import pytest

import log_watcher
from play_runtime import panels, poe2_quest_goal_matcher as goals, story_travel
from play_runtime.vision_activity_recorder import ActivityRecorder
import play_runtime.vision_town_recording as town_mod
from play_runtime.vision_town_recording import TownRecorder
import ui_header_detector


_TITLE_WAYPOINT_BGR = (35, 195, 225)
_TITLE_WORLD_BGR = (210, 140, 45)
_TITLE_SOCIAL_BGR = (195, 65, 205)
_TOOLTIP_JUNGLE_BGR = (55, 215, 195)
_ALLOWED_EVIDENCE_ROIS = (
    (21, 42, 415, 546),
    (26, 39, 606, 619),
    (47, 59, 420, 540),
    (161, 172, 930, 941),
    (192, 203, 930, 941),
    (223, 234, 930, 941),
    (254, 265, 930, 941),
    (286, 297, 930, 941),
    (317, 328, 930, 941),
    (348, 359, 930, 941),
)


def _allowed_evidence_mask() -> np.ndarray:
    mask = np.zeros((576, 960), dtype=bool)
    for y0, y1, x0, x1 in _ALLOWED_EVIDENCE_ROIS:
        mask[y0:y1, x0:x1] = True
    return mask


def _fmt_log_ts(utc_ms: int) -> str:
    return datetime.fromtimestamp(utc_ms / 1000.0).strftime("%Y/%m/%d %H:%M:%S")


def _scene_line(zone_name: str, utc_ms: int, pid: int = 4242) -> str:
    return (
        f"{_fmt_log_ts(utc_ms)} 532340375 775ae813 "
        f"[INFO Client {pid}] [SCENE] Set Source [{zone_name}]\n"
    )


def _paint_privacy_sentinels(frame: np.ndarray) -> None:
    frame[:18, 20:300] = (240, 35, 35)
    frame[100:220, 20:170] = (35, 235, 45)
    frame[250:370, 30:180] = (235, 210, 40)
    frame[360:460, 240:420] = (210, 195, 55)
    frame[480:540, 60:260] = (220, 175, 45)
    frame[100:155, 810:920] = (225, 45, 225)
    frame[562:575, 460:720] = (45, 220, 235)


def _draw_close_x(frame: np.ndarray, x: int = 612, y: int = 32) -> None:
    frame[y - 6 : y + 7, x - 6 : x + 7] = (15, 25, 190)


def _draw_waypoint_tabs_and_icons(frame: np.ndarray) -> None:
    for x in (438, 480, 521):
        x0 = x - 16
        x1 = x + 17
        frame[47:50, x0:x1] = (60, 60, 60)
        frame[50:56, x0:x1] = (40, 40, 40)
        frame[56:59, x0:x1] = (20, 20, 20)
        frame[51:55, x0 + 12 : x0 + 21] = (140, 140, 140)
    for y in (166, 197, 228, 259, 291, 322, 353):
        if y == 228:
            frame[y - 5 : y + 6, 930:941] = (150, 125, 80)
        else:
            frame[y - 5 : y + 6, 930:941] = (70, 120, 140)


def _make_base_frame(seed: int = 0) -> np.ndarray:
    frame = np.full((576, 960, 3), 38, dtype=np.uint8)
    _paint_privacy_sentinels(frame)
    x0 = 490 + (seed * 19) % 210
    frame[280:360, x0 : x0 + 70] = (
        (60 + seed * 29) % 255,
        (110 + seed * 17) % 255,
        (150 + seed * 13) % 255,
    )
    return frame


def _make_waypoint_frame(
    seed: int = 0,
    *,
    title_bgr: tuple[int, int, int] = _TITLE_WAYPOINT_BGR,
    include_layout: bool = True,
    close_x: int = 612,
    extra_social: bool = False,
    tooltip_point: tuple[int, int] | None = None,
    with_chat: bool = False,
) -> np.ndarray:
    frame = _make_base_frame(seed)
    if close_x == 612:
        frame[24:40, 430:530] = title_bgr
        _draw_close_x(frame, 612, 32)
        if include_layout:
            _draw_waypoint_tabs_and_icons(frame)
    else:
        src = np.full((576, 960, 3), 38, dtype=np.uint8)
        src[24:40, 430:530] = title_bgr
        _draw_close_x(src, 612, 32)
        if include_layout:
            _draw_waypoint_tabs_and_icons(src)
        margin = round(480 * (1.0 - 520.0 / 576.0))
        scaled_w = 960 - 2 * margin
        frame[:64, margin:-margin] = cv2.resize(src[:64], (scaled_w, 64), interpolation=cv2.INTER_AREA)
        if include_layout:
            frame[150:370, 925:945] = src[150:370, 925:945]
    if extra_social:
        frame[24:40, 220:320] = _TITLE_SOCIAL_BGR
    if tooltip_point is not None:
        tx, ty = tooltip_point
        frame[ty - 14 : ty + 14, tx - 30 : tx + 30] = _TOOLTIP_JUNGLE_BGR
    if with_chat:
        frame[418:442, 16:360] = 45
        frame[418:420, 16:360] = 160
        frame[440:442, 16:360] = 160
    return frame


def _color_present(patch: np.ndarray, bgr: tuple[int, int, int], min_pixels: int = 120) -> bool:
    if patch.size == 0:
        return False
    target = np.array(bgr, dtype=np.int16)
    diff = np.abs(patch.astype(np.int16) - target)
    matches = (diff[:, :, 0] <= 22) & (diff[:, :, 1] <= 22) & (diff[:, :, 2] <= 22)
    return int(matches.sum()) >= min_pixels


def _read_town_manifests(root: Path) -> list[tuple[Path, list[dict]]]:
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


def _read_activity_manifest(rec: ActivityRecorder) -> list[dict]:
    manifest = rec.folder / "manifest.jsonl"
    if not manifest.is_file():
        return []
    return [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _decode_jpg(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _assert_frame_privacy_masked(img: np.ndarray, *, decoded_jpeg: bool = False) -> None:
    assert img.shape == (576, 960, 3)
    if decoded_jpeg:
        assert not img[:94, :].any()
        assert int(img[:96, :].max()) <= 8
        assert not img[:254, :190].any()
        assert int(img[:256, :192].max()) <= 8
        assert not img[242:, :446].any()
        assert int(img[240:, :448].max()) <= 8
        assert not img[98:238, 802:].any()
        assert int(img[96:240, 800:].max()) <= 8
    else:
        assert not img[:96, :].any()
        assert not img[:256, :192].any()
        assert not img[240:, :448].any()
        assert not img[96:240, 800:].any()


@pytest.fixture(autouse=True)
def _isolate_offline(monkeypatch):
    def _forbid(*args, **kwargs):
        raise AssertionError("Offline synthetic test must not call real log/OCR")

    monkeypatch.setattr(goals, "find_poe2_log_path", _forbid)
    monkeypatch.setattr(log_watcher, "find_poe2_log_file", _forbid)
    monkeypatch.setattr(panels, "passive_text", _forbid)
    monkeypatch.setattr(panels, "_map_title", _forbid)
    monkeypatch.setattr(story_travel, "_last_title", (None, None))


def _install_pixel_detectors(monkeypatch, log_path: Path, *, ocr_calls: list | None = None, slow_event: threading.Event | None = None, ocr_started: threading.Event | None = None):
    monkeypatch.setattr(goals, "find_poe2_log_path", lambda: log_path)
    monkeypatch.setattr(log_watcher, "find_poe2_log_file", lambda: log_path)

    def _detect_headers(frame: np.ndarray):
        visible = set()
        if isinstance(frame, np.ndarray) and frame.shape == (576, 960, 3):
            title_band = frame[21:42, 415:546]
            if _color_present(title_band, _TITLE_WAYPOINT_BGR):
                visible.add("waypoint")
            if _color_present(title_band, _TITLE_WORLD_BGR):
                visible.add("world")
            if _color_present(frame[21:42, 210:330], _TITLE_SOCIAL_BGR):
                visible.add("social")
        return SimpleNamespace(visible_panels=visible)

    def _map_title(frame: np.ndarray, title: str) -> bool:
        if ocr_calls is not None:
            ocr_calls.append(("map_title", title))
        if ocr_started is not None:
            ocr_started.set()
        if slow_event is not None:
            slow_event.wait(timeout=2.0)
        if frame is None or frame.shape != (576, 960, 3):
            return False
        if not panels.close_point(frame, 612, 32):
            return False
        crop = frame[21:42, 415:546]
        if title == "순간이동":
            return _color_present(crop, _TITLE_WAYPOINT_BGR)
        if title in ("세계", "세계지도"):
            return _color_present(crop, _TITLE_WORLD_BGR)
        return False

    def _passive_text(patch: np.ndarray):
        if ocr_calls is not None:
            ocr_calls.append(("tooltip", patch.shape))
        if _color_present(patch, _TOOLTIP_JUNGLE_BGR, min_pixels=80):
            h, w = patch.shape[:2]
            return [
                {"text": "밀림 유적", "x": max(0, w // 2 - 20), "y": max(0, h // 2 - 6), "w": 40, "h": 12},
                {"text": "RAW_OCR_SECRET_NOISE", "x": 4, "y": 4, "w": 60, "h": 10},
            ]
        return []

    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", _detect_headers)
    monkeypatch.setattr(town_mod, "detect_ui_headers", _detect_headers)
    monkeypatch.setattr(story_travel, "detect_ui_headers", _detect_headers)
    monkeypatch.setattr(panels, "_map_title", _map_title)
    monkeypatch.setattr(panels, "passive_text", _passive_text)


def test_activity_to_town_full_waypoint_transition_and_privacy_invariants(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        f"{_fmt_log_ts(base_ms - 6_000)} 111 aaa [INFO Client 9] @From SecretPlayer: wtb mirror\n"
        + _scene_line("지구라트 야영지", base_ms - 5_000),
        encoding="utf-8",
    )
    (tmp_path / "town_goal.json").write_text(
        json.dumps(
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "observed_at": datetime.fromtimestamp((base_ms - 4_000) / 1000.0, tz=timezone.utc).isoformat(),
                "quest_target": "아자크 습지대",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ocr_calls: list = []
    _install_pixel_detectors(monkeypatch, log_path, ocr_calls=ocr_calls)

    observed_by_town: list[tuple[str, bool, object]] = []
    allowed_mask = _allowed_evidence_mask()
    orig_observe = TownRecorder.observe

    def _spy_observe(self, frame, t, kind, actions, cursor, *, utc_ms=None, **kwargs):
        _assert_frame_privacy_masked(frame)
        ev = kwargs.get("waypoint_evidence")
        if ev is not None:
            assert hasattr(ev, "canvas")
            assert not ev.canvas[~allowed_mask].any()
        observed_by_town.append((kind, ev is not None, list(actions)))
        return orig_observe(self, frame, t, kind, actions, cursor, utc_ms=utc_ms, **kwargs)

    monkeypatch.setattr(TownRecorder, "observe", _spy_observe)

    rec = ActivityRecorder(tmp_path)
    try:
        f_town = _make_base_frame(1)
        f_town_copy = f_town.copy()
        r_town = rec.observe(f_town, 10.0, "town", ["move_up"], [0.55, 0.50], utc_ms=base_ms)
        np.testing.assert_array_equal(f_town, f_town_copy)
        assert r_town is not None
        assert r_town["zone"] == "지구라트 야영지"
        assert r_town["quest_target"] == "아자크 습지대"
        assert ocr_calls == []

        f_open = _make_waypoint_frame(2)
        r_open = rec.observe(f_open, 12.0, "waypoint", [], [0.62, 0.36], utc_ms=base_ms + 2_000)
        assert r_open is not None
        assert r_open["zone"] == "지구라트 야영지"
        assert r_open["target"] is None
        assert ocr_calls == []
        assert len(_read_town_manifests(tmp_path)[0][1]) == 1

        f_click = _make_waypoint_frame(3, tooltip_point=(595, 207))
        r_click = rec.observe(f_click, 12.5, "waypoint", ["mouse_left"], [0.62, 0.36], utc_ms=base_ms + 2_500)
        assert r_click is not None
        assert r_click["zone"] == "지구라트 야영지"
        assert r_click["target"] == "밀림 유적"
        assert r_click["quest_target"] == "아자크 습지대"
        ocr_count_after_click = len(ocr_calls)
        assert ocr_count_after_click >= 2

        f_held = _make_waypoint_frame(4, tooltip_point=(595, 207))
        rec.observe(f_held, 12.7, "waypoint", ["mouse_left"], [0.62, 0.36], utc_ms=base_ms + 2_700)
        assert len(ocr_calls) == ocr_count_after_click

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("(null)", base_ms + 3_000))
        rec.observe(_make_base_frame(5), 13.0, "transition", [], None, utc_ms=base_ms + 3_000)

        arrival_log_ms = base_ms + 4_000
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", arrival_log_ms))
        rec.observe(_make_base_frame(6), 14.0, "transition", [], None, utc_ms=base_ms + 4_100)

        r_field = rec.observe(_make_base_frame(7), 15.2, "field", ["move_up"], [0.55, 0.50], utc_ms=base_ms + 5_200)
        assert r_field is not None
        assert r_field["zone"] == "밀림 유적"
        assert r_field["target"] == "밀림 유적"

        town_sessions = _read_town_manifests(tmp_path)
        assert len(town_sessions) == 1
        town_dir, town_rows = town_sessions[0]
        assert [r["kind"] for r in town_rows] == [
            "town_move",
            "waypoint_open",
            "waypoint_select",
            "area_transition",
        ]
        tr = town_rows[3]
        assert tr["verified"] is True
        assert tr["from_zone"] == "지구라트 야영지"
        assert tr["zone"] == "밀림 유적"
        assert tr["target"] == "밀림 유적"
        assert tr["open_t"] == 12.0
        assert tr["select_t"] == 12.5
        assert tr["log_utc_ms"] == arrival_log_ms
        assert tr["actions"] == []

        for row in town_rows:
            img = _decode_jpg(town_dir / row["frame"])
            _assert_frame_privacy_masked(img, decoded_jpeg=True)
            if row["kind"] in ("waypoint_open", "waypoint_select"):
                assert not img[560:, :].any()

        act_rows = _read_activity_manifest(rec)
        assert act_rows
        for row in act_rows:
            img = _decode_jpg(rec.folder / row["frame"])
            _assert_frame_privacy_masked(img, decoded_jpeg=True)

        town_text = (town_dir / "manifest.jsonl").read_text(encoding="utf-8")
        act_text = (rec.folder / "manifest.jsonl").read_text(encoding="utf-8")
        for secret in ("RAW_OCR_SECRET_NOISE", "SecretPlayer", "wtb mirror", "Set Source"):
            assert secret not in town_text
            assert secret not in act_text

        assert [item[1] for item in observed_by_town] == [False, True, True, True, False, False, False]
    finally:
        rec.close()


def test_scaled_520_header_close_point_waypoint_transition_succeeds(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(_scene_line("지구라트 야영지", base_ms - 4_000), encoding="utf-8")
    _install_pixel_detectors(monkeypatch, log_path)

    rec = ActivityRecorder(tmp_path)
    try:
        rec.observe(_make_waypoint_frame(1, close_x=599), 10.0, "waypoint", [], [0.62, 0.36], utc_ms=base_ms)
        rec.observe(
            _make_waypoint_frame(2, close_x=599, tooltip_point=(595, 207)),
            10.5,
            "waypoint",
            ["mouse_left"],
            [0.62, 0.36],
            utc_ms=base_ms + 500,
        )
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", base_ms + 2_000))
        r_arr = rec.observe(_make_base_frame(3), 12.0, "field", ["move_up"], [0.55, 0.50], utc_ms=base_ms + 2_200)
        assert r_arr is not None
        assert r_arr["zone"] == "밀림 유적"
        assert r_arr["target"] == "밀림 유적"
        town_sessions = _read_town_manifests(tmp_path)
        assert len(town_sessions) == 1
        assert [r["kind"] for r in town_sessions[0][1]] == [
            "waypoint_open",
            "waypoint_select",
            "area_transition",
        ]
    finally:
        rec.close()


def test_async_slow_ocr_non_blocking_click_only_and_completes_transition(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(_scene_line("지구라트 야영지", base_ms - 3_000), encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    ocr_calls: list = []
    _install_pixel_detectors(monkeypatch, log_path, ocr_calls=ocr_calls, slow_event=release, ocr_started=started)

    rec = ActivityRecorder(tmp_path)
    try:
        rec.observe(_make_waypoint_frame(1), 1.0, "waypoint", [], [0.62, 0.36], utc_ms=base_ms)
        assert ocr_calls == []

        t0 = time.monotonic()
        rec.observe(
            _make_waypoint_frame(2, tooltip_point=(595, 207)),
            1.5,
            "waypoint",
            ["mouse_left"],
            [0.62, 0.36],
            utc_ms=base_ms + 500,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.15
        assert started.wait(timeout=0.5)
        assert _read_town_manifests(tmp_path) == []

        release.set()
        time.sleep(0.06)

        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(_scene_line("밀림 유적", base_ms + 2_000))
        r_field = rec.observe(_make_base_frame(3), 3.0, "field", [], None, utc_ms=base_ms + 2_500)
        assert r_field is not None
        assert r_field["zone"] == "밀림 유적"
        assert r_field["target"] == "밀림 유적"

        town_sessions = _read_town_manifests(tmp_path)
        assert len(town_sessions) == 1
        assert [r["kind"] for r in town_sessions[0][1]] == [
            "waypoint_open",
            "waypoint_select",
            "area_transition",
        ]
    finally:
        release.set()
        rec.close()


@pytest.mark.parametrize(
    "case",
    [
        "fake_missing_layout",
        "world_header",
        "world_title_ocr",
        "social_panel",
        "chat_box_visible",
        "tooltip_inside_privacy_zone",
        "log_mismatch",
        "stale_log_no_new_entry",
        "unsupported_action",
    ],
)
def test_blocks_fake_world_social_chat_masked_tooltip_log_mismatch_and_unsupported_actions(tmp_path, monkeypatch, case):
    base_ms = 1_798_031_200_000
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(_scene_line("지구라트 야영지", base_ms - 4_000), encoding="utf-8")
    _install_pixel_detectors(monkeypatch, log_path)

    rec = ActivityRecorder(tmp_path)
    try:
        if case == "fake_missing_layout":
            open_f = _make_waypoint_frame(1, include_layout=False)
            click_f = _make_waypoint_frame(2, include_layout=False, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "world_header":
            open_f = _make_waypoint_frame(1, title_bgr=_TITLE_WORLD_BGR)
            click_f = _make_waypoint_frame(2, title_bgr=_TITLE_WORLD_BGR, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "world_title_ocr":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, tooltip_point=(595, 207))
            orig_map_title = panels._map_title
            monkeypatch.setattr(
                panels,
                "_map_title",
                lambda f, t: True if t == "세계" else (False if t == "순간이동" else orig_map_title(f, t)),
            )
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "social_panel":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, extra_social=True, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "chat_box_visible":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, with_chat=True, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "tooltip_inside_privacy_zone":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, tooltip_point=(288, 346))
            cursor = [0.30, 0.60]
            actions = ["mouse_left"]
            dest_log = "밀림 유적"
        elif case == "log_mismatch":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = "들끓는 불모지"
        elif case == "stale_log_no_new_entry":
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left"]
            dest_log = None
        else:
            open_f = _make_waypoint_frame(1)
            click_f = _make_waypoint_frame(2, tooltip_point=(595, 207))
            cursor = [0.62, 0.36]
            actions = ["mouse_left", "Enter"]
            dest_log = "밀림 유적"

        rec.observe(open_f, 10.0, "waypoint", [], cursor, utc_ms=base_ms)
        click_res = rec.observe(click_f, 10.5, "waypoint", actions, cursor, utc_ms=base_ms + 500)
        if case in ("social_panel", "chat_box_visible", "unsupported_action"):
            assert click_res is None

        if dest_log is not None:
            with log_path.open("a", encoding="utf-8") as fp:
                fp.write(_scene_line(dest_log, base_ms + 2_000))

        rec.observe(_make_base_frame(3), 12.0, "field", ["move_up"], [0.55, 0.50], utc_ms=base_ms + 2_200)

        all_town_rows = [row for _, rows in _read_town_manifests(tmp_path) for row in rows]
        assert not any(r["kind"] == "area_transition" for r in all_town_rows)
        if case in (
            "fake_missing_layout",
            "world_header",
            "world_title_ocr",
            "social_panel",
            "chat_box_visible",
            "tooltip_inside_privacy_zone",
            "unsupported_action",
        ):
            assert all_town_rows == []
    finally:
        rec.close()


def test_direct_town_recorder_rejects_tampered_or_unmasked_evidence_and_legacy_mock_compatible(tmp_path, monkeypatch):
    base_ms = 1_798_031_200_000
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(_scene_line("지구라트 야영지", base_ms - 4_000), encoding="utf-8")
    _install_pixel_detectors(monkeypatch, log_path)

    wp_unmasked = _make_waypoint_frame(1, tooltip_point=(595, 207))
    masked_blank = np.zeros((576, 960, 3), dtype=np.uint8)

    rec_town = TownRecorder(tmp_path, log_path=log_path)
    try:
        assert rec_town.observe(masked_blank, 1.0, "waypoint", [], [0.62, 0.36], utc_ms=base_ms, waypoint_evidence=True) == {}
        assert rec_town.observe(masked_blank, 1.1, "waypoint", [], [0.62, 0.36], utc_ms=base_ms + 100, waypoint_evidence={"fake": 1}) == {}
        assert rec_town.observe(masked_blank, 1.2, "waypoint", [], [0.62, 0.36], utc_ms=base_ms + 200, waypoint_evidence=wp_unmasked) == {}

        ev_cls = getattr(town_mod, "WaypointEvidence", None)
        assert ev_cls is not None
        tampered_canvas = town_mod.build_waypoint_evidence(wp_unmasked, frozenset({"waypoint"})).canvas.copy()
        tampered_canvas[120, 120] = (1, 1, 1)
        assert rec_town.observe(masked_blank, 1.3, "waypoint", [], [0.62, 0.36], utc_ms=base_ms + 300, waypoint_evidence=ev_cls(canvas=tampered_canvas)) == {}

        valid_ev = town_mod.build_waypoint_evidence(wp_unmasked, frozenset({"waypoint"}))
        assert valid_ev is not None
        assert rec_town.observe(masked_blank, 1.4, "town", ["move_up"], [0.55, 0.50], utc_ms=base_ms + 400, waypoint_evidence=valid_ev) == {}
        assert _read_town_manifests(tmp_path) == []
    finally:
        rec_town.close()

    legacy_calls = []

    class LegacyMockTownRecorder:
        def __init__(self, root):
            self.root = root

        def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
            _assert_frame_privacy_masked(frame)
            legacy_calls.append((kind, t, utc_ms))
            return {"zone": "지구라트 야영지", "target": None, "quest_target": None}

    fake_mod = types.ModuleType("play_runtime.vision_town_recording")
    fake_mod.TownRecorder = LegacyMockTownRecorder
    prev = sys.modules.get("play_runtime.vision_town_recording")
    sys.modules["play_runtime.vision_town_recording"] = fake_mod
    try:
        rec_act = ActivityRecorder(tmp_path / "legacy")
        try:
            row = rec_act.observe(wp_unmasked, 2.0, "waypoint", [], [0.62, 0.36], utc_ms=base_ms + 500)
            assert row is not None
            assert row["zone"] == "지구라트 야영지"
        finally:
            rec_act.close()
    finally:
        if prev is None:
            sys.modules.pop("play_runtime.vision_town_recording", None)
        else:
            sys.modules["play_runtime.vision_town_recording"] = prev

    assert legacy_calls == [("waypoint", 2.0, base_ms + 500)]
