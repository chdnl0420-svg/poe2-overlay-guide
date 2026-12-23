import json
from pathlib import Path
import re
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from play_runtime.vision_activity_recorder import (
    ALLOWED_ACTIONS,
    ALLOWED_KINDS,
    ActivityRecorder,
)


_UUID_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_EXPECTED_MANIFEST_KEYS = frozenset({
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


def _make_safe_frame(fill=90):
    return np.full((576, 960, 3), fill, dtype=np.uint8)


def _draw_chat_box(frame):
    out = frame.copy()
    out[418:442, 16:360] = 45
    out[418:420, 16:360] = 160
    out[440:442, 16:360] = 160
    return out


def _draw_pause_menu(frame):
    out = frame.copy()
    out[140:260, 408:552] = 20
    out[139:141, 408:552] = 180
    out[259:261, 408:552] = 180
    return out


def _read_manifest(recorder):
    path = recorder.folder / "manifest.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_saved_frame(recorder, rel_path):
    data = np.fromfile(str(recorder.folder / rel_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class _FakeTownModule:
    def __init__(self, town_cls):
        self.module = types.ModuleType("play_runtime.vision_town_recording")
        self.module.TownRecorder = town_cls

    def __enter__(self):
        self._prev = sys.modules.get("play_runtime.vision_town_recording")
        sys.modules["play_runtime.vision_town_recording"] = self.module
        return self.module

    def __exit__(self, exc_type, exc, tb):
        if self._prev is None:
            sys.modules.pop("play_runtime.vision_town_recording", None)
        else:
            sys.modules["play_runtime.vision_town_recording"] = self._prev


class VisionActivityRecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        find_log_patcher = patch(
            "play_runtime.vision_town_recording._find_log_path",
            return_value=None,
        )
        find_log_patcher.start()
        self.addCleanup(find_log_patcher.stop)

    def _clean_headers(self):
        state = MagicMock()
        state.visible_panels = set()
        return patch("ui_header_detector.detect_ui_headers", return_value=state)

    def test_schema_storage_layout_and_all_allowed_kinds(self):
        expected_kinds = {
            "inventory",
            "stash",
            "vendor",
            "passive",
            "skill",
            "quest",
            "map",
            "death",
            "transition",
            "field",
            "town",
            "hideout",
            "waypoint",
            "observation",
        }
        self.assertEqual(ALLOWED_KINDS, expected_kinds)

        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            self.assertEqual(rec.folder.parent, self.root / "activity_recordings")
            self.assertRegex(rec.folder.name, _UUID_HEX32_RE)
            self.assertFalse(rec.folder.exists())

            t = 10.0
            for idx, kind in enumerate(sorted(expected_kinds), start=1):
                frame = _make_safe_frame(70 + idx * 5)
                utc = 1760000000000 + idx * 100
                row = rec.observe(
                    frame,
                    t,
                    kind,
                    ["mouse_left"] if kind != "observation" else [],
                    [0.55, 0.50] if kind != "observation" else None,
                    utc_ms=utc,
                )
                self.assertIsNotNone(row)
                self.assertEqual(row["frame"], f"frames/{idx:08d}.jpg")
                t += 0.5

            rows = _read_manifest(rec)
            self.assertEqual(len(rows), len(expected_kinds))
            for idx, row in enumerate(rows, start=1):
                self.assertEqual(set(row.keys()), _EXPECTED_MANIFEST_KEYS)
                self.assertEqual(row["version"], 1)
                self.assertEqual(row["session_id"], rec.folder.name)
                self.assertEqual(row["frame"], f"frames/{idx:08d}.jpg")
                self.assertTrue((rec.folder / row["frame"]).is_file())
                self.assertEqual(row["context"], [row["kind"]])
                self.assertIsNone(row["zone"])
                self.assertIsNone(row["target"])
                self.assertIsNone(row["quest_target"])
                self.assertTrue(row["activity"])
                self.assertTrue(set(row["activity"]) <= _VALID_ACTIVITY_REASONS)

    def test_default_utc_ms_and_non_mutation_of_caller_frame(self):
        frame = _make_safe_frame(140)
        original = frame.copy()
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            before_ms = int(time.time() * 1000) - 50
            row = rec.observe(frame, 1.0, "field", ["move_up"], [0.5, 0.5])
            after_ms = int(time.time() * 1000) + 50
        self.assertIsNotNone(row)
        self.assertIsInstance(row["utc_ms"], int)
        self.assertTrue(before_ms <= row["utc_ms"] <= after_ms)
        np.testing.assert_array_equal(frame, original)

    def test_extra_strict_privacy_mask_for_field_and_inventory(self):
        frame = _make_safe_frame(180)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            row_field = rec.observe(frame, 1.0, "field", ["move_right"], [0.6, 0.5], utc_ms=1000)
            row_inv = rec.observe(frame, 1.5, "inventory", ["mouse_left"], [0.75, 0.65], utc_ms=1500)

        saved_field = _read_saved_frame(rec, row_field["frame"])
        self.assertEqual(saved_field.shape, (576, 960, 3))
        # Top strip, top-left party, bottom-left chat, top-right personal info must be blacked out
        self.assertFalse(saved_field[:96, :].any())
        self.assertFalse(saved_field[:245, :190].any())
        self.assertFalse(saved_field[245:, :448].any())
        self.assertFalse(saved_field[96:230, 800:].any())
        # Playable center-right area remains visible
        self.assertGreater(int(saved_field[300:420, 520:760].mean()), 120)

        saved_inv = _read_saved_frame(rec, row_inv["frame"])
        # Inventory conservatively masks entire left half, top strip, top-right personal info
        self.assertFalse(saved_inv[:96, :].any())
        self.assertFalse(saved_inv[:, :448].any())
        self.assertFalse(saved_inv[96:230, 800:].any())
        # Inventory bag area on right remains visible
        self.assertGreater(int(saved_inv[340:440, 650:900].mean()), 120)

    def test_sensitive_tooltip_near_party_cursor_is_masked_in_town(self):
        frame = _make_safe_frame(170)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            row = rec.observe(frame, 1.0, "town", [], [0.10, 0.25], utc_ms=1000)
        saved = _read_saved_frame(rec, row["frame"])
        self.assertFalse(saved[:245, :190].any())
        # Spillover tooltip zone next to party cursor is also masked
        self.assertFalse(saved[96:245, 190:340].any())

    def test_every_kind_masks_chat_in_decoded_jpg_and_preserves_safe_regions(self):
        frame = _make_safe_frame(165)
        frame[:96, :] = (240, 40, 40)
        frame[:256, :192] = (40, 240, 40)
        frame[240:, :448] = (40, 210, 240)
        frame[96:240, 800:] = (240, 40, 240)
        frame[112:224, 224:432] = (210, 190, 60)
        frame[112:224, 464:768] = (190, 210, 80)
        frame[260:440, 480:780] = (180, 175, 195)
        frame[340:440, 650:900] = (185, 195, 170)

        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            t = 1.0
            for idx, kind in enumerate(sorted(ALLOWED_KINDS), start=1):
                row = rec.observe(frame, t, kind, [], [0.55, 0.50], utc_ms=1000 + idx * 100)
                self.assertIsNotNone(row, msg=kind)
                saved = _read_saved_frame(rec, row["frame"])
                self.assertEqual(saved.shape, (576, 960, 3), msg=kind)
                self.assertFalse(saved[:96, :].any(), msg=kind)
                self.assertFalse(saved[:256, :192].any(), msg=kind)
                self.assertFalse(saved[240:, :448].any(), msg=kind)
                self.assertFalse(saved[245:, :435].any(), msg=kind)
                self.assertFalse(saved[96:240, 800:].any(), msg=kind)
                self.assertGreater(int(saved[260:440, 480:780].mean()), 100, msg=kind)
                if kind == "inventory":
                    self.assertFalse(saved[:, :448].any(), msg=kind)
                    self.assertGreater(int(saved[340:440, 650:900].mean()), 100, msg=kind)
                else:
                    self.assertGreater(int(saved[112:224, 224:432].mean()), 100, msg=kind)
                    self.assertGreater(int(saved[112:224, 464:768].mean()), 100, msg=kind)
                t += 0.5

    def test_waypoint_masks_left_chat_and_preserves_safe_upper_and_right_landmarks(self):
        frame = _make_safe_frame(160)
        frame[245:435, 208:435] = (40, 210, 240)
        frame[112:224, 224:432] = (50, 215, 225)
        frame[260:420, 480:760] = (60, 200, 230)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            row_wp = rec.observe(frame, 1.0, "waypoint", [], [0.55, 0.35], utc_ms=1000)
            row_map = rec.observe(frame, 1.5, "map", [], [0.55, 0.35], utc_ms=1500)

        saved_wp = _read_saved_frame(rec, row_wp["frame"])
        self.assertFalse(saved_wp[:96, :].any())
        self.assertFalse(saved_wp[:256, :192].any())
        self.assertFalse(saved_wp[240:, :448].any())
        self.assertFalse(saved_wp[96:240, 800:].any())
        self.assertFalse(saved_wp[560:, :].any())
        self.assertGreater(int(saved_wp[112:224, 224:432].mean()), 100)
        self.assertGreater(int(saved_wp[260:420, 480:760].mean()), 100)

        saved_map = _read_saved_frame(rec, row_map["frame"])
        self.assertFalse(saved_map[240:, :448].any())
        self.assertGreater(int(saved_map[112:224, 224:432].mean()), 100)

    def test_town_recorder_waypoint_verified_signal_uses_feature_detection_and_masked_frame(self):
        frame = _make_safe_frame(165)
        frame[:96, :] = (230, 180, 40)
        frame[240:, :448] = (200, 120, 40)

        calls = []
        layout_seen = []
        menu_seen = []

        class FeatureAwareTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None, waypoint_verified=False):
                calls.append((frame.copy(), kind, waypoint_verified, type(waypoint_verified)))
                return {"zone": "Ziggurat", "target": None, "quest_target": None}

        header_state = MagicMock()
        header_state.visible_panels = {"waypoint"}
        layout_ok = {"val": True}
        menu_ok = {"val": False}

        def fake_layout(f):
            layout_seen.append(bool(f[:96, :].any()))
            return layout_ok["val"]

        def fake_menu(f):
            menu_seen.append(bool(f[:96, :].any()))
            return menu_ok["val"]

        with _FakeTownModule(FeatureAwareTownRecorder), patch(
            "ui_header_detector.detect_ui_headers", return_value=header_state
        ), patch("play_runtime.panels.waypoint_layout", side_effect=fake_layout), patch(
            "play_runtime.story_travel.waypoint_menu", side_effect=fake_menu
        ):
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)

            self.assertIsNotNone(rec.observe(frame, 1.0, "waypoint", [], [0.55, 0.35], utc_ms=1000))
            self.assertEqual(layout_seen, [True])
            self.assertEqual(menu_seen, [])

            layout_ok["val"] = False
            menu_ok["val"] = True
            self.assertIsNotNone(rec.observe(frame, 2.0, "waypoint", ["mouse_left"], [0.55, 0.35], utc_ms=2000))
            self.assertEqual(len(layout_seen), 2)
            self.assertEqual(menu_seen, [True])

            menu_ok["val"] = False
            self.assertIsNotNone(rec.observe(frame, 3.0, "waypoint", [], [0.55, 0.35], utc_ms=3000))

            header_state.visible_panels = {"world"}
            layout_ok["val"] = True
            self.assertIsNotNone(rec.observe(frame, 4.0, "waypoint", ["mouse_left"], [0.55, 0.35], utc_ms=4000))

            header_state.visible_panels = set()
            layout_ok["val"] = True
            self.assertIsNotNone(rec.observe(frame, 5.0, "waypoint", [], [0.55, 0.35], utc_ms=5000))

            layout_count_before_town = len(layout_seen)
            menu_count_before_town = len(menu_seen)
            self.assertIsNotNone(rec.observe(frame, 6.0, "town", ["move_up"], [0.55, 0.50], utc_ms=6000))
            self.assertEqual(len(layout_seen), layout_count_before_town)
            self.assertEqual(len(menu_seen), menu_count_before_town)

        self.assertEqual(len(calls), 6)
        for received_frame, _, _, wp_type in calls:
            self.assertIs(wp_type, bool)
            self.assertFalse(received_frame[:96, :].any())
            self.assertFalse(received_frame[240:, :448].any())
        self.assertEqual([c[2] for c in calls], [True, True, False, False, False, False])

    def test_town_recorder_waypoint_verified_opt_in_attribute_and_legacy_safety(self):
        frame = _make_safe_frame(165)
        frame[:96, :] = (230, 180, 40)
        frame[240:, :448] = (200, 120, 40)

        opt_in_calls = []

        class OptInTownRecorder:
            accepts_waypoint_verified = True

            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None, **kwargs):
                opt_in_calls.append((frame.copy(), kind, dict(kwargs)))
                return {"zone": "Ziggurat"}

        header_state = MagicMock()
        header_state.visible_panels = {"waypoint"}

        with _FakeTownModule(OptInTownRecorder), patch(
            "ui_header_detector.detect_ui_headers", return_value=header_state
        ), patch("play_runtime.panels.waypoint_layout", return_value=True):
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            self.assertIsNotNone(rec.observe(frame, 1.0, "waypoint", [], [0.55, 0.35], utc_ms=1000))
            header_state.visible_panels = set()
            self.assertIsNotNone(rec.observe(frame, 2.0, "town", ["move_up"], [0.55, 0.50], utc_ms=2000))

        self.assertEqual(len(opt_in_calls), 2)
        self.assertFalse(opt_in_calls[0][0][:96, :].any())
        self.assertFalse(opt_in_calls[0][0][240:, :448].any())
        self.assertEqual(opt_in_calls[0][2], {"waypoint_verified": True})
        self.assertEqual(opt_in_calls[1][2], {})

        legacy_calls = []

        class StrictLegacyTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
                legacy_calls.append((frame.copy(), kind))
                return {"zone": "Clearfell"}

        kwargs_no_opt_in_calls = []

        class KwargsNoOptInTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None, **kwargs):
                kwargs_no_opt_in_calls.append(dict(kwargs))
                return {"zone": "Clearfell"}

        header_state.visible_panels = {"waypoint"}
        with _FakeTownModule(StrictLegacyTownRecorder), patch(
            "ui_header_detector.detect_ui_headers", return_value=header_state
        ), patch("play_runtime.panels.waypoint_layout", return_value=True):
            rec2 = ActivityRecorder(self.root)
            self.addCleanup(rec2.close)
            row = rec2.observe(frame, 1.0, "waypoint", [], [0.55, 0.35], utc_ms=1000)
            self.assertIsNotNone(row)
            self.assertEqual(row["zone"], "Clearfell")

        self.assertEqual(len(legacy_calls), 1)
        self.assertFalse(legacy_calls[0][0][:96, :].any())
        self.assertFalse(legacy_calls[0][0][240:, :448].any())

        with _FakeTownModule(KwargsNoOptInTownRecorder), patch(
            "ui_header_detector.detect_ui_headers", return_value=header_state
        ), patch("play_runtime.panels.waypoint_layout", return_value=True):
            rec3 = ActivityRecorder(self.root)
            self.addCleanup(rec3.close)
            self.assertIsNotNone(rec3.observe(frame, 1.0, "waypoint", [], [0.55, 0.35], utc_ms=1000))

        self.assertEqual(kwargs_no_opt_in_calls, [{}])

    def test_fail_closed_rejects_bad_geometry_forbidden_kinds_panels_chat_pause_and_raw_inputs(self):
        town_spy = MagicMock()
        good_frame = _make_safe_frame(100)

        with _FakeTownModule(town_spy), self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)

            # Bad geometries & dtypes
            self.assertIsNone(rec.observe(None, 1.0, "field", [], None))
            self.assertIsNone(rec.observe(np.zeros((720, 1280, 3), np.uint8), 1.1, "field", [], None))
            self.assertIsNone(rec.observe(np.zeros((576, 960), np.uint8), 1.2, "field", [], None))
            self.assertIsNone(rec.observe(np.zeros((576, 960, 4), np.uint8), 1.3, "field", [], None))
            self.assertIsNone(rec.observe(np.zeros((576, 960, 3), np.float32), 1.4, "field", [], None))

            # Forbidden / unsupported kinds
            for bad_kind in (
                "trade",
                "settings",
                "options",
                "chat",
                "account",
                "auth",
                "login",
                "social",
                "guild",
                "guild_stash",
                "party",
                "unknown",
                "",
                None,
            ):
                self.assertIsNone(rec.observe(good_frame, 2.0, bad_kind, [], None))

            # Unverified / private / synthetic raw actions
            for bad_actions in (
                ["Enter"],
                ["Escape"],
                ["Ctrl"],
                ["Alt"],
                ["a"],
                ["password"],
                ["move_up", "Ctrl"],
                ["synthetic_dodge"],
                "move_up",
                [123],
            ):
                self.assertIsNone(rec.observe(good_frame, 3.0, "field", bad_actions, [0.5, 0.5]))

            # Invalid cursor / t / utc_ms
            self.assertIsNone(rec.observe(good_frame, 4.0, "field", [], [-0.1, 0.5]))
            self.assertIsNone(rec.observe(good_frame, 4.1, "field", [], [1.1, 0.5]))
            self.assertIsNone(rec.observe(good_frame, 4.2, "field", [], [float("nan"), 0.5]))
            self.assertIsNone(rec.observe(good_frame, float("nan"), "field", [], [0.5, 0.5]))
            self.assertIsNone(rec.observe(good_frame, -1.0, "field", [], [0.5, 0.5]))
            self.assertIsNone(rec.observe(good_frame, 4.3, "field", [], [0.5, 0.5], utc_ms=-5))
            self.assertIsNone(rec.observe(good_frame, 4.4, "field", [], [0.5, 0.5], utc_ms=True))

            # Visible chat box rejected even on waypoint
            chat_frame = _draw_chat_box(good_frame)
            self.assertIsNone(rec.observe(chat_frame, 5.0, "field", ["move_up"], [0.5, 0.5]))
            self.assertIsNone(rec.observe(chat_frame, 5.1, "waypoint", [], [0.5, 0.5]))

            # Pause / modal settings dialog rejected on field and inventory
            pause_frame = _draw_pause_menu(good_frame)
            self.assertIsNone(rec.observe(pause_frame, 6.0, "field", [], [0.5, 0.5]))
            self.assertIsNone(rec.observe(pause_frame, 6.1, "inventory", [], [0.7, 0.5]))

            self.assertFalse((self.root / "activity_recordings").exists())
            town_spy.assert_not_called()

        # Unsupported detected UI panels & detector exception fail closed
        for bad_panel in ("options", "social", "trade", "settings", "account", "auth", "chat", "challenges"):
            bad_state = MagicMock()
            bad_state.visible_panels = {bad_panel}
            with _FakeTownModule(town_spy), patch("ui_header_detector.detect_ui_headers", return_value=bad_state):
                rec = ActivityRecorder(self.root)
                self.assertIsNone(rec.observe(good_frame, 1.0, "field", ["move_up"], [0.5, 0.5]))
                self.assertIsNone(rec.observe(good_frame, 1.1, "inventory", ["mouse_left"], [0.7, 0.5]))
                rec.close()

        with _FakeTownModule(town_spy), patch(
            "ui_header_detector.detect_ui_headers", side_effect=RuntimeError("detector boom")
        ):
            rec = ActivityRecorder(self.root)
            self.assertIsNone(rec.observe(good_frame, 1.0, "field", ["move_up"], [0.5, 0.5]))
            rec.close()
        town_spy.assert_not_called()

    def test_deduplicates_idle_and_masked_only_changes_without_losing_activity(self):
        base = _make_safe_frame(80)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            for i in range(10):
                frame = base.copy()
                # Mutate ONLY inside masked privacy regions (top strip + bottom-left chat area without border)
                frame[:40, 20:180] = (i * 20) % 255
                frame[300:340, 30:150] = (i * 25) % 255
                rec.observe(frame, 1.0 + i * 0.1, "field", [], [0.5, 0.5], utc_ms=1000 + i * 100)

        rows = _read_manifest(rec)
        # Only the initial scene baseline is saved; all 9 idle / masked-only frames are deduplicated
        self.assertEqual(len(rows), 1)
        self.assertIn("scene", rows[0]["activity"])

    def test_preserves_stationary_shots_charging_release_and_before_after_context(self):
        idle_frame = _make_safe_frame(75)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            # Initial frame at 1.0, then idle until 2.0
            rec.observe(idle_frame, 1.0, "field", [], [0.5, 0.5], utc_ms=1000)
            rec.observe(idle_frame, 1.5, "field", [], [0.5, 0.5], utc_ms=1500)
            rec.observe(idle_frame, 1.9, "field", [], [0.5, 0.5], utc_ms=1900)  # before-context candidate
            # Stationary held shot / charging with identical frame
            rec.observe(idle_frame, 2.0, "field", ["mouse_right"], [0.5, 0.5], utc_ms=2000)
            rec.observe(idle_frame, 2.2, "field", ["mouse_right"], [0.5, 0.5], utc_ms=2200)
            rec.observe(idle_frame, 2.4, "field", ["mouse_right"], [0.5, 0.5], utc_ms=2400)
            # Weapon release (no keys now!)
            rec.observe(idle_frame, 2.5, "field", [], [0.5, 0.5], utc_ms=2500)
            # Small after-context frame with no keys
            rec.observe(idle_frame, 2.6, "field", [], [0.5, 0.5], utc_ms=2600)
            # Sustained inactivity afterwards -> deduplicated
            rec.observe(idle_frame, 2.9, "field", [], [0.5, 0.5], utc_ms=2900)
            rec.observe(idle_frame, 3.2, "field", [], [0.5, 0.5], utc_ms=3200)
            rec.observe(idle_frame, 3.5, "field", [], [0.5, 0.5], utc_ms=3500)

        rows = _read_manifest(rec)
        times = [r["t"] for r in rows]
        self.assertIn(1.0, times)
        # Immediate before-context flushed before action at 2.0
        self.assertIn(1.9, times)
        before_row = next(r for r in rows if r["t"] == 1.9)
        self.assertEqual(before_row["actions"], [])
        self.assertIn("context", before_row["activity"])
        # Stationary held shots preserved
        for held_t in (2.0, 2.2, 2.4):
            self.assertIn(held_t, times)
            held_row = next(r for r in rows if r["t"] == held_t)
            self.assertEqual(held_row["actions"], ["mouse_right"])
            self.assertIn("action", held_row["activity"])
        # Weapon release preserved with no synthetic keys
        release_row = next(r for r in rows if r["t"] == 2.5)
        self.assertEqual(release_row["actions"], [])
        self.assertIn("action", release_row["activity"])
        # Small after-context preserved, later idle frames dropped
        self.assertIn(2.6, times)
        self.assertNotIn(3.2, times)
        self.assertNotIn(3.5, times)

    def test_preserves_evasions_aiming_cursor_ui_cursor_scene_change_and_death(self):
        frame_a = _make_safe_frame(70)
        frame_b = frame_a.copy()
        frame_b[260:420, 520:760] = 220  # clear scene change in unmasked playfield

        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            # 1. Baseline
            rec.observe(frame_a, 1.0, "field", [], [0.50, 0.50], utc_ms=1000)
            # 2. Aiming mouse cursor without keys
            r_aim = rec.observe(frame_a, 1.1, "field", [], [0.68, 0.45], utc_ms=1100)
            # 3. Movement + evasion
            r_evade = rec.observe(frame_a, 1.2, "field", ["dodge", "move_left"], [0.68, 0.45], utc_ms=1200)
            # 4. Scene change with no keys
            rec.observe(frame_a, 1.8, "field", [], [0.68, 0.45], utc_ms=1800)  # release
            rec.observe(frame_a, 2.5, "field", [], [0.68, 0.45], utc_ms=2500)  # idle before scene change
            r_scene = rec.observe(frame_b, 2.6, "field", [], [0.68, 0.45], utc_ms=2600)
            # 5. Death with no keys
            r_death = rec.observe(frame_b, 3.0, "death", [], None, utc_ms=3000)
            # 6. UI cursor movement in inventory
            rec.observe(frame_a, 3.5, "inventory", [], [0.70, 0.60], utc_ms=3500)
            r_ui_cursor = rec.observe(frame_a, 3.6, "inventory", [], [0.78, 0.68], utc_ms=3600)

        self.assertIsNotNone(r_aim)
        self.assertIn("cursor", r_aim["activity"])
        self.assertEqual(r_aim["actions"], [])

        self.assertIsNotNone(r_evade)
        self.assertIn("action", r_evade["activity"])
        self.assertEqual(r_evade["actions"], ["dodge", "move_left"])

        self.assertIsNotNone(r_scene)
        self.assertIn("scene", r_scene["activity"])

        self.assertIsNotNone(r_death)
        self.assertEqual(r_death["kind"], "death")
        self.assertEqual(r_death["context"], ["death"])
        self.assertIn("scene", r_death["activity"])

        self.assertIsNotNone(r_ui_cursor)
        self.assertIn("cursor", r_ui_cursor["activity"])

    def test_town_recorder_receives_masked_frame_and_populates_verified_metadata(self):
        observed_calls = []

        class MockTownRecorder:
            def __init__(self, root):
                self.root = root
                self.reset_called = 0
                self.closed = False

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
                observed_calls.append((frame.copy(), t, kind, actions, cursor, utc_ms))
                # Mutate incoming frame to verify ActivityRecorder protects its saved copy
                frame[:] = 255
                if kind == "town":
                    return {
                        "zone": "Clearfell Encampment",
                        "target": "Renly",
                        "quest_target": "Find the Forge",
                    }
                return {
                    "zone": "   ",
                    "target": "unknown",
                    "quest_target": 12345,
                }

            def reset(self):
                self.reset_called += 1

            def close(self):
                self.closed = True

        frame = _make_safe_frame(165)
        with _FakeTownModule(MockTownRecorder), self._clean_headers():
            rec = ActivityRecorder(self.root)
            row_town = rec.observe(frame, 1.0, "town", ["move_up"], [0.55, 0.55], utc_ms=1111)
            row_field = rec.observe(frame, 1.5, "field", ["skill_1"], [0.60, 0.50], utc_ms=2222)
            town_inst = rec._town_recorder
            rec.reset()
            self.assertEqual(town_inst.reset_called, 1)
            rec.close()
            self.assertTrue(town_inst.closed)

        self.assertEqual(len(observed_calls), 2)
        masked_passed, t0, k0, act0, cur0, utc0 = observed_calls[0]
        # Privacy mask MUST have been applied BEFORE TownRecorder.observe
        self.assertFalse(masked_passed[:96, :].any())
        self.assertFalse(masked_passed[:245, :190].any())
        self.assertFalse(masked_passed[245:, :448].any())
        self.assertFalse(masked_passed[96:230, 800:].any())
        self.assertEqual((t0, k0, act0, cur0, utc0), (1.0, "town", ["move_up"], [0.55, 0.55], 1111))

        # Saved image was NOT corrupted by TownRecorder mutating its argument
        saved = _read_saved_frame(rec, row_town["frame"])
        self.assertFalse(saved[:96, :].any())

        self.assertEqual(row_town["zone"], "Clearfell Encampment")
        self.assertEqual(row_town["target"], "Renly")
        self.assertEqual(row_town["quest_target"], "Find the Forge")

        # Unverified / blank / placeholder / non-str metadata becomes None (null)
        self.assertIsNone(row_field["zone"])
        self.assertIsNone(row_field["target"])
        self.assertIsNone(row_field["quest_target"])

    def test_metadata_failures_and_town_unsafe_veto_are_handled_safely(self):
        class FailingTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
                raise RuntimeError("town ocr crash")

        frame = _make_safe_frame(120)
        with _FakeTownModule(FailingTownRecorder), self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            row = rec.observe(frame, 1.0, "town", ["mouse_left"], [0.6, 0.6], utc_ms=5000)
        self.assertIsNotNone(row)
        self.assertIsNone(row["zone"])
        self.assertIsNone(row["target"])
        self.assertIsNone(row["quest_target"])

        class InitFailingTownRecorder:
            def __init__(self, root):
                raise OSError("cannot init town recorder")

        with _FakeTownModule(InitFailingTownRecorder), self._clean_headers():
            rec2 = ActivityRecorder(self.root)
            self.addCleanup(rec2.close)
            row2 = rec2.observe(frame, 1.0, "field", ["skill_2"], [0.6, 0.5], utc_ms=6000)
        self.assertIsNotNone(row2)
        self.assertIsNone(row2["zone"])

        class VetoTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
                return {"unsafe": True, "zone": "Secret"}

        with _FakeTownModule(VetoTownRecorder), self._clean_headers():
            rec3 = ActivityRecorder(self.root)
            self.addCleanup(rec3.close)
            self.assertIsNone(rec3.observe(frame, 1.0, "town", ["move_up"], [0.6, 0.5], utc_ms=7000))
            self.assertFalse(rec3.folder.exists())

    def test_reset_breaks_continuity_and_close_stops_recording(self):
        frame = _make_safe_frame(110)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            rec.observe(frame, 1.0, "field", ["mouse_right"], [0.5, 0.5], utc_ms=1000)
            rec.reset()
            # After reset, empty actions should NOT be recorded as an action release from before reset
            row_after = rec.observe(frame, 2.0, "field", [], [0.5, 0.5], utc_ms=2000)
            self.assertIsNotNone(row_after)
            self.assertNotIn("action", row_after["activity"])
            self.assertIn("scene", row_after["activity"])

            rec.close()
            rec.close()  # idempotent
            self.assertIsNone(rec.observe(frame, 3.0, "field", ["skill_1"], [0.5, 0.5], utc_ms=3000))
        self.assertEqual(len(_read_manifest(rec)), 2)

    def test_before_and_after_context_around_death_with_no_keys(self):
        field_frame = _make_safe_frame(85)
        death_frame = _make_safe_frame(50)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            rec.observe(field_frame, 1.0, "field", [], None, utc_ms=1000)
            rec.observe(field_frame, 2.0, "field", [], None, utc_ms=2000)
            rec.observe(field_frame, 2.9, "field", [], None, utc_ms=2900)  # before death context
            rec.observe(death_frame, 3.0, "death", [], None, utc_ms=3000)  # death with no keys
            rec.observe(death_frame, 3.1, "death", [], None, utc_ms=3100)  # after death context
            rec.observe(death_frame, 3.5, "death", [], None, utc_ms=3500)  # duplicate death -> dropped
            rec.observe(death_frame, 4.0, "death", [], None, utc_ms=4000)  # duplicate death -> dropped

        rows = _read_manifest(rec)
        times = [r["t"] for r in rows]
        self.assertEqual(times, [1.0, 2.9, 3.0, 3.1])
        self.assertEqual(rows[1]["kind"], "field")
        self.assertEqual(rows[1]["activity"], ["context"])
        self.assertEqual(rows[2]["kind"], "death")
        self.assertEqual(rows[2]["activity"], ["scene"])
        self.assertEqual(rows[3]["kind"], "death")
        self.assertEqual(rows[3]["activity"], ["context"])

    def test_unsafe_frame_clears_buffered_before_context_and_backward_time_rejected(self):
        frame = _make_safe_frame(100)
        chat_frame = _draw_chat_box(frame)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            self.assertIsNotNone(rec.observe(frame, 1.0, "field", [], [0.5, 0.5], utc_ms=1000))
            self.assertIsNone(rec.observe(frame, 1.5, "field", [], [0.5, 0.5], utc_ms=1500))  # buffered
            # Unsafe screen must clear buffered candidate
            self.assertIsNone(rec.observe(chat_frame, 1.6, "field", [], [0.5, 0.5], utc_ms=1600))
            # Safe action resumes cleanly without flushing 1.5
            self.assertIsNotNone(rec.observe(frame, 1.7, "field", ["skill_1"], [0.5, 0.5], utc_ms=1700))
            # Backward monotonic timestamp rejected
            self.assertIsNone(rec.observe(frame, 1.2, "field", ["skill_1"], [0.5, 0.5], utc_ms=1200))

        rows = _read_manifest(rec)
        self.assertEqual([r["t"] for r in rows], [1.0, 1.7])

    def test_micro_duplicate_held_action_and_transient_town_error_deduplicated(self):
        calls = {"n": 0}

        class FlakyTownRecorder:
            def __init__(self, root):
                self.root = root

            def observe(self, frame, t, kind, actions, cursor, *, utc_ms=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"zone": "Ogham", "target": None, "quest_target": None}
                raise RuntimeError("transient metadata failure")

        frame = _make_safe_frame(105)
        with _FakeTownModule(FlakyTownRecorder), self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            r1 = rec.observe(frame, 1.0, "town", ["move_up"], [0.5, 0.5], utc_ms=1000)
            # Identical frame 10ms later with same held action -> micro-duplicate dropped
            r_dup = rec.observe(frame, 1.01, "town", ["move_up"], [0.5, 0.5], utc_ms=1010)
            # Release at 1.1 saved with safe None metadata despite flaky town recorder
            r_rel = rec.observe(frame, 1.1, "town", [], [0.5, 0.5], utc_ms=1100)
            # After-context at 1.2
            r_after = rec.observe(frame, 1.2, "town", [], [0.5, 0.5], utc_ms=1200)
            # Idle at 1.6 with flaky town error must NOT spuriously trigger meta_changed save
            r_idle = rec.observe(frame, 1.6, "town", [], [0.5, 0.5], utc_ms=1600)

        self.assertIsNotNone(r1)
        self.assertEqual(r1["zone"], "Ogham")
        self.assertIsNone(r_dup)
        self.assertIsNotNone(r_rel)
        self.assertIsNone(r_rel["zone"])
        self.assertIsNotNone(r_after)
        self.assertIsNone(r_idle)

    def test_bounded_low_cpu_for_mixed_stream(self):
        frame = _make_safe_frame(95)
        with self._clean_headers():
            rec = ActivityRecorder(self.root)
            self.addCleanup(rec.close)
            start = time.perf_counter()
            for i in range(60):
                actions = ["mouse_right"] if i in (10, 11, 40) else []
                rec.observe(frame, 1.0 + i * 0.1, "field", actions, [0.55, 0.50], utc_ms=1000 + i * 100)
            elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 2.0)
        rows = _read_manifest(rec)
        # Bounded: far fewer saved frames than 60 because idle spans are deduplicated
        self.assertGreaterEqual(len(rows), 5)
        self.assertLess(len(rows), 20)


if __name__ == "__main__":
    unittest.main()
