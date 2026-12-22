import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo


class FutureRecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ui = demo._FutureUI(self.root)
        self.frame = np.full((576, 960, 3), 115, np.uint8)
        self.bot = Mock()

    def rows(self):
        self.assertFalse((self.root / "sessions").exists())
        self.assertEqual(self.ui.folder.parent, self.root / "ui_recordings")
        return [json.loads(line) for line in
                (self.ui.folder / "manifest.jsonl").read_text().splitlines()]

    def test_vendor_mouse_only_and_permanent_mask(self):
        self.ui.sample(self.bot, self.frame, 1., [.8, .7], ["mouse_left"], True,
                       ["inventory", "vendor"], Mock())
        row, = self.rows()
        self.assertEqual(set(row), {"t", "cursor", "buttons", "ctrl", "context", "frame"})
        self.assertTrue(row["ctrl"])
        image = cv2.imdecode(np.fromfile(self.ui.folder / row["frame"], np.uint8), 1)
        self.assertFalse(image[280:470, :420].any())
        self.assertFalse(image[:80].any())
        self.assertTrue(image[400, 768].any())

    def test_disappearing_label_and_bounded_followup(self):
        self.bot.detect_ground_loot_label_candidates_bgr.side_effect = [
            [], [(458, 284, 46, 12)]]
        for t, buttons in [(1., []), (1.1, ["mouse_left"]), (1.2, []), (2., [])]:
            self.ui.sample(self.bot, self.frame, t, [.5, .5], buttons, False, [], Mock())
        rows = self.rows()
        self.assertEqual([r["context"][0] for r in rows],
                         ["loot_before", "loot_click", "loot_after"])
        self.assertEqual(rows[1]["label_xywh"], [458, 284, 46, 12])
        self.assertEqual([r["t"] for r in rows], [1., 1.1, 1.2])

    def test_distant_label_ctrl_and_focus_veto(self):
        self.bot.detect_ground_loot_label_candidates_bgr.return_value = [(100, 120, 45, 12)]
        self.ui.sample(self.bot, self.frame, 1., [.5, .5], ["mouse_left"], False, [], Mock())
        with self.assertRaises(demo._End):
            self.ui.sample(self.bot, self.frame, 2., [.8, .6], [], True, ["stash"], Mock())
        with self.assertRaises(demo._End):
            self.ui.sample(self.bot, self.frame, 3., [.8, .6], [], False, ["inventory"],
                           Mock(side_effect=demo._End("focus_lost")))
        self.assertFalse(self.ui.folder.exists())

    def test_one_globe_requires_bottom_strip(self):
        self.frame[457:, :124:2] = (0, 0, 255)
        self.frame[457:, 1:124:2] = 0
        self.assertFalse(demo._panel_hud(self.frame))
        self.frame[-20::2, 307:652] = 0
        self.assertTrue(demo._panel_hud(self.frame))
        with patch("ui_header_detector.detect_ui_headers") as detect, \
                patch("play_runtime.poe2_checkpoint.death_banner", return_value=False):
            detect.return_value.visible_panels = {"inventory", "options"}
            with self.assertRaises(demo._End):
                demo._check_screen(self.bot, self.frame)
