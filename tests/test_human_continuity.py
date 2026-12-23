from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo
from play_runtime import poe2_checkpoint as cp


class HumanContinuity(unittest.TestCase):
    def setUp(self):
        self.bot = Mock()
        self.bot.detect_any_ui_panel_open_bgr.return_value = False
        self.bot.is_active_ingame_hud_bgr.return_value = True
        self.bot.estimate_hp_mp_ratio_bgr.return_value = (830/911, .6)
        self.frame = np.zeros((576, 960, 3), np.uint8)
        self.frame[384:410, 423:539, 2] = 180

    @patch.object(cp, "_life_lines", return_value=[])
    def test_red_ground_without_zero_is_not_death(self, lines):
        self.assertEqual(demo._human_screen(self.bot, self.frame), [])
        demo._check_screen(self.bot, self.frame)
        self.bot.detect_any_ui_panel_open_bgr.return_value = True
        with self.assertRaises(demo._End):
            demo._human_screen(self.bot, self.frame)

    @patch.object(cp, "_life_lines", return_value=[])
    def test_checkpoint_without_zero_blocks_as_menu(self, lines):
        from play_runtime.poe2_checkpoint import _button
        text = _button()[:, 26:-26]
        h, w = text.shape
        self.frame[415:415+h, 342:342+w] = text[:, :, None]
        with self.assertRaises(demo._End) as stopped:
            demo._human_screen(self.bot, self.frame)
        self.assertEqual(str(stopped.exception), "unsafe_screen")
        self.assertEqual(stopped.exception.risk_code, "checkpoint_button")

    def test_rearm_requires_release_and_fresh_field(self):
        self.assertEqual(demo._rearm_count(1, {"mouse_left"}), 0)
        self.assertEqual(demo._rearm_count(0, set()), 1)
        self.assertEqual(demo._rearm_count(1, set()), 2)

    @patch.object(cp.bot, "estimate_hp_mp_ratio_bgr", return_value=(0., .6))
    @patch.object(cp, "_life_lines", return_value=["생명력 0/911"])
    def test_confirmed_zero_overrides_positive_ratio_without_button(self, lines, ratio):
        with self.assertRaises(demo._End) as stopped:
            demo._human_screen(self.bot, self.frame)
        self.assertEqual(stopped.exception.detail, "사망 화면")

    def test_uncertain_requires_both_cues(self):
        self.bot.is_active_ingame_hud_bgr.return_value = False
        self.frame.fill(0)
        self.frame[460:, :125:2, 2] = 200
        with self.assertRaises(demo._End):
            demo._human_screen(self.bot, self.frame)
        self.frame[510:565:2, 710:820] = 200
        self.assertEqual(demo._human_screen(self.bot, self.frame), ["observation"])
        self.frame[420:440, :390] = 100
        with self.assertRaises(demo._End):
            demo._human_screen(self.bot, self.frame)

    def test_local_combat_capture(self):
        path = Path(r"C:\Users\NX3GAMES\.gemini\antigravity\computer-use\screenshots\screen_1797988460630.png")
        if not path.exists():
            self.skipTest("Local capture unavailable")
        from play_runtime import poe2_local_reflex_bot as bot
        frame = cv2.resize(cv2.imread(str(path))[45:-11, 11:-11], (960, 576))
        self.assertEqual(demo._human_screen(bot, frame), [])
