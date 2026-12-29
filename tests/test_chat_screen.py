"""Synthetic recorder frames only."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo


class ChatScreenTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(307).integers(
            10, 24, (576, 960, 3), dtype=np.uint8)
        self.bot = Mock()
        self.bot.detect_any_ui_panel_open_bgr.return_value = False
        self.bot.is_active_ingame_hud_bgr.return_value = True
        self.bot.estimate_hp_mp_ratio_bgr.return_value = (.8, .6)

    @patch("play_runtime.vision_io_core.death_banner", return_value=False)
    @patch("ui_header_detector.detect_ui_headers")
    def test_dark_ground_before_and_after_chat(self, headers, death):
        headers.return_value.visible_panels = set()
        self.assertEqual(demo._human_screen(self.bot, self.frame), [])
        chat = self.frame.copy()
        chat[420:440, :390] = 5
        chat[425:435, 44:120:3] = 180
        self.assertEqual(demo._human_screen(self.bot, chat), [])
        with self.assertRaisesRegex(demo._End, "unsafe_screen") as caught:
            demo._check_screen(self.bot, chat)
        self.assertEqual(caught.exception.detail, "채팅 입력창")
        self.assertEqual(demo._human_screen(self.bot, self.frame), [])
        self.bot.detect_any_ui_panel_open_bgr.return_value = True
        self.assertEqual(demo._human_screen(self.bot, self.frame), [])
        with self.assertRaisesRegex(demo._End, "unsafe_screen"):
            demo._check_screen(self.bot, self.frame)

    def test_border_and_input_anchor(self):
        self.frame[350, 16:348] = 120
        self.assertTrue(demo._chat(self.frame))
        self.frame[350, 16:348] = 16
        self.frame[420:440, 500:890] = 5
        self.assertFalse(demo._chat(self.frame))
