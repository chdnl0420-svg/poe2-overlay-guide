import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo


class HumanMenu(unittest.TestCase):
    def test_held_movement_and_attack_count_safe_frames(self):
        for actions in ({"w"}, {"mouse_right"}, {"w", "mouse_right"}):
            stable = 0
            for expected in (1, 2, 3):
                stable = demo._rearm_count(stable, actions)
                self.assertEqual(stable, expected)

    def test_held_left_resets_safe_frames_until_release(self):
        self.assertEqual(demo._rearm_count(2, {"mouse_left", "mouse_right"}), 0)
        self.assertEqual(demo._rearm_count(0, {"mouse_right"}), 1)

    def setUp(self):
        self.frame = np.zeros((576, 960, 3), np.uint8)
        self.menu = self.frame[118:322, 408:552]
        y, x = np.indices(self.menu.shape[:2])
        self.menu[:] = (25 + 80 * ((x + y // 6) % 2))[:, :, None]
        self.bot = Mock()
        self.bot.detect_any_ui_panel_open_bgr.return_value = False
        self.bot.is_active_ingame_hud_bgr.return_value = True
        self.bot.estimate_hp_mp_ratio_bgr.return_value = (.91, .6)

    @patch("play_runtime.poe2_checkpoint.death_banner", return_value=False)
    def test_alternating_terrain_and_overlaid_buttons(self, death):
        edges = np.diff(self.menu.max(axis=2).astype(np.int16), axis=0)
        lines = np.flatnonzero((np.abs(edges) > 12).mean(axis=1) > .65)
        self.assertGreaterEqual((np.diff(lines) > 3).sum(), 5)
        self.assertFalse(demo._pause_menu(self.frame))
        self.assertEqual(demo._human_screen(self.bot, self.frame), [])
        self.menu[:] = 16
        for top in range(10, 180, 28):
            self.menu[top:top+20] = 44
            self.menu[[top, top+19]] = (70, 110, 145)
            self.menu[top+6:top+13, 50:94:2] = 210
        with self.assertRaises(demo._End) as stopped:
            demo._human_screen(self.bot, self.frame)
        self.assertEqual(stopped.exception.risk_code, "pause_menu")

    def test_dialog(self):
        self.menu[:] = 25
        self.menu[[30, 170]] = 130
        self.menu[65:85, 20:120:3] = 170
        self.assertTrue(demo._pause_menu(self.frame))

    @patch("play_runtime.poe2_checkpoint.death_banner", return_value=False)
    @patch("ui_header_detector.detect_ui_headers")
    def test_map_headers_and_generic_panel_still_block(self, headers, death):
        for name in ("world", "waypoint"):
            headers.return_value.visible_panels = [name]
            with self.assertRaises(demo._End) as stopped:
                demo._human_screen(self.bot, self.frame)
            self.assertEqual(stopped.exception.risk_code, "panel_" + name)
        headers.return_value.visible_panels = []
        self.bot.detect_any_ui_panel_open_bgr.return_value = True
        with self.assertRaises(demo._End) as stopped:
            demo._human_screen(self.bot, self.frame)
        self.assertEqual(stopped.exception.risk_code, "ui_panel")
        with self.assertRaises(demo._End):
            demo._check_screen(self.bot, self.frame)
