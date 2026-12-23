import unittest
from unittest.mock import patch

import numpy as np

from play_runtime import poe2_checkpoint as checkpoint


class ZeroLifeTests(unittest.TestCase):
    def test_complete_life_line_only(self):
        zero = checkpoint._zero_life
        for line in ("생명력: 0 / 911", "Life 0/1,234", "생 명 력 0/911"):
            self.assertTrue(zero([line]), line)
        for line in ("Life 1/911", "생명력 10/911", "0/911", "Life /911",
                     "에너지 보호막 0/911", "Life O/911", "Life 0/0",
                     "Life 0/", "Life 00/911", "Life ?/911", ""):
            self.assertFalse(zero([line]), line)
        self.assertFalse(zero(["Life 1/911", "Life 0/911"]))
        self.assertFalse(zero(["생명력 1/911", "에너지 보호막 0/100"]))

    def test_red_terrain_and_empty_globe_are_insufficient(self):
        frame = np.zeros((576, 960, 3), np.uint8)
        frame[384:410, 423:539, 2] = 255
        with patch.object(checkpoint, "_life_lines") as read:
            self.assertFalse(checkpoint.death_banner(frame))
            read.assert_not_called()
            frame[470:550, 865:940, 0] = 255
            for lines in ([], ["생명력 1/911"], ["Energy Shield 0/911"]):
                read.return_value = lines
                self.assertFalse(checkpoint.death_banner(frame))
            read.return_value = ["생명력 0/911"]
            self.assertTrue(checkpoint.death_banner(frame))
            self.assertEqual(read.call_args.args[0].shape[1], 144)
            read.reset_mock()
            frame[470:560, 20:102, 2] = 255
            self.assertFalse(checkpoint.death_banner(frame))
            read.assert_not_called()

    def test_recap_button_cannot_bypass_life(self):
        frame = np.zeros((576, 960, 3), np.uint8)
        button = checkpoint._button()
        h, w = button.shape
        frame[415:415+h, 350:350+w] = button[:, :, None]
        with patch.object(checkpoint, "death_banner", return_value=False):
            self.assertIsNone(checkpoint.revive_point(frame, recap=True))
