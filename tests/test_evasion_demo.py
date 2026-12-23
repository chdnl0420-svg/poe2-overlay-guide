import unittest
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime import skill_bar
from play_runtime.evasion_demo import EvasionDemo


class EvasionTests(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((320, 560, 3), np.uint8)
        self.line = self.blank.copy()
        cv2.rectangle(self.line, (274, 80), (286, 220), (0, 0, 255), -1)

    def test_dynamic_onset(self):
        for slot, key, action in [(6, "Q", "skill_6"), (4, "RMB", "mouse_right")]:
            demo = EvasionDemo({slot: key})
            actions = {action}
            with patch.object(skill_bar, "identify", return_value="Escape_Shot") as identify:
                self.assertEqual(demo.observe(self.blank, 1, actions, set()),
                                 {"kind": "escape_shot", "action": action})
                self.assertIsNone(demo.observe(self.blank, 1.07, actions, actions))
                identify.assert_called_once_with(self.blank, slot)
            self.assertEqual(actions, {action})

    def test_cooldown_and_conflict(self):
        for current, t, expected in [(None, 1.07, True), ("Ice_Shot", 1.07, False),
                                     (None, 1.4, False)]:
            demo = EvasionDemo({6: "E"})
            demo.observe(self.blank, 1, set(), set())
            with patch.object(skill_bar, "identify", side_effect=[current, "Escape_Shot"]):
                result = demo.observe(self.line, t, {"skill_6"}, set())
                self.assertEqual(bool(result), expected)

    def test_unbound_and_roll(self):
        with patch.object(skill_bar, "identify") as identify:
            demo = EvasionDemo({6: "E"})
            self.assertIsNone(demo.observe(self.blank, 1, {"mouse_right", "dodge"}, set()))
            identify.assert_not_called()

    def walk(self, frame, move, before=None):
        demo = EvasionDemo({})
        attack = {"mouse_right"}
        demo.observe(self.blank if before is None else before, 1, attack, set())
        return demo.observe(frame, 1.07, attack | {move}, attack)

    def test_linear_and_routine(self):
        self.assertEqual(self.walk(self.line, "move_left"),
                         {"kind": "walk", "action": "move_left"})
        self.assertIsNone(self.walk(self.line, "move_up"))
        self.assertIsNone(self.walk(self.blank, "move_left"))
        self.assertIsNone(self.walk(self.line, "move_left", self.line))
        self.assertIsNone(self.walk(np.roll(self.line, 40, axis=1), "move_left"))

    def test_area(self):
        area = self.blank.copy()
        cv2.circle(area, (292, 150), 22, (0, 0, 255), -1)
        self.assertEqual(self.walk(area, "move_left"), {"kind": "walk", "action": "move_left"})
        self.assertIsNone(self.walk(area, "move_right"))
