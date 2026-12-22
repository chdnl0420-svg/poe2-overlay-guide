import unittest

import numpy as np

from play_runtime.boss_goal import BossGoal


class RejectedSearchTests(unittest.TestCase):
    def setUp(self):
        self.goal = BossGoal()
        self.bar = ("boss", 90, np.ones((10, 30), dtype=np.uint8))
        self.body = {"aim": (100, 100), "confirmed": True, "bossTitle": self.bar[2]}
        self.goal.update(self.bar, [self.body], None, 0, "arena")

    def test_retry_survives_gate_and_camera_shift_once(self):
        self.assertTrue(self.goal.reject(self.body))
        self.assertFalse(self.goal.search_ready(.1, False))
        self.goal.update(None, [], (5, -3), .2, "arena")
        self.assertEqual(self.goal.point, (105, 97))
        self.assertEqual(self.goal.source, "last_seen")
        self.assertTrue(self.goal.search_ready(.25, True))
        self.assertFalse(self.goal.search_ready(.3, True))
        self.assertTrue(self.goal.search_ready(.75, True))

    def test_unmatched_hover_preserves_return_and_retries(self):
        self.assertFalse(self.goal.reject({"aim": (300, 300)}))
        self.assertTrue(self.goal.search_ready(.1, True))

    def test_reacquisition_cancels_retry(self):
        for box in (self.body, {"markLocked": True, "aim": (120, 120)}):
            with self.subTest(box=box):
                self.goal.reject(box)
                self.goal.update(None, [box], None, .1, "arena")
                self.assertFalse(self.goal.search_ready(.2, True))

    def test_clear_and_inactive_rejection_leave_normal_delay(self):
        self.goal.reject(self.body)
        self.goal.clear()
        self.assertFalse(self.goal.reject(self.body))
        self.goal.update(self.bar, [], None, 1, "arena")
        self.assertFalse(self.goal.search_ready(1, True))
        self.assertFalse(self.goal.search_ready(1.49, True))
        self.assertTrue(self.goal.search_ready(1.5, True))
