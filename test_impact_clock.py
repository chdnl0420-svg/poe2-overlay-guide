import unittest
from types import SimpleNamespace

import numpy as np

from play_runtime.boss_death import learned_windup
from play_runtime.impact_clock import ImpactClock


class ImpactClockTests(unittest.TestCase):
    def setUp(self):
        self.clock = ImpactClock()
        self.title = np.eye(8, dtype=np.uint8)
        self.bar = ("boss", 75, self.title, None)
        self.cue = learned_windup((300, 200, "line", "lateral"), self.title)
        self.cue.red_glow = True

    def tick(self, t, cue=None, **kwargs):
        return self.clock.tick(t, "arena", self.bar, cue, **kwargs)

    def test_red_duplicate_and_gap(self):
        self.assertIsNone(self.tick(0, self.cue))
        self.assertAlmostEqual(self.clock.due_at, .42)
        self.assertIsNone(self.tick(.16, self.cue))
        self.assertIsNone(self.tick(.32))
        self.assertAlmostEqual(self.tick(.48, self.cue).eta, .46)
        self.assertAlmostEqual(self.clock.impact_at, .94)
        self.assertIsNone(self.tick(.61, self.cue))
        self.assertIsNone(self.clock.pending)

    def test_reserve_window(self):
        self.assertFalse(self.clock.reserve(0))
        self.tick(0, self.cue)
        due = self.clock.due_at
        self.assertFalse(self.clock.reserve(due - .401))
        self.assertTrue(self.clock.reserve(due - .40))
        self.assertTrue(self.clock.reserve(due + .01))
        self.assertIsNotNone(self.tick(due + .01))
        self.assertFalse(self.clock.reserve(due + .01))

    def test_slow_capture_and_latency_keep_red_windup(self):
        self.tick(0)
        self.clock.record_latency(.27)
        self.assertIsNone(self.tick(.85, self.cue, source_time=.55))
        self.assertGreaterEqual(self.clock.due_at - .55, .35)
        self.assertLess(self.clock.due_at - .55, .42)
        self.assertIsNotNone(self.tick(.95, self.cue))
        self.assertIsNone(self.tick(1.3, self.cue))

    def test_untyped_windup_tracks_frame_spacing(self):
        cue = SimpleNamespace(center=(300, 200), title=self.title, delay_sec=.8)
        self.assertIsNone(self.tick(0, cue))
        initial = self.clock.due_at
        self.assertIsNone(self.tick(.3, cue, shift=(0, 0)))
        self.assertLess(self.clock.due_at, initial)
        self.assertIsNotNone(self.tick(.4, cue))
        self.assertIsNone(self.tick(.5, cue))

    def test_short_frame_keeps_deadline_until_red_supersedes(self):
        cue = SimpleNamespace(center=(300, 200), title=self.title, delay_sec=.8)
        self.assertIsNone(self.tick(0, cue))
        due = self.clock.due_at
        self.clock.record_latency(.01)
        self.assertIsNone(self.tick(.05, cue))
        self.assertEqual(self.clock.due_at, due)
        self.assertIsNone(self.tick(.1, self.cue))
        self.assertGreater(self.clock.due_at, due)

    def test_learned_capture_time_and_immediate(self):
        self.cue.red_glow = False
        self.cue.delay_sec = .8
        self.assertIsNone(self.tick(1.1, self.cue, source_time=1))
        self.assertAlmostEqual(self.clock.impact_at, 1.8)
        self.assertIsNotNone(self.tick(1.5))
        self.clock.reset()
        self.cue.delay_sec = 0
        self.assertEqual(self.tick(2, self.cue).eta, 0)
        self.assertIsNone(self.tick(2.1, self.cue))

    def test_red_supersedes_body(self):
        self.cue.red_glow = False
        self.assertIsNone(self.tick(0, self.cue))
        self.assertAlmostEqual(self.clock.impact_at, .38)
        self.cue.red_glow = True
        self.assertIsNone(self.tick(.1, self.cue))
        self.assertAlmostEqual(self.clock.impact_at, 1.04)

    def test_confirmation_and_title_change(self):
        self.tick(0, self.cue)
        self.assertIsNone(self.clock.tick(.61, "arena", None))
        self.assertIsNotNone(self.tick(.7))
        self.clock.reset()
        self.tick(1, self.cue)
        other = ("boss", 75, 1 - self.title, None)
        self.assertIsNone(self.clock.tick(1.7, "arena", other, self.cue))
        self.assertIsNone(self.clock.pending)

    def test_camera_tracks_origin_only(self):
        self.tick(0, self.cue)
        self.tick(.2, shift=(20, -10))
        result = self.tick(.7, shift=(5, 0))
        expected = learned_windup((325, 190, "line", "lateral"), self.title)
        self.assertEqual(result.center, expected.center)
        np.testing.assert_array_equal(result.forecast, expected.forecast)
        self.clock.reset()
        self.tick(1, self.cue)
        self.assertIsNone(self.tick(1.7, shift=(np.nan, 0)))
