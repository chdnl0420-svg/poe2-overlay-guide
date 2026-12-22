import unittest
from types import SimpleNamespace

import numpy as np

from play_runtime.attack_orbit import timed_danger
from play_runtime.boss_death import learned_windup
from play_runtime.impact_clock import ImpactClock
from play_runtime.poe2_local_reflex_bot import _impact_roll, _sample_wall_time, _impact_cue


class ImpactPriorityTests(unittest.TestCase):
    def test_scan_age(self):
        self.assertAlmostEqual(_sample_wall_time({"scanTime": 9.73}, 100, 10), 99.73)
        self.assertEqual(_sample_wall_time({}, 100, 10), 100)

    def test_short_outward_only(self):
        cue = SimpleNamespace(kind="windup", learned_kind="red_glow", center=(300, 271))
        roll = lambda x: _impact_roll(cue, (480, 271), (x, 271), 576)
        self.assertTrue(roll(540))
        self.assertFalse(roll(420))
        cue.learned_kind = "line"
        cue.red_glow = True
        self.assertFalse(roll(540))
        self.assertFalse(roll(650))
        self.assertTrue(_impact_roll(cue, (480, 271), (480, 430), 576))

    def test_imminent_slam_keeps_template_delay_separate(self):
        slam = SimpleNamespace(learned_kind="slam", center=(300, 271))
        self.assertIs(_impact_cue(slam, None), slam)
        self.assertFalse(hasattr(slam, "delay_sec"))
        observed = SimpleNamespace(kind="slam", eta=.09, center=(300, 271))
        self.assertEqual(_impact_cue(slam, observed).delay_sec, .09)

    def test_incoming_flow_needs_no_new_windup(self):
        slam = SimpleNamespace(learned_kind="slam")
        self.assertEqual(_impact_cue(slam, None, incoming=True).delay_sec, 0.)

    def test_reservation_keeps_independent_threat_and_original_deadline(self):
        clock = ImpactClock()
        title = np.eye(8, dtype=np.uint8)
        bar = ("boss", 75, title, None)
        cue = learned_windup((300, 200, "red_glow", "away"), title)
        sample = _sample_wall_time({"scanTime": 10}, 100.12, 10.12)
        other = SimpleNamespace(kind="projectile", center=(600, 271), eta=.04)
        self.assertIs(timed_danger(clock, 100.12, "arena", bar, cue, None, sample, other), other)
        self.assertTrue(clock.reserve(100.12))
        self.assertAlmostEqual(clock.impact_at, 100.94)
        self.assertIsNotNone(clock.tick(100.5, "arena", bar))
        self.assertFalse(clock.reserve(100.5))
