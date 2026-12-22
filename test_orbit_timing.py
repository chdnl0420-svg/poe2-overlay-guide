import math
import unittest

import numpy as np

from play_runtime.attack_orbit import AttackOrbit, timed_danger
from play_runtime.boss_death import learned_windup
from play_runtime.impact_clock import ImpactClock
from play_runtime.poe2_boss_patterns import AttackPattern


class OrbitTimingTest(unittest.TestCase):
    def test_immediate_projectile_preempts_preview_without_losing_schedule(self):
        clock = ImpactClock()
        bar = ("boss", 90, np.ones((11, 352), np.uint8))
        cue = learned_windup((560, 271, "red_glow", "away"), bar[2])
        cue.red_glow = True
        flash = AttackPattern("circle", cue.outline, cue.center, 70, eta=0.)
        self.assertIsNone(timed_danger(clock, 1, "a", bar, cue, None, 1, flash))
        shot = AttackPattern("projectile", cue.outline, cue.center, 20, eta=.04)
        self.assertIs(timed_danger(clock, 1.1, "a", bar, None, None, 1.1, shot), shot)
        self.assertIsNotNone(clock.pending)
        self.assertIsNone(timed_danger(clock, 1.8, "b", bar, None, None, 1.8, None))
        self.assertIsNone(clock.pending)

    def test_red_waits_then_fires_without_another_observation(self):
        clock = ImpactClock()
        bar = ("boss", 90, np.ones((11, 352), np.uint8))
        cue = learned_windup((560, 271, "line", "lateral"), bar[2])
        cue.red_glow = True
        self.assertIsNone(timed_danger(clock, 10, "a", bar, cue, None, 10, None))
        self.assertGreater(clock.impact_at, 10.8)
        due = timed_danger(clock, 10.75, "a", bar, None, (3, 0), 10.75, None)
        self.assertEqual(due.center, (563, 271))
        self.assertEqual(due.escape_mode, "lateral")
        self.assertIsNone(clock.pending)

    def test_orbit_keeps_open_side_and_reaches_back(self):
        orbit = AttackOrbit()
        center = (480, 271)
        enemy = (580, 271)
        for i in range(5):
            point = orbit.step(center, enemy, 576, lambda p: i or p[1] > 271)
            dx, dy = point[0]-480, point[1]-271
            self.assertGreater(math.dist(point, enemy), 60)
            enemy = enemy[0]-dx, enemy[1]-dy
            if enemy[0] < 410:
                break
        self.assertLess(enemy[0], 410)
        self.assertIsNone(orbit.step(center, enemy, 576, lambda p: False))

    def test_no_blind_orbit(self):
        orbit = AttackOrbit()
        orbit.observe((560, 271), None, 1)
        self.assertEqual(orbit.observe(None, (5, -2), 1.2), (565, 269))
        self.assertIsNone(orbit.observe(None, (5, -2), 1.5))
        self.assertIsNone(orbit.step((480, 271), orbit.anchor, 576, lambda p: True))
        orbit.observe((560, 271), None, 2)
        self.assertIsNone(orbit.observe(None, None, 2.1))
