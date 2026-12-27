from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from play_runtime.vision_judge import _bar
from play_runtime.vision_score_run import ScoreRun, health_bar
from play_runtime.vision_score_scene import Scene


def _make_boss_bar_frame(width: int = 339, with_name: bool = True) -> np.ndarray:
    frame = np.full((576, 960, 3), 24, np.uint8)
    frame[9:27, 306:660] = (18, 18, 22)
    frame[11:25, 308:308 + width] = (24, 28, 150)
    if with_name:
        frame[15:21, 440:520:2] = (72, 132, 205)
    return frame


class TestV413BossBarDetection(unittest.TestCase):
    def test_boss_bar_detected_with_exact_width_at_90_and_65_percent(self) -> None:
        f90 = _make_boss_bar_frame(width=339, with_name=True)
        f65 = _make_boss_bar_frame(width=238, with_name=True)

        res90 = _bar(f90)
        res65 = _bar(f65)
        self.assertIsNotNone(res90)
        self.assertIsNotNone(res65)
        self.assertEqual(res90[0], (39, 11, 14))
        self.assertEqual(res65[0], (39, 11, 14))
        self.assertEqual(res90[2], 339)
        self.assertEqual(res65[2], 238)

        hb90 = health_bar(f90)
        hb65 = health_bar(f65)
        self.assertIsNotNone(hb90)
        self.assertIsNotNone(hb65)
        self.assertEqual(hb90[2], 339)
        self.assertEqual(hb65[2], 238)

    def test_negative_frames_never_trigger_false_positive_boss_bar(self) -> None:
        empty = np.full((576, 960, 3), 24, np.uint8)
        self.assertIsNone(health_bar(empty))
        self.assertIsNone(_bar(empty))

        no_name = _make_boss_bar_frame(width=339, with_name=False)
        self.assertIsNone(health_bar(no_name))
        with self.assertRaises(ValueError):
            _bar(no_name)

        blue_portal = np.full((576, 960, 3), 24, np.uint8)
        blue_portal[5:35, 350:550] = (220, 170, 80)
        self.assertIsNone(health_bar(blue_portal))
        self.assertIsNone(_bar(blue_portal))

        death_screen = np.full((576, 960, 3), 12, np.uint8)
        death_screen[385:400, 440:525] = (30, 30, 195)
        self.assertIsNone(health_bar(death_screen))
        self.assertIsNone(_bar(death_screen))

    def test_boss_bar_unlocks_full_combat_in_score_run_even_without_overhead_bars(self) -> None:
        bound = ("move_up", "move_right", "mouse_right", "dodge", "flask", "skill_6", "skill_8")
        f90 = _make_boss_bar_frame(width=339, with_name=True)
        f65 = _make_boss_bar_frame(width=238, with_name=True)

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v413_boss_combat")
            try:
                probs_log = []
                orig_probs = run.policy.probabilities

                def wrapped(state, actions, advantage=None, context_weight=0.0):
                    p = orig_probs(state, actions, advantage, context_weight)
                    probs_log.append(p.copy())
                    return p

                run.policy.probabilities = wrapped
                scene = Scene("field", (), life=1.0, mana=1.0, bars=())
                d1 = run.offer(
                    f90,
                    scene=scene,
                    captured=10.0,
                    zone="MapCaldera:50",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(d1)
                self.assertGreater(run.enemy, 0.5)
                self.assertTrue(np.all(probs_log[-1] > 0.0))

                run.ack(d1, True, 10.1)
                run.attack_confirmed(10.1)
                run._observe_enemy(f65, 10.5)
                self.assertGreater(run.rewards["damage"], 0.0)
            finally:
                run.close()


if __name__ == "__main__":
    unittest.main()
