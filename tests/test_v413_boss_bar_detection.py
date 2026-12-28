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

    def test_framed_boss_meter_ignores_left_edge_jitter_but_not_a_missing_title(self):
        for start in (19,39):
            hdr=[]
            for dx,top in ((0,11),(1,12),(-1,10)):
                frame=_make_boss_bar_frame(0)
                frame[8,320:640]=78
                frame[27,320:640]=62
                frame[top:26,269+start+dx:269+start+210]=(24,28,150)
                frame[15:21,440:520:2]=(72,132,205)
                hdr.append(_bar(frame))
            for anchor,name,width in hdr:
                self.assertEqual(anchor,(start,11,15))
                self.assertEqual(width,210)
                np.testing.assert_array_equal(name,hdr[0][1])
            frame[15:21,440:520:2]=(24,28,150)
            with self.assertRaises(ValueError):
                _bar(frame)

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
                self.assertNotIn("confirmed_target",d1.signals)
                self.assertFalse(run.rewards["damage"])

                # The bar alone is insufficient. Replay the same drop with a localized body.
                from play_runtime.vision_score_scene import options
                from dataclasses import replace
                run.interrupt()
                point=(525,168)
                run.focus=SimpleNamespace(boss_point=point,observe=lambda *a:(None,("boss_visible",)))
                controls=dict.fromkeys(bound,"")
                controls["mouse_right"]="Ice_Shot"
                choices=options(replace(scene,boss_point=point),controls)
                aim=next(i for i,c in enumerate(choices) if c.keys==("mouse_right",))
                run.policy.rng=SimpleNamespace(choice=lambda count,p:aim)
                hit=run.offer(f90,scene=scene,captured=12.,zone="MapCaldera:50",
                              kind="combat",atlas=True,deaths=0,bound=controls)
                self.assertIn("confirmed_target",hit.signals)
                run.ack(hit,True,12.1)
                run._observe_enemy(f65,12.5)
                self.assertGreater(run.rewards["damage"], 0.0)
            finally:
                run.close()

    def test_death_screen_with_remaining_mana_and_empty_detail_still_returns_death_revive(self) -> None:
        from unittest import mock
        from play_runtime import vision_score_scene as mod

        reader = mod.Reader()
        frame = np.zeros((576, 960, 3), np.uint8)
        frame[388:397, 451:520, 2] = 195
        rows = [
            {"text": "사망했습니다", "x": 25, "y": 10, "w": 91, "h": 18},
            {"text": "체크포인트에서 부활", "x": 48, "y": 50, "w": 66, "h": 8},
        ]
        with mock.patch.object(reader, "read_text", return_value=rows):
            with mock.patch.object(mod.vision_io_core, "estimate_hp_mp_ratio_bgr", return_value=(0.0, 0.88)):
                found = reader.read(frame, "combat", "", None, True, False)
                self.assertIsNotNone(found)
                self.assertEqual(found.screen, "death")
                self.assertEqual(found.targets, (mod.Target("revive", (491, 429)),))

            with mock.patch.object(mod.vision_io_core, "estimate_hp_mp_ratio_bgr", return_value=(0.55, 0.88)):
                alive = reader.read(frame, "combat", "", None, True, False)
                self.assertIsNotNone(alive)
                self.assertEqual(alive.screen, "field")

    def test_record_session_exception_writes_traceback_log_and_compact_detail(self) -> None:
        import traceback
        from play_runtime.vision_session import _record_session_exception

        with tempfile.TemporaryDirectory() as td:
            try:
                [][0]
            except IndexError as exc:
                tb_text = traceback.format_exc()
                detail = _record_session_exception(Path(td), exc, tb_text)
            self.assertIn("IndexError", detail)
            self.assertIn("test_v413_boss_bar_detection.py", detail)
            self.assertLessEqual(len(detail), 300)
            log_file = Path(td) / "session_exception.log"
            self.assertTrue(log_file.is_file())
            content = log_file.read_text(encoding="utf-8")
            self.assertIn("IndexError", content)
            self.assertIn("Traceback", content)

    def test_build_combat_exam_observation_handles_empty_or_short_option_point_without_index_error(self) -> None:
        from play_runtime.vision_score_scene import Option
        from play_runtime.vision_session import _build_combat_exam_observation

        scene = Scene("field", (), life=1.0, mana=1.0, bars=())
        run_stub = SimpleNamespace(enemy=0.8)

        for opt in (
            Option("play", ("move_down",), point=()),
            Option("play", ("flask",), point=()),
            Option("wait", (), point=()),
            SimpleNamespace(point=(100,)),
        ):
            count, bar_count, target_xy = _build_combat_exam_observation(
                scene, run_stub, SimpleNamespace(action=opt)
            )
            self.assertEqual(count, 1)
            self.assertEqual(bar_count, 0)
            self.assertIsNone(target_xy)

        valid_opt = Option("play", ("mouse_right",), point=(512, 300))
        count2, bar_count2, target_xy2 = _build_combat_exam_observation(
            scene, run_stub, SimpleNamespace(action=valid_opt)
        )
        self.assertEqual(count2, 1)
        self.assertEqual(bar_count2, 0)
        self.assertEqual(target_xy2, (round(512 / 960.0, 4), round(300 / 576.0, 4)))


if __name__ == "__main__":
    unittest.main()
