from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Scene, Target, options


class TestV412PeacefulExplore(unittest.TestCase):
    def _make_run(self, td: str) -> ScoreRun:
        enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
        return ScoreRun(Path(td), enc, "v412_peaceful")

    def _capture_probs(self, run: ScoreRun) -> list[np.ndarray]:
        captured: list[np.ndarray] = []
        orig_probs = run.policy.probabilities

        def wrapped(state, actions, advantage=None, context_weight=0.0):
            p = orig_probs(state, actions, advantage, context_weight)
            captured.append(p.copy())
            return p

        run.policy.probabilities = wrapped
        return captured

    def test_peaceful_full_hp_empty_field_zeroes_non_move_and_full_flask_probabilities(self) -> None:
        bound = ("move_up", "move_right", "mouse_right", "dodge", "flask", "skill_6", "skill_8")
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = self._capture_probs(run)
                scene = Scene("field", (Target("loot", (480, 260)),), life=1.0, mana=1.0)
                raw = options(scene, bound)
                decision = run.offer(
                    frame,
                    scene=scene,
                    captured=10.0,
                    zone="MapCaldera:10",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(decision)
                self.assertIsNone(run.policy.action_mask)
                p = probs_log[-1]
                self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
                for idx, choice in enumerate(raw):
                    is_allowed = choice.kind == "click" or (
                        choice.kind == "play" and choice.keys and all(k.startswith("move_") for k in choice.keys)
                    )
                    if is_allowed:
                        self.assertGreater(float(p[idx]), 0.0)
                    else:
                        self.assertEqual(float(p[idx]), 0.0)
                self.assertNotEqual(decision.action.kind, "wait")
                self.assertNotIn("flask", decision.action.keys)
                self.assertNotIn("dodge", decision.action.keys)
                self.assertNotIn("skill_6", decision.action.keys)
                self.assertNotIn("skill_8", decision.action.keys)
                self.assertNotIn("mouse_right", decision.action.keys)
            finally:
                run.close()

    def test_peaceful_low_hp_empty_field_retains_flask_probability(self) -> None:
        bound = ("move_up", "move_right", "mouse_right", "dodge", "flask", "skill_6")
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = self._capture_probs(run)
                scene = Scene("field", (), life=0.60, mana=1.0)
                raw = options(scene, bound)
                decision = run.offer(
                    frame,
                    scene=scene,
                    captured=10.0,
                    zone="MapCaldera:11",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(decision)
                p = probs_log[-1]
                flask_indices = [i for i, c in enumerate(raw) if c.keys == ("flask",)]
                self.assertTrue(flask_indices)
                for i in flask_indices:
                    self.assertGreater(float(p[i]), 0.0)
                for i, c in enumerate(raw):
                    if c.kind == "wait" or "dodge" in c.keys or "skill_6" in c.keys or "mouse_right" in c.keys:
                        self.assertEqual(float(p[i]), 0.0)
            finally:
                run.close()

    def test_motion_retains_attack_and_bars_or_recent_danger_restores_full_combat(self) -> None:
        bound = ("move_up", "mouse_right", "dodge", "flask", "skill_6")
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = self._capture_probs(run)
                run.zone = "MapCaldera:12"
                run.exploration.observe = lambda f, dt, danger=False: 0.0
                run.exploration.motion = ((420, 220),)

                motion_scene = Scene("field", (), life=1.0, mana=1.0, motion=((420, 220),))
                raw_motion = options(motion_scene, bound)
                d_motion = run.offer(
                    frame,
                    scene=motion_scene,
                    captured=10.0,
                    zone="MapCaldera:12",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(d_motion)
                p_motion = probs_log[-1]
                for i, c in enumerate(raw_motion):
                    if c.kind == "play" and c.keys and all(k.startswith("move_") or k == "mouse_right" for k in c.keys):
                        self.assertGreater(float(p_motion[i]), 0.0)
                    else:
                        self.assertEqual(float(p_motion[i]), 0.0)

                run.exploration.motion = ()
                bars_scene = Scene("field", (), life=1.0, mana=1.0, bars=((440, 210, 48),))
                d_bars = run.offer(
                    frame,
                    scene=bars_scene,
                    captured=11.0,
                    zone="MapCaldera:12",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(d_bars)
                self.assertTrue(np.all(probs_log[-1] > 0.0))

                aftermath_scene = Scene("field", (), life=1.0, mana=1.0)
                d_aftermath = run.offer(
                    frame,
                    scene=aftermath_scene,
                    captured=12.0,
                    zone="MapCaldera:12",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=bound,
                )
                self.assertIsNotNone(d_aftermath)
                self.assertTrue(np.all(probs_log[-1] > 0.0))
            finally:
                run.close()

    def test_unbound_movement_preserves_dodge_and_mouse_right_options(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = self._capture_probs(run)
                scene = Scene("field", (), life=1.0, mana=1.0)
                d = run.offer(
                    frame,
                    scene=scene,
                    captured=10.0,
                    zone="MapCaldera:13",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("dodge",),
                )
                self.assertIsNotNone(d)
                self.assertTrue(np.all(probs_log[-1] > 0.0))
            finally:
                run.close()

    def test_walk_wire_uses_perf_zone_name_so_observe_zone_state_does_not_interrupt_route_rl(self) -> None:
        from play_runtime.vision_performance_events import VisionPerformanceEventCollector
        from play_runtime.vision_performance_walk import WalkExam
        from play_runtime.vision_session import _VISION_HOLD_LEASE_MS, _WalkWire, _score_walk_zone_key

        self.assertEqual(_score_walk_zone_key("칼데라", "MapCaldera:2068450017"), "칼데라")
        self.assertEqual(_score_walk_zone_key("  ", "MapCaldera:2068450017"), "MapCaldera:2068450017")
        self.assertEqual(_score_walk_zone_key("", "MapCaldera:2068450017"), "MapCaldera:2068450017")

        with tempfile.TemporaryDirectory() as td:
            collector = VisionPerformanceEventCollector(
                Path(td),
                session_id="v412_route_test",
                model_id="a" * 64,
                mono_clock=lambda: 100.2,
            )
            exam = WalkExam(collector)
            wire = _WalkWire(exam)
            frame = np.random.default_rng(7).integers(20, 220, (576, 960, 3), dtype=np.uint8)
            zone_key = _score_walk_zone_key("칼데라", "MapCaldera:2068450017")
            pred = {"keys": ["move_right"]}
            owner = "0123456789abcdef0123456789abcdef"
            actions = SimpleNamespace(last_hold_was_keep=False, owner=owner)
            params = {
                "owner": owner,
                "seq": 1,
                "direction": "right",
                "attack": "",
                "leaseMs": _VISION_HOLD_LEASE_MS,
            }
            result = {"ok": True, "owner": owner, "seq": 1, "direction": "right", "attack": ""}

            wire.begin(frame, zone_key, "combat", 100.0, pred, source="score_policy")
            wire.record("vision_hold", params, result, 100.05)
            wire.finish(actions, pred, None, True)

            self.assertIsNotNone(collector._active_move_trial_id)
            emitted = collector.observe_zone_state(
                zone_key="칼데라",
                zone_kind="combat",
                trusted_transition=False,
                deaths_delta=0,
                transition_seq=1,
            )
            self.assertEqual(emitted, [])
            self.assertIsNotNone(collector._active_move_trial_id)

            final_row = collector.observe_move_outcome(
                zone_key="칼데라",
                zone_kind="combat",
                outcome_observed=True,
                reward_reason="verified_progress",
                interrupted=False,
                novelty_discoveries=1,
                mono=104.2,
            )
            self.assertIsNotNone(final_row)
            self.assertEqual(final_row["axis"], "route_rl")
            self.assertIn(final_row["outcome"], ("success", "failure"))
            self.assertNotEqual(final_row["evidence"], "interrupted")


if __name__ == "__main__":
    unittest.main()
