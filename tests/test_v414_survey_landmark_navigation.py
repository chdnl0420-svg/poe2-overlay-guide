from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from play_runtime.vision_expedition import Landmark
from play_runtime.vision_performance_walk import WalkExam
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Scene
from play_runtime.vision_survey import Survey


class TestV414SurveyLandmarkNavigation(unittest.TestCase):
    def test_survey_stall_puts_goal_on_cooldown_and_switches_to_alternative_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            survey = Survey(Path(td))
            mask = np.zeros((338, 640), np.uint8)
            survey.zone = "MapCaldera:29"
            anchor_a = (mask.copy(), (200, 120))
            anchor_b = (mask.copy(), (160, 100))
            survey.pair = (anchor_a, anchor_b)
            survey.pending = anchor_b
            survey.goals = [[0.0, 0.0]]
            survey.pair_id = 0

            with mock.patch.object(survey, "_locate", return_value=(160, 100)), \
                 mock.patch("play_runtime.vision_survey.registration", return_value=None):
                for _ in range(19):
                    obs = survey.observe(
                        "MapCaldera:29",
                        mask,
                        (160, 100),
                        candidates=((160, 100), (-300, -180)),
                    )
                    self.assertEqual(obs, (160, 100))
                    self.assertEqual(survey.goal, 0)

                switched = survey.observe(
                    "MapCaldera:29",
                    mask,
                    (160, 100),
                    candidates=((160, 100), (-300, -180)),
                )
                self.assertEqual(switched, (-300, -180))
                self.assertEqual(survey.pending[1], (-300, -180))

                kept = survey.observe(
                    "MapCaldera:29",
                    mask,
                    (-295, -175),
                    candidates=((-295, -175), (160, 100)),
                )
                self.assertEqual(kept, (-295, -175))

    def test_survey_stall_keeps_sole_candidate_when_no_alternative_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            survey = Survey(Path(td))
            mask = np.zeros((338, 640), np.uint8)
            survey.zone = "MapCaldera:30"
            anchor_a = (mask.copy(), (200, 120))
            anchor_b = (mask.copy(), (160, 100))
            survey.pair = (anchor_a, anchor_b)
            survey.pending = anchor_b
            survey.goals = [[0.0, 0.0]]
            survey.pair_id = 0

            with mock.patch.object(survey, "_locate", return_value=(160, 100)), \
                 mock.patch("play_runtime.vision_survey.registration", return_value=None):
                for _ in range(25):
                    obs = survey.observe(
                        "MapCaldera:30",
                        mask,
                        (160, 100),
                        candidates=((160, 100),),
                    )
                    self.assertEqual(obs, (160, 100))

    def test_landmark_resets_stale_historical_best_once_and_blocks_repeat_none_retreat_farming(self) -> None:
        mark = Landmark()
        mark.best = 3.61
        self.assertEqual(mark.observe((112, 0), 111.9), 0.0)
        reward = mark.observe((72, 0), 72.0)
        self.assertGreater(reward, 0.0)

        self.assertEqual(mark.observe(None), 0.0)
        self.assertEqual(mark.observe((160, 0), 160.0), 0.0)
        self.assertEqual(mark.observe((100, 0), 100.0), 0.0)

        mark2 = Landmark()
        self.assertEqual(mark2.observe((245, 0)), 0.0)
        self.assertGreater(mark2.observe((210, 0)), 0.0)
        self.assertEqual(mark2.observe((246, 0)), 0.0)
        self.assertEqual(mark2.observe((210, 0)), 0.0)

    def test_projected_goal_does_not_replace_the_visible_frontier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = ScoreRun(Path(td), SimpleNamespace(encode=lambda frame: [0.02] * 96), "frontier")
            frame = np.full((576, 960, 3), 25, np.uint8)
            mask = np.zeros((338, 640), np.uint8)
            zone = "MapPlaza:1"
            old, new = (42, 0), (240, -70)
            try:
                run.reader.bind(frame, frame)
                run.survey.zone = zone
                run.survey.pair = ((mask.copy(), (80, 0)), (mask, old))
                run.survey.pending = run.survey.pair[-1]
                run.survey.pair_id = 0
                run.survey.goals = [[0., 0.]]
                run.reader.frontier = old
                with mock.patch("play_runtime.vision_score_run._overlay_crop", return_value=(None, mask)), \
                     mock.patch("play_runtime.vision_score_run.wall_observation", return_value=mask), \
                     mock.patch.object(run.survey, "_locate", return_value=old), \
                     mock.patch("play_runtime.vision_survey.registration", return_value=None), \
                     mock.patch("play_runtime.vision_score_run.remaining_surface", return_value=None):
                    for step in range(run.survey.SWITCH_STREAK + 1):
                        offset = run.reader.track_frontier((new,))
                        run.offer(frame, scene=Scene("field", (), life=1., offset=offset, frontiers=(new,)),
                                  captured=10. + step, zone=zone, kind="combat", atlas=True,
                                  deaths=0, bound=("move_right",))
                    self.assertEqual(new, run.reader.frontier)
                    self.assertEqual(new, run.survey.pending[1])
            finally:
                run.close()

    def test_score_run_holds_goal_across_brief_survey_none_flicker_and_clears_after_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v414_hold")
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                run.reader.bind(frame, frame)
                run.survey.zone = "MapCaldera:41"
                run.survey.pair = ((np.zeros((338, 640), np.uint8), (120, 0)), (np.zeros((338, 640), np.uint8), (100, 0)))
                run.survey.pair_id = 7
                dummy_cost = SimpleNamespace(distance=100.0, gain=lambda d: 0.0)

                def fake_observe_hit(z, m, vis, cands=()):
                    run.survey.goal = 7
                    run.survey.cost = dummy_cost
                    return (100, 0)

                def fake_observe_miss(z, m, vis, cands=()):
                    run.survey.goal = None
                    run.survey.cost = None
                    return None

                with mock.patch("play_runtime.vision_score_run._overlay_crop", return_value=(None, np.zeros((338, 640), np.uint8))), \
                     mock.patch("play_runtime.vision_score_run.wall_observation", return_value=np.zeros((338, 640), np.uint8)):
                    run.survey.observe = fake_observe_hit
                    d0 = run.offer(
                        frame,
                        scene=Scene("field", (), life=1.0, offset=(100, 0), frontiers=((100, 0),)),
                        captured=10.0,
                        zone="MapCaldera:41",
                        kind="combat",
                        atlas=True,
                        deaths=0,
                        bound=("move_right",),
                    )
                    self.assertEqual(d0.goal_id, 7)

                    run.survey.observe = fake_observe_miss
                    for step_idx in range(1, 5):
                        dm = run.offer(
                            frame,
                            scene=Scene("field", (), life=1.0, offset=None, frontiers=()),
                            captured=10.0 + step_idx,
                            zone="MapCaldera:41",
                            kind="combat",
                            atlas=True,
                            deaths=0,
                            bound=("move_right",),
                        )
                        self.assertEqual(dm.goal_id, 7)

                    d_expired = run.offer(
                        frame,
                        scene=Scene("field", (), life=1.0, offset=None, frontiers=()),
                        captured=15.0,
                        zone="MapCaldera:41",
                        kind="combat",
                        atlas=True,
                        deaths=0,
                        bound=("move_right",),
                    )
                    self.assertIsNone(d_expired.goal_id)

                    run.survey.observe = fake_observe_hit
                    d_hit = run.offer(
                        frame,
                        scene=Scene("field", (), life=1.0, offset=(100, 0), frontiers=((100, 0),)),
                        captured=16.0,
                        zone="MapCaldera:41",
                        kind="combat",
                        atlas=True,
                        deaths=0,
                        bound=("move_right",),
                    )
                    self.assertEqual(d_hit.goal_id, 7)

                    run.survey._cooldowns[7] = 45
                    run.survey.observe = fake_observe_miss
                    d_cool = run.offer(
                        frame,
                        scene=Scene("field", (), life=1.0, offset=None, frontiers=()),
                        captured=17.0,
                        zone="MapCaldera:41",
                        kind="combat",
                        atlas=True,
                        deaths=0,
                        bound=("move_right",),
                    )
                    self.assertIsNone(d_cool.goal_id)
                    self.assertIsNone(run.survey.goal)
            finally:
                run.close()

    def test_walk_exam_custom_ack_gap_and_touch_keep_prevent_sustained_hold_false_interrupt(self) -> None:
        collector = SimpleNamespace(
            enabled=True,
            note_move_action_acked=mock.Mock(return_value=True),
            observe_move_outcome=mock.Mock(),
        )
        exam = WalkExam(collector, ack_gap=2.8)
        frame = np.random.default_rng(11).integers(20, 220, (576, 960, 3), dtype=np.uint8)
        exam.ack(frame, direction="right", zone_key="칼데라", zone_kind="combat", seq=1, now=10.0)
        self.assertIsNotNone(exam.previous)
        exam.observe(frame, zone_key="칼데라", zone_kind="combat", now=12.1)
        collector.observe_move_outcome.assert_not_called()
        exam.touch_keep(("칼데라", "combat"), 12.1)
        self.assertEqual(exam.last_ack, 12.1)


if __name__ == "__main__":
    unittest.main()
