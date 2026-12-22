import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from tools import hybrid_worker as worker

import numpy as np

from play_runtime.hybrid_detector import HybridDetector


class HybridTests(unittest.TestCase):
    def setUp(self):
        with patch("play_runtime.hybrid_detector.Thread"):
            self.d = HybridDetector()
        self.addCleanup(self.d.close)
        self.mask = np.zeros((576, 960), np.uint8)
        self.frame = np.zeros((576, 960, 3), np.uint8)

    def publish(self, points, age=0):
        from time import monotonic
        self.d._publish(self.d._epoch, monotonic()-age, dict(points=points, ms=4,
                        device="cuda", model="trial3"))

    def test_copy_order_and_radius(self):
        boxes = [dict(aimX=x, aimY=200) for x in (237, 236)]
        self.publish([(200, 200)])
        result, probes = self.d.fuse(boxes, self.mask)
        self.assertEqual(result, [boxes[0], dict(boxes[1], aiMatch=True)])
        self.assertNotIn("aiMatch", boxes[1])
        self.assertFalse(probes)

    def test_distinct_frames_filters_and_rejection(self):
        points = [(480, 288), (300, 530), (600, 200), (200, 200)]
        self.mask[200, 600] = 1
        self.publish(points)
        for _ in range(2):
            self.assertFalse(self.d.fuse([], self.mask)[1])
        self.publish(points)
        self.assertEqual(self.d.fuse([], self.mask)[1], [(200, 200)])
        self.d.feedback((200, 200), False)
        self.assertFalse(self.d.fuse([], self.mask)[1])

    def test_latest_zone_and_reset(self):
        self.d.submit(self.frame, [], "a")
        epoch = self.d._epoch
        self.d.submit(self.frame, [(100, 150)], "b")
        self.assertNotEqual(self.d._epoch, epoch)
        self.assertEqual(self.d._pending[-1]["zone"], "b")
        self.d.reset()
        self.assertIsNone(self.d._pending)
        self.d._publish(epoch, 0, dict(points=[[200, 200]], ms=1))
        self.assertFalse(self.d._points)

    def test_feedback_survives_overwrite_but_never_moves_to_later_request(self):
        self.d.submit(self.frame, [], "a")
        self.d._take(0)
        self.publish([(200, 200)])
        self.publish([(204, 200)])
        point, = self.d.fuse([], self.mask)[1]
        self.d.submit(self.frame, [], "a")
        self.d.feedback(point, True)
        self.d.submit(self.frame, [], "a")
        self.assertEqual(self.d._take(0)[-1]["feedback"], [[204, 200, True]])
        self.d.submit(self.frame, [], "a")
        self.assertEqual(self.d._take(0)[-1]["feedback"], [])

    def test_stale(self):
        self.publish([(200, 200)], .31)
        self.assertFalse(self.d._points)

    def test_epoch_and_learning_errors(self):
        from time import monotonic
        epochs = []
        for _ in range(2):
            self.d.reset()
            self.d.submit(self.frame, [], "a")
            epochs.append(self.d._take(0)[-1]["epoch"])
            self.d._publish(self.d._epoch, monotonic(), dict(points=[], ms=1,
                            device="cuda", model="trial3", learningErrors=1))
        self.assertNotEqual(*epochs)
        self.assertEqual(self.d.stats()["learningErrors"], 2)


class WorkerTests(unittest.TestCase):
    def test_checkpoint_selection(self):
        root = Path("lab")
        torch = MagicMock()
        detector = MagicMock()
        with patch.object(Path, "is_file", return_value=True):
            self.assertEqual(worker.load_model(root, detector, torch)[1], "hybrid_best")
            torch.load.assert_called_once_with(root/"hybrid_best.pt", map_location="cpu",
                                               weights_only=True)
            torch.load.side_effect = [ValueError(), {}]
            self.assertEqual(worker.load_model(root, detector, torch)[1], "trial3")
            torch.load.assert_called_with(root/"trial3"/"weights.pt", map_location="cpu",
                                          weights_only=True)

    def test_learning_failure_promotion_and_boundaries(self):
        learner, model, winner = MagicMock(), MagicMock(), MagicMock()
        learner.tick.side_effect = [RuntimeError(), winner, None, None]
        infer = MagicMock(return_value=[])
        replies = []
        frames = [(dict(zone="a", epoch=e, instance=i, feedback=[n]), n)
                  for n, (e, i) in enumerate([(1, 1), (1, 1), (2, 1), (2, 2)])]
        worker.process(frames, replies.append, model, "trial3", learner, infer)
        self.assertEqual(infer.call_count, 4)
        self.assertEqual(replies[0]["learningErrors"], 1)
        self.assertEqual([r["model"] for r in replies], ["trial3"] + ["hybrid_best"]*3)
        self.assertIs(infer.call_args.args[0], winner)
        learner.observe.assert_called_once()
        self.assertEqual(learner.observe.call_args.args[1]["feedback"], [1])
        self.assertEqual(learner._reset.call_count, 2)
