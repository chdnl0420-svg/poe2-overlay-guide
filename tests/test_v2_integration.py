import hashlib
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from play_runtime import vision_teacher


class V2IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.prepare = Mock(return_value={"b" * 64})

    def test_manual_grade_prepares_before_teacher(self):
        folder = self.root / "sessions" / "train"
        (folder / "frames").mkdir(parents=True)
        with (folder / "manifest.jsonl").open("w") as stream:
            for i in range(3):
                frame = f"frames/frame_{i:08d}.jpg"
                (folder / frame).write_bytes(bytes([i]))
                print(json.dumps(dict(frame=frame, t=i * .4,
                                      actions=["mouse_left"] if i == 1 else [])), file=stream)
        digest = hashlib.sha256(bytes([2])).hexdigest()
        self.prepare.return_value = {digest}
        saved = self.root / "vision_teacher_weights.json"
        saved.write_text(json.dumps({digest: 2}))

        def weights(root, timelines, *args):
            self.prepare.assert_called_once_with(root)
            self.assertEqual(list(timelines), [])
            return []

        with patch("runpy.run_path", return_value={"prepare": self.prepare}), \
                patch.object(vision_teacher, "_split", return_value=([folder], [], set())), \
                patch.object(vision_teacher.demo_teacher, "weights", weights):
            vision_teacher.grade(self.root, threading.Event(), lambda msg: None)
        self.prepare.assert_called_once_with(self.root)
        self.assertEqual(json.loads(saved.read_bytes()), {})

    def test_only_matching_scored_prior_can_block_promotion(self):
        try:
            from play_runtime.vision_policy import _v2_regressed
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        prior = {"exam_v2": dict(exam_id="fixed", score=80)}
        current = dict(exam_id="fixed", score=79, ready=True)
        self.assertTrue(_v2_regressed(prior, current))
        for change in [dict(score=80), dict(score=None), dict(exam_id="other"),
                       dict(ready=False)]:
            self.assertFalse(_v2_regressed(prior, dict(current, **change)))
        self.assertFalse(_v2_regressed(None, current))

    def test_training_and_feedback_use_union_without_mutating_v1(self):
        try:
            from play_runtime import vision_policy as policy
        except ImportError as exc:
            self.skipTest(str(exc))
        original = {"a" * 64}
        net = Mock()
        net.parameters.return_value = iter([Mock(device="cpu")])
        with patch.object(policy, "_prior", return_value=(None, None)), \
                patch.object(policy, "_exam_split", return_value=({}, [], [], original)), \
                patch("runpy.run_path", return_value={"prepare": self.prepare}) as load, \
                patch.object(policy, "_encoder", return_value=net), \
                patch.object(policy, "_extract", side_effect=[[], StopIteration]) as extract:
            with self.assertRaises(StopIteration):
                policy.train(self.root, self.root, "cpu")
        self.assertEqual(load.call_args.args[0], Path(policy.__file__).with_name("vision_exam_v2.py"))
        self.prepare.assert_called_once_with(self.root)
        self.assertEqual(original, {"a" * 64})
        self.assertTrue(extract.call_args.kwargs["feedback"])
        for call in extract.call_args_list:
            self.assertEqual(call.kwargs["excluded"], original | self.prepare.return_value)
