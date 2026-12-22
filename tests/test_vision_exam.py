import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from play_runtime import vision_exam as exam


class FrozenExamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        self.source = self.root / "sessions" / "held"
        self.base = self.root / "vision_exam"
        self.copy = self.base / "sessions" / "held"
        (self.source / "frames").mkdir(parents=True)
        (self.source / "frames/a.jpg").write_bytes(b"jpeg")
        self.row = dict(t=1, actions=["dodge"], frame="frames/a.jpg")
        self.manifest = self.source / "manifest.jsonl"
        self.manifest.write_bytes(json.dumps(self.row).encode() + b"\r\n")
        self.report = dict(validation_sessions=["held"], validation_frames=1)

    def test_first_install_then_fixed_split(self):
        self.assertEqual(exam.ensure(self.root, None), set())
        self.assertEqual(exam.excluded(self.root), set())
        exam.ensure(self.root, self.report)
        self.assertEqual((self.copy / self.manifest.name).read_bytes(), self.manifest.read_bytes())
        (self.source / "frames/a.jpg").write_bytes(b"changed")
        self.assertEqual(exam.ensure(self.root, dict(validation_sessions=["new"])), {"held"})
        self.assertEqual(exam.excluded(self.root), {hashlib.sha256(b"jpeg").hexdigest()})
        for path in (self.copy / self.manifest.name, self.copy / "frames/a.jpg"):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                exam.excluded(self.root)
            path.write_bytes(original)

    def test_invalid_pin_is_never_published(self):
        for report in (dict(self.report, validation_frames=1512),
                       dict(self.report, validation_sessions=["../held"]),
                       dict(self.report, train_sessions=["HELD"])):
            with self.assertRaises(ValueError):
                exam.ensure(self.root, report)
            self.assertFalse(self.base.exists())
        self.manifest.write_bytes(json.dumps(dict(self.row, frame="frames/../a.jpg")).encode())
        with self.assertRaises(ValueError):
            exam.ensure(self.root, self.report)

    def test_same_features_and_history(self):
        net = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")]))
        previous = SimpleNamespace(head=1., keys=["old"])
        data = [([1], [["dodge"]], None)]

        def extract(folders, encoder, device):
            self.assertEqual((folders, encoder, device), ([self.copy.resolve()], net, "cpu"))
            return data

        def evaluate(head, keys, features, baseline):
            self.assertIs(features, data)
            self.assertEqual(keys, ["old"] if head == 1 else ["new"])
            return dict(active_accuracy=head, attack_precision=.5, attack_recall=1.,
                        dodge_recall=.5, cursor_error=.2)

        policy = dict(_extract=extract, _evaluate=evaluate)
        args = self.root, self.report, .5, previous, ["new"], net, policy
        result = exam.evaluate(*args)
        self.assertEqual(result["score"], 58.67)
        self.assertEqual(result["previous_score"], 78.67)
        self.assertTrue(result["regressed"])
        history = self.base / "results.jsonl"
        row = json.loads(history.read_bytes())
        self.assertTrue(row.pop("outcome"))
        self.assertGreater(row.pop("time"), 0)
        self.assertEqual(row, result)
        data.clear()
        with self.assertRaises(ValueError):
            exam.evaluate(*args)
        self.assertEqual(len(history.read_bytes().splitlines()), 1)
