import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime import demo_training as training


class SpeedTraining(unittest.TestCase):
    def run_case(self, seconds, teacher=None, protected=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        session = root / "sessions" / "one"
        (session / "frames").mkdir(parents=True)
        with (session / "manifest.jsonl").open("w") as manifest:
            for i, t in enumerate([1, 10, 20, 60, 100, 150]):
                frame = f"frames/{i}.jpg"
                (session / frame).write_bytes(cv2.imencode(
                    ".jpg", np.full((12, 16), i * 50, np.uint8))[1].tobytes())
                print(json.dumps(dict(t=t, actions=["move"], frame=frame)), file=manifest)
        event = json.dumps(dict(kind="map", seconds=seconds, t=60))
        (session / "speed.jsonl").write_text("\n".join([
            "bad", event, event, event.replace('"t": 60', '"t": 100'),
            '{"kind":"quest","seconds":-1,"t":10}']))
        checkpoint = root / "demo_checkpoint.json"
        with patch("play_runtime.demo_teacher.weights", side_effect=teacher) as api:
            result = training.train(root, None, lambda _: None, api_teacher=teacher is not None)
            if teacher is None:
                api.assert_not_called()
        self.assertEqual(result["speed_skipped_heldout"], 1)
        self.assertEqual(result["speed_samples"], int(seconds != 600 and not protected))
        self.assertEqual(result["speed_points"], 0 if protected else 40 * (1 - seconds / 600))
        before = checkpoint.read_bytes()
        self.assertEqual(training.train(root, None, lambda _: None)["speed_samples"], 0)
        self.assertEqual(checkpoint.read_bytes(), before)
        sums, _, masses, validation, *_ = training._load(checkpoint)
        np.testing.assert_allclose(validation[0][1], 200 / 255)
        return sums["move"][0] / masses["move"]

    def test_terminal_completions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            session = root / "sessions" / "one"
            (session / "frames").mkdir(parents=True)
            with (session / "manifest.jsonl").open("w") as manifest:
                for t in range(301):
                    frame = f"frames/{t}.jpg"
                    gray = np.full((12, 16), t % 256, np.uint8)
                    gray[:, :8] = t // 256 * 100
                    (session / frame).write_bytes(cv2.imencode(".jpg", gray)[1].tobytes())
                    print(json.dumps(dict(t=t, actions=["move"], frame=frame)), file=manifest)
            events = [dict(kind=k, seconds=300, t=300) for k in ("map", "quest", "map")]
            events.append(dict(kind="map", seconds=30, t=30))
            (session / "speed.jsonl").write_text("\n".join(map(json.dumps, events)))

            def teacher(root, timelines, *args):
                times = [row[0] for rows in timelines for row in rows]
                self.assertTrue(times)
                self.assertGreater(min(times), 65)
                return []

            with patch.object(training, "_teacher_timelines", side_effect=lambda rows: rows), \
                    patch("play_runtime.demo_teacher.weights", side_effect=teacher):
                result = training.train(root, None, lambda _: None, api_teacher=True)
            self.assertEqual(result["validation_samples"], 61)
            self.assertEqual(result["train_samples"], 235)
            self.assertEqual(result["speed_skipped_heldout"], 1)
            self.assertEqual(result["speed_samples"], 31)
            self.assertEqual(result["speed_points"], 46.67)
            _, _, masses, *_ = training._load(root / "demo_checkpoint.json")
            self.assertAlmostEqual(masses["move"], 235 + 31 * .4)
            again = training.train(root, None, lambda _: None)
            self.assertEqual(again["speed_points"], 0)
            self.assertEqual(again["speed_samples"], 0)

    def test_prefix_at_zero(self):
        split = json.loads(json.dumps(-0.0))
        self.assertTrue(training._held_out(0, split))
        self.assertIsNone(training._held_out(5, split))
        self.assertIs(training._held_out(6, split), False)

    def test_centroid(self):
        baseline = self.run_case(600)
        self.assertGreater(self.run_case(300), baseline)
        self.assertLess(self.run_case(1200), baseline)

    def test_teacher(self):
        def teacher(root, timelines, *args):
            yield "move", timelines[0][-1][4], 1.5
        self.assertAlmostEqual(self.run_case(300, teacher), (150 + 150 * 1.8) / (255 * 4.8))

    def test_protected_weights(self):
        for weight in (.25, 2.5):
            def teacher(root, timelines, *args):
                yield "move", timelines[0][-1][4], weight
            self.assertAlmostEqual(self.run_case(300, teacher, protected=True),
                                   (150 + 150 * weight) / (255 * (3 + weight)))
