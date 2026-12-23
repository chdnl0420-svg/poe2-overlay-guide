import hashlib
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from play_runtime import vision_exam_v2 as exam


class ExamV2(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "vision_exam_v2"

    def record(self, name, events=(2, 10, 20, 35)):
        folder = self.root / "sessions" / name
        (folder / "frames").mkdir(parents=True)
        hashes = []
        with (folder / "manifest.jsonl").open("w") as stream:
            for i in range(40):
                raw = f"{name}-{i}".encode()
                hashes.append(hashlib.sha256(raw).hexdigest())
                frame = f"frames/{i}.jpg"
                (folder / frame).write_bytes(raw)
                actions = ["dodge"] if i in events else []
                print(json.dumps(dict(t=i/10, actions=actions, frame=frame)), file=stream)
        return hashes

    def test_isolated_sidecar(self):
        self.record("past")
        script = """
import runpy, sys
from pathlib import Path
def guard(name, *args):
    if name in ('play_runtime', 'vision_policy', 'torch'):
        raise AssertionError(name)
sys.meta_path.insert(0, type('Guard', (), {'find_spec': staticmethod(guard)}))
module = runpy.run_path(Path(sys.argv[1]), run_name='play_runtime.vision_exam_v2')
print(len(module['prepare'](Path(sys.argv[2]))))
"""
        command = [sys.executable, "-I", "-S", "-c", script,
                   str(Path(exam.__file__).resolve()), str(self.root)]
        self.assertEqual(subprocess.check_output(command, cwd=self.root).strip(), b"0")
        hashes = self.record("fresh")
        self.assertEqual(subprocess.check_output(command, cwd=self.root).strip(), b"15")
        self.assertEqual(exam.excluded(self.root), set(hashes[25:]))

    def test_manifest_rows(self):
        self.record("sample")
        folder = self.root / "sessions" / "sample"
        idle = dict(t=1, frame="frames/1.jpg", actions=[], segment="a", cursor=[0, 1])
        rows = [dict(idle, t=2, actions=["dodge", "dodge"]), idle,
                dict(idle, reward=1), dict(idle, actions=["unknown"]),
                dict(idle, frame="frames/../frames/1.jpg"),
                dict(idle, frame=str(folder / "frames" / "1.jpg"))]
        (folder / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
        path = folder / "frames" / "1.jpg"
        self.assertEqual(exam._rows(folder), [(1., path, [], [0, 1], "a"),
                                              (2., path, ["dodge"], [0, 1], "a")])

    def test_annotated_tail_keeps_actions_and_holdout(self):
        exam.prepare(self.root)
        hashes = self.record("mixed", (2, 10, 20))
        path = self.root / "sessions/mixed/manifest.jsonl"
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        for i in (35, 36):
            rows[i].update(actions=["skill_6"], evasion=dict(kind="escape_shot", action="skill_6"))
        path.write_text("\n".join(map(json.dumps, rows)))
        self.assertEqual(exam.prepare(self.root), set(hashes[25:]))
        status = json.loads((self.base / "status.json").read_bytes())
        self.assertEqual(status["expected"], 1)
        self.assertEqual(status["methods"]["escape_shot"]["expected"], 1)
        frozen = list(map(json.loads, next(self.base.glob("*/manifest.jsonl")).read_bytes().splitlines()))
        self.assertEqual(frozen[5]["actions"], ["skill_6"])
        self.assertEqual(frozen[5]["evasion"], rows[35]["evasion"])
        self.assertNotIn("evasion", frozen[6])
        path.write_text("")
        self.assertEqual(exam.prepare(self.root), set(hashes[25:]))

        class Encoder:
            device = "cpu"

            def parameters(self):
                yield self

        def grade(*args, predictions):
            predictions.extend([["move_left"]] * 6 + [["skill_6"]] * 4)
            return dict(active_accuracy=1, attack_precision=1, attack_recall=1,
                        cursor_error=0, dodge_events=dict(expected=0, matched=0, predicted=0))

        policy = dict(_extract=lambda *_: [(range(10), [], [])], _evaluate=grade)
        with patch.object(exam, "REQUIRED", 1):
            result = exam.evaluate(self.root, None, [], Encoder(), policy)
        self.assertEqual(result["methods"]["escape_shot"]["matched"], 1)
        self.assertEqual(result["methods"]["roll"]["expected"], 0)
        self.assertEqual(result["predicted"], 1)
        self.assertEqual(result["score"], 100)

    def test_future_only(self):
        self.assertEqual(exam.excluded(self.root), set())
        self.assertFalse(self.base.exists())
        self.record("past")
        self.assertFalse(exam.prepare(self.root))
        self.record("sole", (35,))
        hashes = self.record("fresh", (2, 10, 20, 35, 36))
        held = exam.prepare(self.root)
        self.assertEqual(held, exam.excluded(self.root))
        self.assertIn(hashes[35], held)
        self.assertIn(hashes[34], held)
        self.assertTrue(held <= set(hashes[21:]))
        status = json.loads((self.base / "status.json").read_bytes())
        self.assertIsNone(status["score"])
        self.assertEqual(status["expected"], 1)
        self.assertIn("표본 부족", exam.display(status).values())
        next(self.base.rglob("*.jpg")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            exam.prepare(self.root)

    def test_freeze_and_compare(self):
        exam.prepare(self.root)
        for i in range(20):
            self.record(str(i))
        frozen = exam.prepare(self.root)
        self.record("later")
        self.assertEqual(frozen, exam.prepare(self.root))

        class Encoder:
            def parameters(self):
                yield self
            device = "cpu"

        def extract(folders, *_):
            return [(list((p / "frames").glob("*.jpg")), [], []) for p in folders]

        def grade(*_):
            return dict(active_accuracy=1, attack_precision=1, attack_recall=1,
                        cursor_error=0, dodge_events=dict(expected=20, matched=10, predicted=20))

        args = self.root, None, [], Encoder(), dict(_extract=extract, _evaluate=grade)
        self.assertEqual(exam.evaluate(*args)["score"], 90)
        self.assertEqual(exam.evaluate(*args)["previous_score"], 90)
        self.assertEqual(len((self.base / "results.jsonl").read_bytes().splitlines()), 2)
