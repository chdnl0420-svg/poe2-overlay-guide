import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from play_runtime.vision_ppo_quest import QuestEvidence
from play_runtime.vision_ppo_session import PracticePPO
from test_vision_practice_ppo_e2e import Predictor, frame
from tools.poe2_ppo import compute_gae
from tools.poe2_rollout import build_rollout


class QuestCredit(unittest.TestCase):
    def setup_profile(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.log = root / "synthetic.log"
        self.log.touch()
        self.reader = QuestEvidence(self.log, 42)
        self.predictor = Predictor(root, "a" * 64)
        self.session = PracticePPO(root, self.predictor, clock=lambda: self.now)
        self.image = frame(200)
        self.seq = 0
        self.record("Started")
        self.assertIsNone(self.reader.poll(.9))

    def record(self, status, name="Trial"):
        with self.log.open("a", encoding="utf8") as stream:
            stream.write(f"{datetime.now():%Y/%m/%d %H:%M:%S} [INFO Client 42] Quest {status}: {name}\n")

    def observe(self, t, quest=None):
        self.now = t
        self.session.observe(self.image, t, quest=quest)

    def hold(self, ok=True):
        pred = dict(keys=["move_up", "mouse_right"], cursor=[.4, .5], confidence=.9)
        with patch("play_runtime.vision_ppo_worker.secrets.randbits", return_value=0):
            chosen = self.session.choose(self.image, self.now, pred, {"mouse_right": "primary"})
        self.seq += 1
        params = dict(direction="up", attack="right" if "mouse_right" in chosen["keys"] else "",
                      seq=self.seq, owner="a" * 32, leaseMs=350)
        self.now += .01
        self.session.ack(params, dict(params, ok=ok), self.now)
        self.session.end_step(ok)

    def test_later_completion(self):
        self.setup_profile()
        self.observe(1.)
        self.hold()
        self.observe(1.31)
        self.hold()
        self.record("Completed")
        completion = self.reader.poll(1.42)
        self.assertIsNotNone(completion)
        self.observe(1.42, completion)
        self.hold()
        self.assertEqual(len(self.predictor.calls), 2)
        self.assertIsNone(self.reader.poll(1.62))
        self.observe(1.62)
        self.assertEqual([q["op"] for q, _ in self.predictor.calls], ["act", "act", "learn"])
        (_, prior), _, (req, result) = self.predictor.calls
        reward, = req["rewards"]
        self.assertEqual(reward["occurred_at"], 1.42)
        rows = build_rollout(req["decisions"], req["rewards"], obs_dim=12,
                             action_dim=3, policy_id=prior["policy_id"])
        self.assertEqual([r.reward for r in rows], [0., 1.])
        self.assertGreater(compute_gae(rows, [0., 0.], [0., 0.])[0][0], 0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["before"], prior["probabilities"][prior["action"]])
        self.assertGreater(result["after"], result["before"])

    def check_discard(self, case):
        self.record("Completed", "Trial II" if case == "mismatch" else "Trial")
        q = self.reader.poll(1.)
        if case == "mismatch":
            self.assertIsNone(q)
        else:
            self.assertIsNotNone(q)
        self.observe(1., q if case == "early" else None)
        self.hold()
        if case == "invalid":
            q["verified"] = 1
        self.observe(1.11, None if case == "early" else q)
        self.hold(case != "reject")
        if case == "interrupt":
            self.session.invalidate()
        second = q if case == "duplicate" else None
        if case == "conflict":
            self.record("Started", "Other")
            self.assertIsNone(self.reader.poll(1.2))
            self.record("Completed", "Other")
            second = self.reader.poll(1.31)
            self.assertIsNotNone(second)
        self.observe(1.5 if case == "expired" else 1.31, second)
        self.hold()
        self.observe(1.81)
        self.assertTrue(all(req["op"] == "act" for req, _ in self.predictor.calls))

    def test_discard(self):
        for case in ("early", "reject", "interrupt", "expired", "invalid", "mismatch",
                     "duplicate", "conflict"):
            with self.subTest(case=case):
                self.setup_profile()
                self.check_discard(case)
