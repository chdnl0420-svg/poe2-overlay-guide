import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from play_runtime.vision_ppo_session import PracticePPO
from play_runtime.vision_ppo_worker import Worker


class Predictor:
    def __init__(self, root, key):
        self.worker = Worker(root, key)
        self.calls = []

    def ppo(self, request):
        req = json.loads(json.dumps(request, allow_nan=False))
        result = self.worker.request(req)
        self.calls.append((req, result))
        return json.loads(json.dumps(result, allow_nan=False))


def frame(width, life=490):
    image = np.full((576, 960, 3), 45, np.uint8)
    image[life:558, 24:100] = (0, 0, 190)
    image[490:550, 869:922] = (190, 0, 0)
    image[24:30, 400:416] = 220
    image[40:46, 350:350 + width] = (0, 0, 210)
    image[556::2, 448:652] = 160
    return image


class PracticeIntegration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.base = self.root / "model.pt"
        self.base.write_bytes(b"base sentinel")
        self.key = "a" * 64
        self.policy = self.root / "ppo_experiment" / self.key / "policy.json"
        self.predictor = Predictor(self.root, self.key)
        self.calls = self.predictor.calls
        self.now = 1.
        self.session = PracticePPO(self.root, self.predictor, clock=lambda: self.now)

    def tearDown(self):
        self.assertEqual(self.base.read_bytes(), b"base sentinel")

    def start(self, *, missing=False, **echo):
        image = frame(200)
        self.session.observe(image, self.now)
        pred = dict(keys=["move_up", "mouse_right"], cursor=[.4, .5], confidence=.9)
        with patch("play_runtime.vision_ppo_worker.secrets.randbits", return_value=0):
            chosen = self.session.choose(image, self.now, pred, {"mouse_right": "primary"})
        self.assertEqual(len(self.calls), 1)
        (req, act), = self.calls
        self.assertTrue(act["ok"])
        self.assertEqual(req["mask"], [True, True, False])
        self.assertEqual(act["probabilities"][2], 0.)
        action = act["action"]
        self.assertTrue(req["mask"][action])
        self.assertEqual(chosen["keys"], ["move_up", "mouse_right"] if action == 0 else ["move_up"])
        params = dict(direction="up", attack="right" if action == 0 else "",
                      seq=1, owner="a" * 32, leaseMs=350)
        self.pred = pred
        self.hold = dict(params, seq=2)
        self.now = 1.01
        result = {} if missing else dict(params, ok=True) | echo
        self.session.ack(params, result, self.now)
        self.session.end_step(True)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.policy.exists())

    def feedback(self, image, *, continue_hold=True, missing_ack=False):
        self.now = 1.15
        self.session.observe(image, self.now)
        if continue_hold:
            chosen = self.session.choose(image, self.now, self.pred, {"mouse_right": "primary"})
            keys = ["move_up", "mouse_right"] if self.hold["attack"] else ["move_up"]
            self.assertEqual(chosen["keys"], keys)
            self.now = 1.16
            if not missing_ack:
                self.session.ack(self.hold, dict(self.hold, ok=True), self.now)
            self.session.end_step(True)
        self.assertEqual(len(self.calls), 1)
        self.now = 1.31
        self.session.observe(image, self.now)

    def check_update(self, sign):
        (req, act), (learn, result) = self.calls
        self.assertEqual(learn["op"], "learn")
        d, = learn["decisions"]
        self.assertIs(d["accepted"], True)
        action = act["action"]
        self.assertEqual(d["action"], action)
        self.assertEqual(d["executed_action"], action)
        self.assertEqual(d["mask"], req["mask"])
        self.assertEqual(d["ack_t"], 1.01)
        self.assertGreater(sign * sum(r["value"] for r in learn["rewards"]), 0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["before"], act["probabilities"][action])
        self.assertGreater(sign * (result["after"] - result["before"]), 0)
        self.assertTrue(self.policy.is_file())
        restored = Worker(self.root, self.key).request(req)
        self.assertEqual(restored["policy_id"], result["policy_id"])
        self.assertEqual(restored["probabilities"][action], result["after"])

    def test_damage(self):
        self.start()
        self.assertEqual(self.calls[0][1]["action"], 0)
        self.feedback(frame(140))
        self.check_update(1)
        stale = "b" * 64
        other = self.policy.parent.parent / stale / self.policy.name
        other.parent.mkdir()
        other.write_bytes(self.policy.read_bytes())
        self.assertEqual(Worker(self.root, stale).request(self.calls[0][0]), {"ok": False})

    def test_player_damage(self):
        self.start()
        self.feedback(frame(200, life=510))
        self.check_update(-1)

    def test_unknown(self):
        self.start()
        self.feedback(frame(200))
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.policy.exists())

    def test_missing_intermediate_ack(self):
        self.start()
        self.feedback(frame(140), missing_ack=True)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.policy.exists())

    def rejected(self, **echo):
        self.start(**echo)
        self.feedback(frame(140), continue_hold=False)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.policy.exists())

    def test_wrong_sender(self):
        self.rejected(owner="b" * 32)

    def test_wrong_sequence(self):
        self.rejected(seq=2)

    def test_missing_response(self):
        self.rejected(missing=True)

    def test_wrong_attack(self):
        self.rejected(attack="")
