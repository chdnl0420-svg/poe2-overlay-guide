import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires CPU torch")

from play_runtime.vision_ppo_worker import Worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.key = "a" * 64
        self.worker = Worker(self.root, self.key)
        self.act = dict(op="act", obs=[0.25] * 12, mask=[True] * 3)

    def sample(self, reward=1):
        a = self.worker.request(self.act)
        if self.act["mask"][0]:
            self.assertAlmostEqual(a["probabilities"][0], .8)
        else:
            self.assertEqual(a["probabilities"], [0., .5, .5])
        d = dict(episode_id="e", step=0, policy_id=a["policy_id"],
                 obs=self.act["obs"], mask=self.act["mask"], action=a["action"],
                 executed_action=a["action"], old_logprob=a["old_logprob"],
                 accepted=True, t=0, ack_t=.1, next_t=1, next_obs=self.act["obs"],
                 terminated=False, truncated=True)
        return dict(op="learn", decisions=[d], rewards=[
            dict(episode_id="e", event_id="r", occurred_at=.5, value=reward)])

    def test_positive_reload_replay(self):
        req = self.sample()
        out = self.worker.request(req)
        self.assertGreater(out["after"], out["before"])
        self.assertEqual(self.worker.request(req), {"ok": False})
        new = Worker(self.root, self.key)
        a = new.request(self.act)
        self.assertEqual(a["policy_id"], out["policy_id"])
        self.assertEqual(a["probabilities"][req["decisions"][0]["action"]], out["after"])
        self.assertEqual(new.request(req), {"ok": False})

    def test_negative(self):
        out = self.worker.request(self.sample(-1))
        self.assertLess(out["after"], out["before"])

    def test_reject(self):
        req = self.sample()
        d = req["decisions"][0]
        for change in [dict(accepted=False), dict(executed_action=4),
                       dict(policy_id="stale"), dict(obs=[0.] * 12),
                       dict(old_logprob=d["old_logprob"] + 1e-10)]:
            self.assertEqual(self.worker.request(dict(req, decisions=[dict(d, **change)])),
                             {"ok": False})
        for rewards in [[], [dict(req["rewards"][0], value=0)]]:
            self.assertEqual(self.worker.request(dict(req, rewards=rewards)), {"ok": False})
        self.assertEqual(Worker(self.root, self.key).request(req), {"ok": False})
        self.assertFalse(list(self.root.iterdir()))

    def test_stale_writer_and_invalid_checkpoint(self):
        old = self.sample()
        stale = self.worker
        self.worker = Worker(self.root, self.key)
        self.assertTrue(self.worker.request(self.sample(-1))["ok"])
        path = self.root / "ppo_experiment" / self.key / "policy.json"
        saved = path.read_bytes()
        self.assertEqual(stale.request(old), {"ok": False})
        self.assertEqual(path.read_bytes(), saved)
        path.write_bytes(b"{}")
        self.assertEqual(Worker(self.root, self.key).request(self.act), {"ok": False})

    def test_forged_equal_probability_action(self):
        self.act["mask"] = [False, True, True]
        req = self.sample()
        d = req["decisions"][0]
        d["action"] = d["executed_action"] = 3 - d["action"]
        self.assertEqual(self.worker.request(req), {"ok": False})

    def test_storage_failure(self):
        req = self.sample()
        with patch("os.replace", side_effect=OSError):
            self.assertEqual(self.worker.request(req), {"ok": False})
        self.assertEqual(self.worker.request(self.act)["policy_id"], req["decisions"][0]["policy_id"])

    def test_invalid(self):
        self.assertEqual(Worker(self.root, "../escape").request(self.act), {"ok": False})
        for change in [dict(mask=[False]*3), dict(obs=[float("nan")]*12)]:
            self.assertEqual(self.worker.request(dict(self.act, **change)), {"ok": False})
