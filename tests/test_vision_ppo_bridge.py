import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from play_runtime import vision_bridge as bridge


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(bridge.Predictor)
        self.client.worker = Mock()
        self.client.version = 1
        self.client._version = lambda: 1
        self.act = dict(op="act", obs=[0.] * 12, mask=[True] * 3)

    def test_reset(self):
        self.client.worker.receive.return_value = True
        self.client.reset()
        self.client.worker.send.assert_called_once_with(b"R")

    def test_reject(self):
        for bad in [None, {}, dict(self.act, obs=[float("nan")] * 12),
                    dict(self.act, mask=[1]*3), dict(self.act, extra="x"*1100000)]:
            self.assertEqual(self.client.ppo(bad), {"ok": False})
        self.client.worker.send.assert_not_called()
        self.client.version = 2
        self.assertEqual(self.client.ppo(self.act), {"ok": False})
        self.client.worker.close.assert_called_once()

    def test_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules):
            profile = Path(tmp)
            for name in ("src", "_MEI123"):
                root = profile / name
                for folder in ("tools", "play_runtime"):
                    (root / folder).mkdir(parents=True)
                (root / "tools/poe2_rollout.py").write_text("x = 1")
                (root / "tools/poe2_ppo.py").write_text("from tools.poe2_rollout import x")
                script = root / "play_runtime/vision_policy.py"
                script.with_name("vision_ppo_worker.py").write_text("""
from tools.poe2_ppo import x
class Worker:
    def __init__(self, root, model_hash):
        assert root.name == 'training' and root.parent.name == expected
        self.id = model_hash
        self.called = False
    def request(self, req):
        if req['op'] == 'act':
            self.called = True
            return dict(ok=True, action=x, probabilities=[0.,1.,0.], old_logprob=0., policy_id=self.id)
        assert self.called
        return dict(ok=True, before=.3, after=.4, policy_loss=.1, value_loss=.2, policy_id=self.id)
expected = """ + repr(profile.name))
                paths = sys.path.copy()
                with patch.object(Path, "cwd", return_value=profile):
                    rpc = bridge._PpoRpc(script, name)
                    self.assertIsNone(rpc.worker)
                    def transmit(data):
                        self.assertEqual(data[:1], b"L")
                        self.client.worker.receive.return_value = rpc.read(io.BytesIO(data[1:]))
                    self.client.worker.send.side_effect = transmit
                    self.assertEqual(self.client.ppo(self.act)["policy_id"], name)
                    row = dict(episode_id="e", step=0, policy_id=name, obs=self.act["obs"],
                               mask=self.act["mask"], next_obs=self.act["obs"], action=1,
                               executed_action=1, accepted=True, old_logprob=0., t=0.,
                               ack_t=.1, next_t=1., terminated=True, truncated=False)
                    reward = dict(episode_id="e", event_id="r", occurred_at=.5, value=1.)
                    learn = dict(op="learn", decisions=[row], rewards=[reward])
                    self.assertEqual(self.client.ppo(learn)["after"], .4)
                self.assertEqual(paths, sys.path)

    def test_invalid_reply_and_oversize(self):
        self.client.worker.receive.return_value = dict(
            ok=True, policy_id="p", action=3, probabilities=[0., 0., 1.], old_logprob=0.)
        self.assertEqual(self.client.ppo(self.act), {"ok": False})
        self.client.worker.send.reset_mock()
        request = dict(op="learn", decisions=[{"episode_id": "x"*1100000}], rewards=[{}])
        self.assertEqual(self.client.ppo(request), {"ok": False})
        self.client.worker.send.assert_not_called()
