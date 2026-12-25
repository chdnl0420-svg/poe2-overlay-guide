import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import vision_ppo_session as session
from play_runtime.vision_ppo_worker import Worker
from tools.poe2_ppo import compute_gae
from tools.poe2_rollout import build_rollout


class DelayedCredit(unittest.TestCase):
    def test_real_worker(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(session, "_evidence") as source:
            root = Path(tmp).resolve()
            worker = Worker(root, "a"*64)
            predictor = Mock()
            predictor.ppo.side_effect = worker.request
            evidence = source.return_value
            evidence.snapshot.return_value = 1
            evidence.verified_neutral.return_value = True
            evidence.infer.side_effect = [
                dict(kind="none", reward=None, event_id=""),
                dict(kind="player_damage", reward=-.4, event_id="hit")]
            frame = np.zeros((576, 960, 3), np.uint8)
            ctrl = session.PracticePPO(root, predictor, clock=lambda: now)
            for seq, now in enumerate((1., 1.12, 1.24, 1.36, 1.48, 1.60), 1):
                ctrl.observe(frame, now)
                pred = dict(keys=["move_up", "mouse_right"], confidence=.9, cursor=[seq/10, .5])
                chosen = ctrl.choose(frame, now, pred, {"mouse_right": "primary"})
                if seq == 1:
                    actor = worker.agent.actor.weight.detach().clone()
                params = dict(owner="a"*32, direction="up", seq=seq, leaseMs=350,
                              attack="right" if "mouse_right" in chosen["keys"] else "")
                now += .01
                ctrl.ack(params, dict(params, ok=True), now)
                ctrl.end_step(True)
            now = 1.72
            ctrl.observe(frame, now)
            calls = [c.args[0] for c in predictor.ppo.call_args_list]
            self.assertEqual([c["op"] for c in calls], ["act", "act", "learn"])
            req = calls[-1]
            rows = build_rollout(req["decisions"], req["rewards"], obs_dim=12,
                                 action_dim=3, policy_id=req["decisions"][0]["policy_id"])
            self.assertNotEqual(rows[0].obs, rows[1].obs)
            self.assertEqual([r.reward for r in rows], [0., -.4])
            self.assertLess(compute_gae(rows, [0., 0.], [0., 0.])[0][0], -.3)
            self.assertGreater((worker.agent.actor.weight - actor).abs().max().item(), 1e-5)
            entry = json.loads((root / "ppo_experiment/session.jsonl").read_text())
            self.assertEqual(entry["episode_length"], 2)
            self.assertEqual(entry["rewards"], [0., -.4])
            self.assertEqual([s["ack"]["seq"] for s in entry["steps"]], [1, 4])
            self.assertNotEqual(entry["before"], entry["after"])
