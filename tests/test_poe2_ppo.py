import math
import unittest
from dataclasses import replace

import torch

from tools.poe2_ppo import Agent, compute_gae, _surrogate
from tools.poe2_rollout import Transition


class PPOTest(unittest.TestCase):
    def setUp(self):
        self.agent = Agent(2, 3)
        self.obs = (1., 2.)
        self.mask = (True, False, True)
        a, lp = self.agent.act(self.obs, self.mask)
        self.row = Transition("e", 0, self.agent.policy_id, self.obs, self.mask,
                              a, lp, 3., self.obs, True, False, 1.)

    def test_mask_seed(self):
        state = torch.get_rng_state()
        x = (0.,) * 96
        a, b = Agent(96, 3), Agent(96, 3)
        self.assertEqual(a.policy_id, b.policy_id)
        with torch.no_grad():
            a.actor.bias[1] = 10000
        self.assertEqual(a.probabilities(x, self.mask)[1], 0.)
        for _ in range(12):
            self.assertEqual(a.act(x, self.mask), b.act(x, self.mask))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for mask in [(False,) * 3, (True,), (1, 0, 1)]:
            with self.assertRaises(ValueError):
                a.act(x, mask)

    def test_gae(self):
        rows = [replace(self.row, terminated=False, reward=0., dt=2.),
                replace(self.row, step=1, terminated=False, truncated=True),
                replace(self.row, episode_id="f")]
        adv, returns = compute_gae(rows, [1., 2., 1.], [2., 4., 99.],
                                   gamma=.5, gae_lambda=.5)
        self.assertEqual(adv, [-.125, 3., 2.])
        self.assertEqual(returns, [.875, 5., 3.])

    def test_clip(self):
        result = _surrogate(torch.tensor([2., .5, 2., .5]),
                            torch.tensor([1., 1., -1., -1.]), .2)
        torch.testing.assert_close(result, torch.tensor([1.2, .5, -2., -.8]))

    def test_atomic_update(self):
        a, r = self.agent, self.row
        before = [m.weight.clone() for m in (a.actor, a.critic)]
        for bad in [replace(r, old_logprob=r.old_logprob-.1),
                    replace(r, reward=math.nan), replace(r, action=1),
                    replace(r, policy_id="old"), replace(r, dt=0.)]:
            with self.assertRaises(ValueError):
                a.update([bad])
            self.assertEqual(a.policy_id, r.policy_id)
        losses = a.update([r])
        for key in ("policy_loss", "value_loss"):
            self.assertTrue(math.isfinite(losses[key]))
        for old, m in zip(before, (a.actor, a.critic)):
            self.assertFalse(torch.equal(old, m.weight))
        self.assertNotEqual(a.policy_id, r.policy_id)
        with self.assertRaises(ValueError):
            a.update([r])

    def test_delayed_reward_stops_at_terminal(self):
        r = self.row
        rows = [replace(r, terminated=False, reward=0.), replace(r, step=1),
                replace(r, episode_id="other", reward=100.)]
        adv, _ = compute_gae(rows, [0.] * 3, [0.] * 3, gamma=.5, gae_lambda=.5)
        self.assertEqual(adv, [.75, 3., 100.])
        self.agent.update(rows)
        self.assertEqual(self.agent.probabilities(self.obs, self.mask)[1], 0.)

    def test_overflow_preserves_policy(self):
        with self.assertRaises(ValueError):
            self.agent.update([replace(self.row, reward=1e200)])
        self.assertEqual(self.agent.policy_id, self.row.policy_id)
