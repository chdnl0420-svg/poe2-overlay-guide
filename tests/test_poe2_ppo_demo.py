import random
import unittest

from tools import poe2_ppo_demo as demo


class DelayedRewardTests(unittest.TestCase):
    def test_balanced_disjoint_contexts(self):
        train = demo.contexts(random.Random(0), held_out=False)
        evaluation = demo.contexts(random.Random(1), held_out=True)
        self.assertTrue(set(train).isdisjoint(evaluation))
        for batch in (train, evaluation):
            self.assertEqual({target for _, target in batch}, {0, 1})
            self.assertEqual(sum(target for _, target in batch) * 2, len(batch))

    def test_final_credit_only(self):
        agent = demo.make_agent(0)
        batch = demo.contexts(random.Random(0), held_out=False)
        rows = demo.collect(agent, batch, 0)
        self.assertEqual(len(rows), 3 * len(batch))
        for i, (obs, target) in enumerate(batch):
            first, delay, end = rows[3*i:3*i+3]
            self.assertEqual(first.obs, obs)
            self.assertEqual(first.mask, (True, True, False))
            self.assertEqual((first.reward, delay.reward), (0, 0))
            for row in (delay, end):
                self.assertEqual(row.mask, (False, False, True))
                self.assertEqual(row.action, 2)
            self.assertTrue(end.terminated)
            self.assertEqual(end.reward, 1 if first.action == target else -1)

    def test_three_seeds(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                result = demo.run(seed)
                self.assertEqual(result["mask_violations"], 0)
                self.assertGreater(result["after"], 0.9)
                self.assertGreater(result["after"] - result["before"], 0.2)
                if seed == 0:
                    self.assertEqual(result, demo.run(seed))
