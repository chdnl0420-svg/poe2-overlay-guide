import unittest
from dataclasses import FrozenInstanceError, replace

from tools.poe2_rollout import Transition, build_rollout, validate_rollout


CFG = dict(obs_dim=1, action_dim=2, policy_id="p")
A = dict(episode_id="a", step=0, policy_id="p", obs=[0], mask=[True, False],
         action=0, old_logprob=-0.2, executed_action=0, accepted=True,
         t=0, ack_t=0.5, next_t=2, next_obs=[1], terminated=False, truncated=False)
B = dict(A, step=1, obs=[1], t=2, ack_t=2, next_t=3, terminated=True)
E = dict(episode_id="a", event_id="x", occurred_at=2, value=4)


class RolloutTests(unittest.TestCase):
    def test_occurrence_order_and_boundaries(self):
        events = [dict(E, event_id="y", occurred_at=3), E,
                  dict(E, event_id="z", occurred_at=.5, value=-1)]
        rows = build_rollout([A, B], events, **CFG)
        self.assertEqual(rows[0], Transition("a", 0, "p", (0,), (True, False),
                                             0, -.2, -1, (1,), False, False, 2))
        self.assertEqual(rows[1].reward, 8)
        with self.assertRaises(FrozenInstanceError):
            rows[0].reward = 5

    def test_episode_reset(self):
        other = dict(A, episode_id="b", truncated=True)
        rows = build_rollout([A, B, other], [E, dict(E, episode_id="b")], **CFG)
        self.assertEqual([r.reward for r in rows], [0, 4, 4])
        self.assertIsNone(validate_rollout(rows, **CFG))
        for bad in ([], rows[:1], rows[1:], rows * 2, rows[:1] + rows[2:]):
            with self.assertRaises(ValueError):
                validate_rollout(bad, **CFG)

    def test_invalid_rows(self):
        a, b = build_rollout([A, B], [], **CFG)
        for key, value in dict(step=False, policy_id="q", obs=(True,), next_obs=(2,),
                               mask=(1, False), action=1, old_logprob=.1, dt=0,
                               reward=float("inf"), terminated=1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_rollout([replace(a, **{key: value}), b], **CFG)

    def test_invalid_decisions(self):
        for key in A:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                build_rollout([{k: v for k, v in A.items() if k != key}, B], [], **CFG)
        for patch in (dict(accepted=False), dict(accepted=1), dict(executed_action=False),
                      dict(executed_action=1), dict(ack_t=2), dict(t=True), dict(ack_t=-1),
                      dict(next_t=1), dict(policy_id="q"), dict(extra=0), dict(obs=[]),
                      dict(mask=[True]), dict(old_logprob=float("nan")), dict(step=1)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                build_rollout([dict(A, **patch), B], [], **CFG)

    def test_invalid_events(self):
        for events in ([E, E], [{}], [dict(E, occurred_at=.4)], [dict(E, occurred_at=4)],
                       [dict(E, episode_id="b")], [dict(E, value=True)],
                       [dict(E, occurred_at=float("nan"))], [dict(E, value=float("inf"))]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                build_rollout([A, B], events, **CFG)
        with self.assertRaises(ValueError):
            build_rollout([A, dict(B, ack_t=2.1)], [E], **CFG)
