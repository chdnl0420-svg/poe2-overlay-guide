import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import hybrid_learning as h
else:
    import hybrid_learning as h


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.l = h.Learner(".")
        self.image = np.zeros((576, 960, 3), np.uint8)

    def observe(self, t, points=(), feedback=(), zone="map", shade=0):
        self.image.fill(shade)
        with patch.object(h, "monotonic", return_value=t):
            self.l.observe(self.image, dict(zone=zone, points=points,
                                           feedback=feedback), [(400, 200)])

    def test_trust_and_reset(self):
        self.observe(0)
        self.assertFalse(self.l.rows)
        self.observe(1, feedback=[(300, 200, True)])
        self.assertEqual(self.l.rows[-1].positive, [(300, 200)])
        self.assertFalse(self.l.rows[-1].ordinary)
        self.observe(2, zone="other")
        self.assertFalse(self.l.rows)

    def test_repeat_requires_distinct_requests_and_no_support(self):
        fail = [(300, 200, False)]
        self.observe(0, feedback=fail * 2)
        self.assertFalse(self.l.rows)
        self.observe(1, [(336, 200)], fail)
        self.assertFalse(self.l.rows[-1].negative)
        self.observe(10, feedback=fail, shade=30)
        self.assertEqual(len(self.l.rows), 1)
        self.observe(11, feedback=fail, shade=30)
        self.assertEqual(self.l.rows[-1].negative, [(300, 200)])

    def test_independence(self):
        self.observe(0, [(200, 200)])
        self.observe(.1, [(300, 200)], shade=80)
        self.observe(20, [(400, 200)])
        self.assertEqual(len(self.l.rows), 1)

    def test_gate(self):
        self.assertFalse(h.improved((4, 1), (4, 0)))
        self.assertFalse(h.improved((4, 1), (5, 2)))
        self.assertTrue(h.improved((4, 1), (5, 1)))

    def test_split_requires_negatives_and_consumes_holdout(self):
        for i in range(32):
            p = [(100 + 100 * (i % 4), 250)]
            self.l.rows.append(h.Sample(i * 2, self.image, p, p, []))
        self.assertFalse(self.l._split())
        for i in range(1, 4):
            self.l.rows[-i].negative.append((700, 100 * i))
        self.assertTrue(self.l._split())
        self.assertGreaterEqual(self.l.validation[0].at - self.l.training[-1].at, 10)
        self.assertFalse(self.l.rows)
        self.assertFalse(self.l._split())
