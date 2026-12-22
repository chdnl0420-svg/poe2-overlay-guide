import numpy as np
from play_runtime.probe_memory import ProbeMemory,similar_rejected

import unittest

class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.m = ProbeMemory()
        self.f = np.random.default_rng(42).integers(
            0, 256, (240, 320, 3), dtype=np.uint8
        )
        self.b = dict(kind="motion", x=100, y=100, trackId=7)
        self.m.begin(self.f, self.b, 0)

    def reject(self):
        self.m.update(self.f, [], (0, 0), 1)
        self.assertEqual(len(self.m.rejected), 1)

    def test_pan(self):
        f = np.roll(self.f, (15, 60), axis=(0, 1))
        b = dict(self.b, x=160, y=115)
        self.m.update(f, [], (60, 15), .4)
        self.assertTrue(self.m.blocks(f, b, .5))
        self.m.update(f, [], (0, 0), 1)
        self.assertTrue(self.m.blocks(f, dict(b, x=170), 2))

    def test_repeated_new_id_and_reuse(self):
        b = dict(self.b, trackId=99)
        self.assertTrue(self.m.blocks(self.f, b, .1))
        self.assertFalse(self.m.begin(self.f, b, .2))
        self.reject()
        for tid in (7, 99, -1):
            for kind in ("motion", "boss_hold"):
                self.assertTrue(self.m.blocks(
                    self.f, dict(b, trackId=tid, kind=kind), 2
                ))
        self.assertFalse(self.m.blocks(
            self.f, dict(b, x=220, trackId=-1), 2
        ))

    def test_hp_inside_grace(self):
        hp = dict(self.b, kind="hp_bar", x=115, trackId=88)
        self.m.update(self.f, [hp], (0, 0), .4)
        self.m.update(self.f, [], (0, 0), 1)
        self.assertIsNone(self.m.pending)
        self.assertFalse(self.m.rejected)

    def test_changed_target(self):
        f = self.f.copy()
        f[92:108, 92:108] = 0
        self.m.update(f, [], (0, 0), 1)
        self.assertFalse(self.m.rejected)
        self.m.begin(self.f, self.b, 0)
        self.reject()
        self.assertFalse(self.m.blocks(f, self.b, 2))

    def test_zone_change(self):
        self.reject()
        self.m.begin(self.f, dict(self.b, x=220), 2)
        self.m.reset()
        self.assertIsNone(self.m.pending)
        self.assertFalse(self.m.blocks(self.f, self.b, 3))

    def test_expired(self):
        self.reject()
        self.assertTrue(self.m.blocks(self.f, self.b, 120.9))
        self.assertFalse(self.m.blocks(self.f, self.b, 121))

    def test_live_evidence(self):
        for key in ("hp", "hp_bar", "frozen", "damageConfirmed", "markLocked"):
            self.assertFalse(self.m.blocks(self.f, dict(self.b, **{key: True}), .2))
        self.m.update(self.f, [dict(self.b, markLocked=True, fresh=True)],
                      (0, 0), .3)
        self.assertIsNone(self.m.pending)

    def test_confirmation(self):
        self.m.update(self.f, [], (0, 0), .3, confirmed_id=7)
        self.assertIsNone(self.m.pending)
        self.m.begin(self.f, dict(self.b, trackId=-1), 0)
        self.m.update(self.f, [], (0, 0), .3, confirmed_id=-1)
        self.assertIsNotNone(self.m.pending)


def test_transformed_similar():
    rng = np.random.default_rng(42)
    ref = rng.integers(30, 200, (44, 44), dtype=np.uint8)
    patch = np.roll(ref, (2, -1), axis=(0, 1))
    patch = np.clip(patch*1.05 + 8 + rng.normal(0, 2, patch.shape), 0, 255)
    assert similar_rejected(patch.astype(np.uint8), [ref])

def test_unrelated():
    rng = np.random.default_rng(73)
    a, b = rng.integers(0, 256, (2, 44, 44), dtype=np.uint8)
    assert not similar_rejected(a, [b])
    assert not similar_rejected(np.full_like(a, 128), [a])
