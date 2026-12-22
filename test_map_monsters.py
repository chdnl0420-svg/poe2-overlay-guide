import threading
import unittest

import cv2
import numpy as np

from play_runtime.map_monsters import MapMonsters


class Reader:
    text = "늑 대"

    def recognize_bgr(self, image, upscale):
        self.shape = image.shape
        self.started.set()
        self.release.wait(2)
        return [{"text": self.text}]

    def close(self):
        self.release.set()


class TestMapMonsters(unittest.TestCase):
    def setUp(self):
        self.reader = Reader()
        self.reader.started = threading.Event()
        self.reader.release = threading.Event()
        self.reader.release.set()
        self.m = MapMonsters(reader_factory=lambda: self.reader)
        self.addCleanup(self.m.close)
        self.m.scope("숲", "a")
        f = self.f = np.zeros((576, 960, 3), np.uint8)
        f[38:43, 386:574, 2] = 160
        cv2.putText(f, "ABC", (460, 37), 0, .35, (80, 210, 250))
        f[172:228, 176:224] = np.random.default_rng(4).integers(
            0, 255, (56, 48, 1), dtype=np.uint8)

    def learn(self):
        self.assertTrue(self.m.offer(self.f, (200, 200), None, 1))
        self.m._pending.result(timeout=3)

    def test_match(self):
        self.learn()
        f = np.zeros_like(self.f)
        f[272:328, 276:324] = self.f[172:228, 176:224]
        box, = self.m.candidates(f, 2, None)
        self.assertEqual((box["aimX"], box["aimY"]), (300, 300))
        self.assertLessEqual(box["trackId"], -5000)
        self.assertTrue(box["mapTemplate"])
        mask = np.zeros(f.shape[:2], bool)
        mask[300, 300] = True
        self.assertFalse(self.m.candidates(f, 3, mask))
        self.reader.text = "늑대"
        self.learn()
        self.assertEqual(self.m.count, 1)

    def test_invalid(self):
        for bar in ("boss", ("boss", 90), ("rare", 0)):
            self.assertFalse(self.m.offer(self.f, (200, 200), bar, 1))
        for region in [(slice(28, 38), slice(None)), (slice(38, 43), slice(None)),
                       (slice(172, 228), slice(176, 224))]:
            f = self.f.copy()
            f[region] = 0
            self.assertFalse(self.m.offer(f, (200, 200), None, 1))
        self.f[38:43, 300:660, 2] = 160
        self.assertFalse(self.m.offer(self.f, (200, 200), None, 1))
        self.assertFalse(self.reader.started.is_set())

    def test_unknown(self):
        self.reader.text = "???"
        self.learn()
        self.assertEqual(self.m.count, 0)

    def test_scope(self):
        for args in [("숲", "b"), ("산", "a"), ("숲", "a", True),
                     (None, "a"), ("숲", None)]:
            self.m.scope("숲", "a")
            self.learn()
            self.m.scope("숲", "a")
            self.assertEqual(self.m.count, 1)
            self.m.scope(*args)
            self.assertEqual(self.m.count, 0)

    def test_late(self):
        self.reader.release.clear()
        self.m.offer(self.f, (200, 200), None, 1)
        self.assertTrue(self.reader.started.wait(1))
        self.m.scope("산", "b")
        self.m.scope("숲", "a")
        self.reader.release.set()
        self.m._pending.result(timeout=3)
        self.assertEqual(self.m.count, 0)
