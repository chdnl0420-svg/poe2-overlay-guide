import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from play_runtime.frame_cache import FrameCache


class FrameCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "live_capture_cache"
        self.root.mkdir()

    def seed(self):
        paths = [self.root / f"live_{1700000000000000000+i}_{i}.jpg" for i in range(5)]
        for path in paths:
            path.write_bytes(b"1234")
        return paths

    def test_retention_and_duplicate(self):
        old = self.seed()
        cache = FrameCache(self.root)
        cache.start()
        cache.start()
        try:
            img = np.zeros((720, 1280, 3), np.uint8)
            shot = {"frameId": 12}
            self.assertTrue(cache.publish(shot, img))
            other = {"frameId": 12}
            self.assertTrue(cache.publish(other, img))
            self.assertEqual(shot, other)
            self.assertEqual(cv2.imread(shot["path"]).shape[:2], (540, 960))
        finally:
            cache.close()
        self.assertEqual(set(self.root.iterdir()), {*old, Path(shot["path"])})

    def test_only_oldest_until_budget_met(self):
        paths = self.seed()
        extra = self.root / "death.jpg"
        extra.write_bytes(b"x" * 100)
        nested = self.root / "diagnostic"
        nested.mkdir()
        evidence = nested / paths[0].name
        evidence.write_bytes(b"evidence")
        cache = FrameCache(self.root, 12)
        cache.start()
        cache.close()
        self.assertEqual(set(self.root.iterdir()), {*paths[2:], extra, nested})
        self.assertEqual(evidence.read_bytes(), b"evidence")

    def test_pinned_and_two_latest_survive(self):
        paths = self.seed()
        cache = FrameCache(self.root, 0)
        with cache.pin(paths[0]):
            cache.start()
            cache.close()
        self.assertEqual(set(self.root.iterdir()), {paths[0], *paths[-2:]})

    def test_symlink_ignored(self):
        paths = self.seed()
        link = self.root / "live_1600000000000000000_1.jpg"
        try:
            link.symlink_to(paths[-1])
        except OSError:
            self.skipTest("Symlinks unavailable")
        cache = FrameCache(self.root, 20)
        cache.start()
        cache.close()
        self.assertEqual(set(self.root.iterdir()), {*paths, link})
