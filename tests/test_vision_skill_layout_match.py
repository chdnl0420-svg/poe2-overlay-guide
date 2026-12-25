import unittest
from unittest.mock import patch

import numpy as np

from play_runtime import skill_bar as bar


class LayoutMatchTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(41).integers(0, 256, (576, 960, 3), dtype=np.uint8)

    def match(self, slot, scores, brightness=100):
        def encode(crops):
            bits = np.zeros((len(crops), 768), np.uint8)
            for i, crop in enumerate(crops):
                bits[i, :scores.get(crop.tobytes(), 384)] = 1
            return np.packbits(bits, axis=1)

        templates = np.array([[0]*96, [255]*96], np.uint8)
        data = (["first", "second"], {}, templates, [100, brightness])
        with patch.object(bar, "catalog", return_value=data), patch.object(bar, "fingerprints", encode):
            return bar.identify(self.frame, slot)

    def crop(self, x, y, r):
        return self.frame[y-r:y+r, x-r:x+r].tobytes()

    def test_competing_layouts(self):
        for slot, x, y, r in [(3, 838, 521, 9), (6, 790, 556, 10), (8, 838, 556, 10)]:
            standard = self.crop(*bar.CENTERS[slot-1], 11)
            wide = self.crop(x, y, r)
            self.assertEqual(self.match(slot, {standard: 135, wide: 768-79}), "second")
            self.assertIsNone(self.match(slot, {standard: 90, wide: 768-79}))
            self.assertIsNone(self.match(slot, {wide: 768-79}, brightness=220))

    def test_adjacent_icon_cannot_supply_match(self):
        self.assertIsNone(self.match(3, {self.crop(815, 521, 10): 70,
                                        self.crop(823, 518, 11): 132}))
        self.assertIsNone(self.match(3, {self.crop(838, 521, 10): 149}))

    def test_empty(self):
        self.frame.fill(0)
        self.assertIsNone(self.match(3, {self.crop(838, 521, 10): 60}))


    def test_standard_recorder_and_secondary(self):
        for slot, x, y, r in [(7, 796, 552, 11), (3, 825, 520, 9), (4, 717, 555, 10),
                              (5, 744, 555, 11), (6, 771, 555, 12), (7, 798, 555, 13),
                              (12, 798, 555, 11), (3, 841, 518, 10)]:
            with self.subTest(slot=slot, x=x):
                self.assertEqual(self.match(slot, {self.crop(x, y, r): 106}), "first")
