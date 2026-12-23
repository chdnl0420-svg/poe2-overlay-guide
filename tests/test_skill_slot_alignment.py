import unittest
from unittest.mock import patch

import numpy as np

from play_runtime import skill_bar


class SkillSlotAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(7).integers(
            0, 256, (576, 960, 3), dtype=np.uint8)

    def match(self, slot, target, score=106, rival=250, brightness=100):
        batches = []
        templates = np.array([[0] * 96, [255] * 96], dtype=np.uint8)

        def fingerprints(crops):
            batches.append(len(crops))
            bits = np.zeros((len(crops), 768), dtype=np.uint8)
            for i, crop in enumerate(crops):
                distance = score if np.array_equal(crop, target) else 384
                if len(batches) == 1 and i == 0:
                    distance = 768 - rival
                bits[i, :distance] = 1
            return np.packbits(bits, axis=1)

        catalog = (["candidate", "other"], {}, templates, [brightness, 100])
        with patch.object(skill_bar, "catalog", return_value=catalog), patch.object(
                skill_bar, "fingerprints", side_effect=fingerprints):
            return skill_bar.identify(self.frame, slot), batches

    def test_recorder_centers_and_secondary_row(self):
        for slot, x, y, r in ((3, 825, 520, 9), (4, 717, 555, 10),
                              (5, 744, 555, 11), (6, 771, 555, 12),
                              (7, 798, 555, 13), (12, 798, 555, 11)):
            with self.subTest(slot=slot):
                target = self.frame[y-r:y+r, x-r:x+r]
                self.assertEqual(self.match(slot, target), ("candidate", [27, 5]))

    def test_original_hit_skips_extra_search(self):
        self.assertEqual(self.match(7, self.frame[541:563, 785:807]), ("candidate", [27]))

    def test_fallback_keeps_score_brightness_and_original_rival(self):
        target = self.frame[544:566, 787:809]
        for options in (dict(score=149), dict(brightness=200), dict(score=140, rival=155)):
            with self.subTest(options=options):
                self.assertIsNone(self.match(7, target, **options)[0])
