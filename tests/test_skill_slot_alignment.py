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

    def test_wide_centers_fallback_for_borderless_aspect(self):
        # Slot 3 (RMB) at wide borderless center (841, 518), size=20
        target = self.frame[508:528, 831:851]
        name, batches = self.match(3, target)
        self.assertEqual(name, "candidate")
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[:2], [27, 5])

    def test_wide_centers_not_blocked_when_original_center_is_dark_border(self):
        # Original slot 1 center (770, 518) is dark/flat border, while wide center (791, 518) has icon
        frame = self.frame.copy()
        frame[505:532, 757:784] = 10
        self.frame = frame
        target = self.frame[508:528, 781:801]
        name, _ = self.match(1, target)
        self.assertEqual(name, "candidate")

    def test_combat_attack_pair_allows_gap_between_10_and_17(self):
        target = self.frame[508:528, 831:851]
        templates = np.array([[0] * 96, [255] * 96], dtype=np.uint8)

        def fingerprints(crops):
            bits = np.zeros((len(crops), 768), dtype=np.uint8)
            for i, crop in enumerate(crops):
                distance = 143 if np.array_equal(crop, target) else 384
                if i == 0:
                    distance = 768 - 160
                bits[i, :distance] = 1
            return np.packbits(bits, axis=1)

        meta = {"Explosive_Spear": ("폭발 창", "area"), "Unearth": ("발굴", "primary")}
        catalog = (["Explosive_Spear", "Unearth"], meta, templates, [100, 100])
        with patch.object(skill_bar, "catalog", return_value=catalog), patch.object(
            skill_bar, "fingerprints", side_effect=fingerprints
        ):
            self.assertEqual(skill_bar.identify(self.frame, 3), "Explosive_Spear")
