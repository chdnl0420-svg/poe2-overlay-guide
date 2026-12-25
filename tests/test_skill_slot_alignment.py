import unittest
from unittest.mock import patch

import numpy as np

from play_runtime import skill_bar


class SkillSlotAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(7).integers(
            0, 256, (576, 960, 3), dtype=np.uint8)

    def expected_crops(self, slot):
        position = slot - 1 if slot <= 8 else slot - 6
        registered = ((791, 521), (815, 521), (838, 521), (743, 556),
                      (767, 556), (790, 556), (815, 556), (838, 556))
        for (x, y), sizes in ((skill_bar.CENTERS[position], (21, 22, 23)),
                              (skill_bar.WIDE_CENTERS[position], (18, 20, 22))):
            for size in sizes:
                for top in range(round(y - size / 2) - 1, round(y - size / 2) + 2):
                    for left in range(round(x - size / 2) - 1, round(x - size / 2) + 2):
                        yield self.frame[top:top+size, left:left+size]

        groups = [(skill_bar.RECORDER_CENTERS[position], range(9, 14)),
                  (registered[position], range(9, 12))]
        if position not in (0, 3):
            groups.extend([(registered[position-1], range(9, 12)),
                           (skill_bar.WIDE_CENTERS[position-1], range(9, 12))])
        if position not in (2, 7):
            groups.extend([(skill_bar.CENTERS[position+1], (10, 11)),
                           (skill_bar.RECORDER_CENTERS[position+1], range(9, 14))])
        for (x, y), radii in groups:
            for r in radii:
                yield self.frame[y-r:y+r, x-r:x+r]

    def match(self, slot, target, score=106, rival=250, brightness=100):
        batches = []
        templates = np.array([[0] * 96, [255] * 96], dtype=np.uint8)

        def fingerprints(crops):
            batches.append([crop.tobytes() for crop in crops])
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
            name = skill_bar.identify(self.frame, slot)
        self.assertEqual(len(batches), 1)
        self.assertCountEqual(batches[0], [crop.tobytes() for crop in self.expected_crops(slot)])
        return name

    def test_recorder_centers_and_secondary_row(self):
        for slot, x, y, r in ((3, 825, 520, 9), (4, 717, 555, 10),
                              (5, 744, 555, 11), (6, 771, 555, 12),
                              (7, 798, 555, 13), (12, 798, 555, 11)):
            with self.subTest(slot=slot):
                target = self.frame[y-r:y+r, x-r:x+r]
                self.assertEqual(self.match(slot, target), "candidate")

    def test_original_hit_still_checks_wide_candidates(self):
        self.assertEqual(self.match(7, self.frame[541:563, 785:807]), "candidate")

    def test_fallback_keeps_score_brightness_and_original_rival(self):
        target = self.frame[544:566, 787:809]
        for options in (dict(score=149), dict(brightness=200), dict(score=140, rival=155)):
            with self.subTest(options=options):
                self.assertIsNone(self.match(7, target, **options))

    def test_wide_centers_for_borderless_aspect(self):
        # Slot 3 (RMB) at wide borderless center (841, 518), size=20
        target = self.frame[508:528, 831:851]
        self.assertEqual(self.match(3, target), "candidate")

    def test_wide_centers_not_blocked_when_original_center_is_dark_border(self):
        # Original slot 1 center (770, 518) is dark/flat border, while wide center (791, 518) has icon
        frame = self.frame.copy()
        frame[505:532, 757:784] = 10
        self.frame = frame
        target = self.frame[508:528, 781:801]
        self.assertEqual(self.match(1, target), "candidate")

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
