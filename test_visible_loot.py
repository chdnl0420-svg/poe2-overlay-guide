import unittest
from unittest.mock import patch

import numpy as np

from play_runtime.loot_return import LootReturn


class VisibleLootTest(unittest.TestCase):
    def setUp(self):
        self.drops = LootReturn()
        self.frame = np.zeros((80, 160, 3), np.uint8)
        self.mask = np.zeros(self.frame.shape[:2], bool)
        self.agent = dict(mode="MOVE", detectedMonsters=0, lastHpRatio=.65)
        self.rect = (15, 10, 40, 12)
        scanner = patch("play_runtime.computer.find_labels", return_value=[self.rect])
        self.scan = scanner.start()
        self.addCleanup(scanner.stop)

    def check_frame(self, now, safe=True):
        return self.drops.visible_wait(self.frame, self.mask, self.agent, now, safe)

    def test_no_atlas_or_combat_and_bounded_retry(self):
        self.assertEqual(self.check_frame(10), 1)
        self.assertTrue(self.check_frame(11.4))
        self.assertEqual(self.scan.call_count, 1)
        self.scan.return_value = [(30, 15, 40, 12)]
        self.assertFalse(self.check_frame(11.6))
        self.assertFalse(self.check_frame(12.49))
        self.assertEqual(self.scan.call_count, 1)
        self.assertFalse(self.check_frame(12.5))
        self.assertEqual(self.scan.call_count, 2)
        self.assertFalse(self.check_frame(14))
        self.assertTrue(self.check_frame(20))

    def test_safety_interrupts_hold(self):
        self.agent.update(mode="COMBAT", detectedMonsters=1)
        self.assertTrue(self.check_frame(1))
        self.agent.update(lastHpRatio=.64)
        self.assertFalse(self.check_frame(1.1))
        self.agent.update(detectedMonsters=2)
        self.assertFalse(self.check_frame(1.2))
        self.agent.update(detectedMonsters=0)
        self.assertFalse(self.check_frame(1.3, False))
        self.assertEqual(self.scan.call_count, 1)

    def test_forbidden_and_magic(self):
        self.mask[:] = True
        self.assertFalse(self.check_frame(1))
        self.mask[:] = False
        self.frame[:] = (255, 0, 0)
        self.assertFalse(self.check_frame(2))
        self.frame[:] = 0
        self.assertTrue(self.check_frame(3))

    def test_only_currency_counted_without_atlas(self):
        blue = (10, 10, 40, 12)
        currency = (70, 10, 40, 12)
        self.scan.return_value = [blue, currency]
        self.frame[10:22, 10:50] = (255, 0, 0)
        self.frame[10:22, 70:110] = (170, 195, 210)
        self.assertEqual(self.check_frame(10), 1)
        self.mask[16, 90] = True  # Block only the currency label.
        self.assertEqual(self.check_frame(19), 0)
