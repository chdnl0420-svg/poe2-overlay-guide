import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from play_runtime import farm_travel as travel


class DeathPortalTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(farmingFallback=True, farmDestination="goal")
        self.state = dict(currentZone="field", lastHpRatio=1, mode="MOVE")
        self.app = NS(root=Path("."), manual=False, passive_open=False,
                      stop=NS(is_set=lambda: False), farm_next=0, ready=lambda: True,
                      capture=Mock(return_value=(None, np.zeros((576,960,3), np.uint8))))
        self.label = Mock(return_value=None)
        self.step = Mock(return_value={"ok": True})
        mocks = patch.multiple(travel, read=lambda _: self.state, log_event=Mock(),
            step=self.step, service_label=self.label, waypoint_name=lambda _: None,
            passive_text=lambda _: [], destination_tab=lambda _: None,
            detect_ui_headers=lambda _: NS(visible_panels=set()))
        mocks.start()
        self.addCleanup(mocks.stop)

    def tick(self, now):
        return travel.local_reset(self.app, self.info, now)

    def test_wait_rechecks_then_waits_for_zone(self):
        self.tick(10)
        self.assertGreaterEqual(self.app.review_until, 15)
        self.tick(10.1)
        self.assertEqual(self.app.capture.call_count, 1)
        self.tick(10.25)
        self.label.return_value = (200, 250)
        self.tick(10.5)
        self.step.assert_called_with(self.app, "enter", death_info=self.info)
        self.tick(13)
        self.assertEqual(self.step.call_count, 2)
        self.state["currentZone"] = "town"
        self.label.return_value = None
        self.tick(13.1)
        self.assertEqual(self.step.call_count, 3)

    def test_failed_verification_preserves_original_deadline(self):
        self.tick(10)
        self.label.return_value = (200, 250)
        self.step.return_value = {"ok": False}
        self.tick(14.5)
        self.label.return_value = None
        self.tick(14.75)
        self.assertFalse(self.tick(15))
        self.assertEqual(self.step.call_count, 2)
        self.assertEqual(self.app.review_until, 0)

    def test_boss_preempts_timer(self):
        self.tick(10)
        self.state["bossPattern"] = True
        self.assertFalse(self.tick(10.1))
        self.assertEqual(self.app.review_until, 0)

    def test_gold_keeps_original_timer(self):
        self.info["goldFarming"] = True
        self.tick(10)
        self.assertEqual(self.app.farm_next, 15)
