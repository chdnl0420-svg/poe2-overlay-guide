from unittest import TestCase
from unittest.mock import patch

import test_death_portal as fixtures
from play_runtime import farm_travel as travel
from play_runtime.controller import FallbackFarmTracker

real_step = travel.step


class TestOnePortal(TestCase):
    setUp = fixtures.DeathPortalTest.setUp
    tick = fixtures.DeathPortalTest.tick

    def test_worker_lost_reply_and_late_ui(self):
        self.app.storage = False
        self.app.safe_field = lambda _: True
        self.state.update(self.info)
        self.step.side_effect = real_step
        with patch.object(travel.time, "monotonic", return_value=10), \
                patch.object(travel, "marsh_camp", return_value=False), \
                patch.object(travel.bot, "game_window_matches", return_value=True), \
                patch.object(travel.bot, "call_worker", side_effect=TimeoutError) as worker:
            self.tick(10)
            self.app.inventory_opened = True
            self.tick(11)
            self.app.inventory_opened = False
            for t in range(12, 112):
                self.tick(t)
            worker.assert_called_once_with("game_panel", {"panel": "town_portal"})
            self.assertFalse(self.app.manual)
            self.assertEqual(self.app.review_until, 0)

    def test_gold_is_independent(self):
        self.tick(10)
        self.tick(16)
        self.info["goldFarming"] = True
        self.tick(17)
        self.step.assert_called_with(self.app, "portal")

    def test_interruption_and_more_deaths(self):
        farm = FallbackFarmTracker()
        with patch("play_runtime.controller.previous_combat_zone", return_value="goal"):
            for t in range(3):
                event = farm.record_death("field", t)
            self.assertEqual(event[0], "fallback_farming_start")
            self.info = farm.status("field")
            self.tick(10)
            self.state.update(mode="COMBAT")
            self.tick(11)
            farm.sync_travel(self.app, "", 16)
            self.state.update(mode="MOVE")
            for t in range(17, 117):
                farm.sync_travel(self.app, "field", t)
                self.assertFalse(farm.record_death("field", t))
                self.assertFalse(farm.destination())
                self.tick(t)
            self.assertEqual(self.app.review_until, 0)
            self.step.assert_called_once()
            farm.sync_travel(self.app, "other", 118)
            farm.sync_travel(self.app, "field", 119)
            for t in range(120, 123):
                event = farm.record_death("field", t)
            self.assertEqual(event[0], "fallback_farming_start")

    def test_failed_dispatch(self):
        self.step.return_value = {"ok": False}
        for t in range(100):
            self.tick(t)
        self.step.assert_called_once()
        self.assertEqual(self.app.review_until, 0)

    def test_existing_portal_no_transition(self):
        self.label.return_value = (200, 250)
        self.tick(10)
        self.label.return_value = None
        for t in range(11, 100):
            self.tick(t)
        self.step.assert_called_once_with(self.app, "enter", death_info=self.info)
        self.assertEqual(self.app.review_until, 0)
