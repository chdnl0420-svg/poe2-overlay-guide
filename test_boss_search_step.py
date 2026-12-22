from types import SimpleNamespace

import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.boss_goal import BossGoal


def test_search_delay_and_reset():
    goal = BossGoal()
    assert not goal.search_ready(1, True)
    assert not goal.search_ready(1.49, True)
    assert goal.search_ready(1.5, True)
    assert not goal.search_ready(2, False)
    assert not goal.search_ready(2.1, True)
    goal.clear()
    assert not goal.search_ready(3, True)


def test_search_skips_blocked_and_loot(monkeypatch):
    frame = np.zeros((500, 900, 3), np.uint8)
    view = SimpleNamespace(navigation={"originImg": (450, 250)}, zones=None,
                           hazards=[], hsv=frame)
    monkeypatch.setattr(bot, "safe_move_point", lambda a, p: p[1] <= 250)
    monkeypatch.setattr(bot, "attack_marker", lambda *args: False)
    monkeypatch.setattr(bot, "ground_label_at", lambda *args: False)
    monkeypatch.setattr(bot, "_escape_floor_score", lambda *args: 1)
    monkeypatch.setattr(bot, "detect_ground_loot_label_candidates_bgr",
                        lambda *args: [(440, 140, 20, 120)])
    point = bot.boss_search_step(view, frame, (500, 250), {}, 1, 0)
    assert point and point[1] <= 250 and abs(point[0]-450) > 10
    monkeypatch.setattr(bot, "safe_move_point", lambda *args: False)
    assert bot.boss_search_step(view, frame, None, {}, 1, 0) is None


def test_glow_matches_only_glow():
    class Patterns:
        rows = [{"trigger": "red_glow"}, {"trigger": "body"}]

        def match(self, frame, zone, bar, shift, glow):
            assert self.rows == [{"trigger": "red_glow"}]
            self.response = "step"
            return (*glow, "slam", "away") if zone else None

    patterns = Patterns()
    args = (None, None, (21, 35))
    assert bot.boss_alert(patterns, None, "zone", *args) == ((21, 35, "slam", "away"), "step")
    assert bot.boss_alert(patterns, None, "", *args) == ((21, 35, "red_glow", "lateral"), "roll")
    assert len(patterns.rows) == 2
