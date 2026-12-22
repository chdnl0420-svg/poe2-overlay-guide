from types import SimpleNamespace
from unittest.mock import Mock, patch

from play_runtime import poe2_local_reflex_bot as bot


def test_acquire_then_walk_without_waiting_for_burst():
    volley = SimpleNamespace(active=True, locked=False, started=1., last_step=1.)
    assert not bot._ice_walk_due(volley, 1.6)
    volley.locked = True
    assert bot._ice_walk_due(volley, 1.12)
    volley.last_step = 1.12
    assert not bot._ice_walk_due(volley, 1.16)
    assert bot._ice_walk_due(volley, 1.33)
    volley.active = False
    assert not bot._ice_walk_due(volley, 2.)


def test_walk_uses_orbit_and_rejects_blocked_ground():
    view = SimpleNamespace(navigation={"originImg": (480, 288)}, zones=Mock(),
                           hazards=[], hsv=None, boxes=[], patterns=[])
    frame = SimpleNamespace(shape=(576, 960))
    orbit = bot.AttackOrbit()
    with patch.object(bot, "detect_ground_loot_label_candidates_bgr", return_value=[]), \
         patch.object(bot, "safe_move_point", return_value=True) as safe, \
         patch.object(bot, "attack_marker", return_value=False), \
         patch.object(bot, "ground_label_at", return_value=False) as label, \
         patch.object(bot, "_escape_floor_score", return_value=1):
        def walk():
            return bot.boss_search_step(view, frame, (590, 288), {}, 1., 0, orbit=orbit)
        assert walk()[1] != 288
        with patch.object(orbit, "step", return_value=None):
            assert walk()[0] == 480
            side = orbit.side
            safe.side_effect = lambda _, p: p == (411, 288)
            assert walk() == (411, 288)
            assert orbit.side == side
            safe.side_effect = lambda _, p: p == (431, 288 + side*49)
            assert walk() == (431, 288 + side*49)
            assert orbit.side == -side
            safe.side_effect = None
        label.return_value = True
        assert walk() is None
        label.return_value = False
        safe.return_value = False
        assert walk() is None
