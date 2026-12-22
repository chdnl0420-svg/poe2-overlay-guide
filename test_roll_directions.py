import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.boss_death import learned_windup
from play_runtime.poe2_boss_patterns import AttackPattern, attack_segment


PLAYER = (480, 271)


def choose(cue, allowed=lambda p: True, ready=True):
    mask = np.zeros((576, 960), np.uint8)
    view = SimpleNamespace(
        zones=SimpleNamespace(forbidden=mask), hsv=np.full((576, 960, 3), 100, np.uint8),
        navigation={"renderInfo": {"roiRect": (0, 0, 960, 576), "wallGrid": mask}},
        patterns=[cue], danger=cue,
    )
    with patch.object(bot, "safe_move_point", lambda _, p: allowed(p)), patch.object(
        bot, "_map_step", lambda nav, center, p: p
    ):
        return bot.choose_boss_escape(view, roll_ready=ready)


def test_velocity_overrides_origin_and_swaps_side_at_shortest_roll():
    for kind in ("line", "charge", "projectile"):
        cue = AttackPattern(kind, np.int32([[375,265],[385,265],[385,277],[375,277]]),
                            (380,271), 6, velocity=(0,300))
        assert choose(cue, lambda p: 480 < p[0] <= 600) == (598,271)
        assert choose(cue, lambda p: p[1] < 270) is None
        assert attack_segment(cue) == ((380,271),(380,391))


def test_learned_shape_and_blocked_sides():
    for kind in ("line", "charge", "projectile", "slam"):
        cue = learned_windup((340,271,kind,"lateral" if kind == "slam" else "away"), None)
        assert choose(cue, lambda p: p[1] < 271) == (480,98)
        assert choose(cue, lambda p: p[0] > 480) is None
        assert attack_segment(cue) == ((340,271),(544,271))


def test_area_priority_diagonal_and_step():
    for kind in ("circle", "ground", "cone", "slam", "red_glow"):
        cue = learned_windup((340,271,kind,"away" if kind == "slam" else "lateral"), None)
        assert attack_segment(cue) == ((340,271),(544,271))
        assert choose(cue, lambda p: p[0] < 630) == (624,271)
        x, y = choose(cue, lambda p: p[1] != 271)
        assert x > 480 and y != 271
        assert choose(cue, lambda p: p[0] <= 480) is None
        assert choose(cue, ready=False) == (572,271)


def test_centered_area_fallback():
    cue = learned_windup((*PLAYER,"circle","away"), None)
    cue.last_away = math.pi
    cue.boss_position = (480,180)
    assert choose(cue) == (480,444)
    cue.boss_position = None
    assert choose(cue) == (307,271)
    cue.last_away = None
    assert choose(cue, lambda p: p == (653,271)) == (653,271)
