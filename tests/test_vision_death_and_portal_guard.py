from __future__ import annotations

import cv2
import numpy as np

from play_runtime import poe2_checkpoint as cp
from play_runtime import poe2_local_reflex_bot as bot


def test_hp_globe_top_vignette_noise_returns_zero_and_revive_point() -> None:
    # 960x576 dark death screen: top 15% of HP globe has red death vignette, bottom 75% empty
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    # HP ROI is y=0.82..0.97 (472..558), x=0.025..0.105 (24..100)
    # Paint red ONLY on top 12 rows of HP globe (vignette bleed), leave bottom empty
    frame[478:492, 40:80] = (15, 20, 220)
    # Paint red '사망했습니다' death banner in [384:410, 423:539]
    frame[390:405, 440:520] = (10, 15, 210)

    hp, _ = bot.estimate_hp_mp_ratio_bgr(frame)
    assert hp == 0.0
    assert cp._banner_visible(frame) is True
    pt = cp.revive_point_from_overlay(frame)
    assert pt is not None
    assert 420 <= pt[0] <= 540 and 410 <= pt[1] <= 450


def test_alive_hp_globe_returns_high_hp_and_no_revive() -> None:
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    # Alive globe filled from bottom up (75% full)
    frame[495:555, 35:85] = (15, 20, 220)
    hp, _ = bot.estimate_hp_mp_ratio_bgr(frame)
    assert hp > 0.55
    assert cp.revive_point_from_overlay(frame) is None


def test_lantern_glow_does_not_flood_forbidden_zone() -> None:
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    # Draw 4 warm glowing cabin lanterns with diffuse warm halos
    for cx, cy in ((260, 220), (380, 310), (620, 240), (700, 350)):
        cv2.circle(frame, (cx, cy), 24, (30, 130, 210), -1)  # diffuse warm halo
        cv2.circle(frame, (cx, cy), 8, (15, 110, 245), -1)   # bright orange core
    exits = bot.detect_zone_portal_exits_bgr(frame)
    assert len(exits) == 0
    zones = bot.build_interaction_zones_bgr(frame)
    assert float(np.mean(zones.forbidden > 0)) < 0.10
    # Monster at (485, 146) must not be blocked
    assert int(zones.forbidden[146, 485]) == 0
