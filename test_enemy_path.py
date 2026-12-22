import cv2
import numpy as np

from play_runtime.boss_death import learned_windup
from play_runtime.poe2_boss_patterns import AttackPattern, attack_segment


def test_windup_starts_at_enemy_and_covers_player():
    for mode in ("away", "lateral"):
        cue = learned_windup((260, 271, "slam", mode), "boss")
        assert attack_segment(cue) == ((260, 271), (544, 271))
        assert np.allclose(cue.outline.mean(axis=0), cue.center)
        assert cv2.pointPolygonTest(cue.outline, (480, 271), False) < 0
        assert cv2.pointPolygonTest(cue.area, (480, 271), False) > 0
        assert cv2.pointPolygonTest(cue.area, (370, 271), False) > 0


def test_weapon_path_and_stationary_area():
    for kind in ("charge", "projectile"):
        cue = AttackPattern(kind, np.empty((0, 2)), (800, 200), 12)
        assert attack_segment(cue) is None
        cue.velocity = (-500, 100)
        assert attack_segment(cue) == ((800, 200), (600, 240))
        cue.kind = "circle"
        assert attack_segment(cue) is None
