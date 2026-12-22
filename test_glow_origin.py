import numpy as np

from play_runtime.boss_death import learned_windup
from play_runtime.poe2_local_reflex_bot import _boss_pattern_payload
from play_runtime.red_windup import RedWindup
from test_boss_glow import _synthetic_frame, _synthetic_glow


def test_red_windup_glow_origin_when_body_box_lost():
    frame = _synthetic_glow(_synthetic_frame(), (640, 230))
    bar = ("boss", 80, np.ones((11, 352), np.uint8), None)

    windup = RedWindup()
    point = windup.update(frame, bar, None, 1.0)

    assert point is not None
    assert windup.location == point
    assert abs(point[0] - 640) <= 32
    assert abs(point[1] - 230) <= 35

    cue = learned_windup((*point, "red_glow", "lateral"), bar[2])
    assert cue is not None

    shot = dict(
        imageWidth=960,
        imageHeight=576,
        cropWidth=1920,
        cropHeight=1152,
        cropX=135,
        cropY=55,
    )
    payload = _boss_pattern_payload(cue, shot, (480, 400), "Space")

    expected_origin = {
        "x": shot["cropX"] + round(point[0] * shot["cropWidth"] / shot["imageWidth"]),
        "y": shot["cropY"] + round(point[1] * shot["cropHeight"] / shot["imageHeight"]),
    }
    expected_escape = {
        "x": shot["cropX"] + round(480 * shot["cropWidth"] / shot["imageWidth"]),
        "y": shot["cropY"] + round(400 * shot["cropHeight"] / shot["imageHeight"]),
    }

    assert payload is not None
    assert payload["attackFrom"] == expected_origin
    assert payload["escapePoint"] == expected_escape
    assert payload["attackFrom"] != payload["escapePoint"]
    assert payload["state"] == "ROLL"
