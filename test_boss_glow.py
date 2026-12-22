import cv2
import numpy as np
from play_runtime.red_windup import glowing_boss


def _synthetic_frame():
    return np.full((576, 960, 3), (25, 29, 34), dtype=np.uint8)


def _synthetic_glow(frame, center=(480, 250)):
    rng = np.random.default_rng(1701)
    cx, cy = center
    shape = np.zeros(frame.shape[:2], dtype=np.uint8)

    polygons = [
        [
            (-19, -41), (-3, -46), (12, -38), (15, -23),
            (9, -12), (17, 2), (12, 19), (5, 34),
            (-12, 37), (-19, 21), (-14, 7), (-23, -8),
            (-16, -22),
        ],
        [
            (-30, -35), (-43, -29), (-53, -13), (-48, 0),
            (-58, 17), (-48, 30), (-37, 17), (-33, 4),
            (-26, -5), (-30, -17),
        ],
        [
            (25, -33), (37, -39), (48, -24), (42, -10),
            (56, 3), (51, 18), (40, 12), (33, 0),
            (23, -8), (28, -19),
        ],
        [
            (24, 17), (35, 22), (42, 36), (55, 46),
            (48, 56), (31, 45), (21, 32),
        ],
        [
            (-19, 44), (-5, 43), (3, 53), (-4, 67),
            (-17, 62), (-25, 53),
        ],
    ]

    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.int32)
        points += np.array([cx, cy], dtype=np.int32)
        cv2.fillPoly(shape, [points], 255)

    ys, xs = np.nonzero(shape)
    n = xs.size

    frame[ys, xs, 0] = rng.integers(8, 36, n, dtype=np.uint8)
    frame[ys, xs, 1] = rng.integers(12, 48, n, dtype=np.uint8)
    frame[ys, xs, 2] = rng.integers(115, 256, n, dtype=np.uint8)

    return frame


def test_glowing_boss_dispersed_glow():
    frame = _synthetic_glow(_synthetic_frame())
    result = glowing_boss(frame, ("boss", 73.0))

    assert result is not None
    x, y = result
    assert type(x) is int
    assert type(y) is int
    assert abs(x - 480) <= 32
    assert abs(y - 250) <= 35


def test_glowing_boss_no_boss():
    frame = _synthetic_glow(_synthetic_frame())

    for bar in (
        None,
        (),
        ("boss",),
        ("normal", 100),
        ("rare", 80),
        ("boss", 0),
        ("boss", -1),
        ("boss", None),
        ("boss", float("nan")),
    ):
        assert glowing_boss(frame, bar) is None


def test_glowing_boss_outline_only():
    frame = _synthetic_frame()

    points = np.array(
        [
            (480, 176), (505, 192), (512, 217),
            (545, 230), (535, 273), (510, 260),
            (504, 311), (475, 323), (450, 294),
            (447, 263), (412, 275), (421, 224),
            (453, 210), (457, 188),
        ],
        dtype=np.int32,
    )

    cv2.polylines(frame, [points], True, (15, 20, 255), 2)

    assert glowing_boss(frame, ("boss", 65)) is None


def test_glowing_boss_horizontal_bars():
    frame = _synthetic_frame()

    for y in range(180, 321, 15):
        cv2.rectangle(frame, (395, y), (565, y + 7), (15, 20, 220), -1)
        cv2.line(frame, (395, y), (565, y), (30, 45, 255), 2)

    assert glowing_boss(frame, ("boss", 90)) is None


def test_glowing_boss_red_disk():
    frame = _synthetic_frame()
    cv2.circle(frame, (480, 250), 49, (12, 15, 245), -1)

    assert glowing_boss(frame, ("boss", 50)) is None


def test_glowing_boss_no_glow():
    frame = _synthetic_frame()

    assert glowing_boss(frame, ("boss", 100)) is None


def test_glowing_boss_projectile_sprites():
    frame = _synthetic_frame()
    rng = np.random.default_rng(42)

    for _ in range(35):
        x = int(rng.integers(415, 545))
        y = int(rng.integers(180, 320))
        cv2.circle(frame, (x, y), 4, (12, 25, 235), -1)
        cv2.circle(frame, (x, y), 2, (20, 40, 255), -1)

    assert glowing_boss(frame, ("boss", 61)) is None


def test_glowing_boss_ground_patch():
    frame = _synthetic_frame()
    rng = np.random.default_rng(77)
    shape = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.ellipse(shape, (480, 280), (82, 25), 0, 0, 360, 255, -1)

    ys, xs = np.nonzero(shape)
    frame[ys, xs, 0] = 15
    frame[ys, xs, 1] = 25
    frame[ys, xs, 2] = rng.integers(105, 256, xs.size, dtype=np.uint8)

    assert glowing_boss(frame, ("boss", 48)) is None


def test_glowing_boss_hud_exclusion():
    for center in ((480, 15), (480, 510), (25, 250), (925, 250)):
        frame = _synthetic_glow(_synthetic_frame(), center)
        assert glowing_boss(frame, ("boss", 87)) is None
