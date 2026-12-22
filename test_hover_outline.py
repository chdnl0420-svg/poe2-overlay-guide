import cv2
import numpy as np
import pytest
from play_runtime.hover_outline import boss_cursor_lock

@pytest.fixture
def boss_scene(monkeypatch):
    monkeypatch.setitem(
        boss_cursor_lock.__globals__,
        "same_title",
        lambda bar, title: bar[2] == title,
    )

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    bar = ("boss", 80, "Test Boss", None)
    box = {
        "trackId": 1,
        "x": 430,
        "y": 220,
        "w": 100,
        "h": 136,
        "aimX": 480,
        "aimY": 288,
        "bossTitle": "Test Boss",
        "live": True,
        "eligible": True,
        "confirmed": True,
        "misses": 0,
        "markLocked": False,
        "markPoint": None,
        "hits": 0,
    }
    return frame, bar, box, (480, 288)


def test_correct_outline(boss_scene):
    frame, bar, box, aim = boss_scene
    cv2.ellipse(frame, aim, (30, 45), 0, 0, 360, (0, 0, 255), 2)
    assert boss_cursor_lock(frame, bar, box, aim)


def test_full_red(boss_scene):
    frame, bar, box, aim = boss_scene
    frame[:] = (0, 0, 255)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_filled_glow(boss_scene):
    frame, bar, box, aim = boss_scene
    cv2.ellipse(frame, aim, (25, 35), 0, 0, 360, (0, 0, 255), -1)
    assert not boss_cursor_lock(frame, bar, box, aim)


@pytest.mark.parametrize("thickness", [1, 2, 4, 8, 16])
def test_horizontal_bar(boss_scene, thickness):
    frame, bar, box, aim = boss_scene
    cv2.line(frame, (430, 288), (530, 288), (0, 0, 255), thickness)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_top_bar_alone(boss_scene):
    frame, bar, box, aim = boss_scene
    cv2.rectangle(frame, (200, 20), (760, 35), (0, 0, 255), -1)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_no_mark(boss_scene):
    frame, bar, box, aim = boss_scene
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_fresh_mark(boss_scene):
    frame, bar, box, aim = boss_scene
    box.update(markLocked=True, markPoint=aim, hits=2)
    assert boss_cursor_lock(frame, bar, box, aim)


@pytest.mark.parametrize(
    "locked,point,hits",
    [
        (False, (480, 288), 2),
        (True, None, 2),
        (True, (480, 288), 1),
        (True, (480, 288), 0),
    ],
)
def test_incomplete_mark(boss_scene, locked, point, hits):
    frame, bar, box, aim = boss_scene
    box.update(markLocked=locked, markPoint=point, hits=hits)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_wrong_title(boss_scene):
    frame, bar, box, aim = boss_scene
    box.update(bossTitle="Other Boss", markLocked=True, markPoint=aim, hits=2)
    cv2.ellipse(frame, aim, (30, 45), 0, 0, 360, (0, 0, 255), 2)
    assert not boss_cursor_lock(frame, bar, box, aim)


@pytest.mark.parametrize(
    "change",
    [
        {"live": False},
        {"eligible": False},
        {"confirmed": False},
        {"misses": 1},
        {"dead": True},
        {"dying": True},
        {"deathPending": True},
        {"state": "DEAD"},
        {"trackId": None},
    ],
)
def test_invalid_track_overrides_mark(boss_scene, change):
    frame, bar, box, aim = boss_scene
    box.update(markLocked=True, markPoint=aim, hits=2)
    box.update(change)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_outside_box(boss_scene):
    frame, bar, box, aim = boss_scene
    box.update(markLocked=True, markPoint=aim, hits=2)
    assert not boss_cursor_lock(frame, bar, box, (600, 288))


def test_zero_boss_hp(boss_scene):
    frame, bar, box, aim = boss_scene
    box.update(markLocked=True, markPoint=aim, hits=2)
    assert not boss_cursor_lock(frame, ("boss", 0, bar[2], None), box, aim)


def test_one_sided_outline(boss_scene):
    frame, bar, box, aim = boss_scene
    cv2.ellipse(frame, aim, (30, 45), 0, 90, 270, (0, 0, 255), 2)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_outline_above_cursor(boss_scene):
    frame, bar, box, aim = boss_scene
    cv2.ellipse(frame, (480, 250), (25, 18), 0, 0, 360, (0, 0, 255), 2)
    assert not boss_cursor_lock(frame, bar, box, aim)


def test_irregular_outline():
    from play_runtime.hover_outline import outline_center
    frame = np.zeros((576, 960, 3), np.uint8)
    red = (0, 0, 255)
    for a in range(0, 360, 30):
        cv2.ellipse(frame, (753, 245), (60, 100), 0, a, a+25, red, 2)
    c = outline_center(frame, (786, 344), True)
    assert c is not None and np.linalg.norm(np.subtract(c, (753, 245))) < 10

    frame.fill(0)
    cv2.ellipse(frame, (480, 288), (13, 20), 0, 0, 360, red, 1)
    c = outline_center(frame, (480, 288))
    assert c is not None and np.linalg.norm(np.subtract(c, (480, 288))) < 4

    frame.fill(0)
    cv2.ellipse(frame, (480, 288), (30, 45), 0, 0, 360, red, -1)
    assert outline_center(frame, (480, 288)) is None

    frame.fill(0)
    cv2.line(frame, (420, 288), (540, 288), red, 2)
    assert outline_center(frame, (480, 288)) is None
