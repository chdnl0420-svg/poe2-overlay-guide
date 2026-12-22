import cv2
import numpy as np
import pytest
from play_runtime import red_windup as rw


BOSS = ("boss", .8, "Boss A", None)
BOX = dict(kind="motion", largeBody=True, aimX=100, aimY=100)
RED = (0, 30, 255)


def scene(kind="empty"):
    frame = np.zeros((200, 200, 3), np.uint8)
    if kind in ("glow", "outline"):
        cv2.ellipse(frame, (100, 96), (23, 27), 0, 0, 360,
                    RED, -1 if kind == "glow" else 2)
    elif kind == "bar":
        cv2.rectangle(frame, (68, 87), (132, 94), RED, -1)
    elif kind == "ground":
        cv2.circle(frame, (100, 115), 62, RED, -1)
    return frame


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setattr(rw, "same_title", lambda bar, old: bar[2] == old,
                        raising=False)
    return rw.RedWindup()


def test_body_glow(detector):
    assert detector.update(scene(), BOSS, BOX, 0) is None
    assert detector.update(scene("glow"), BOSS, BOX, .1) == (100, 100)


@pytest.mark.parametrize("kind", ["outline", "bar", "ground"])
def test_false_positive(detector, kind):
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene(kind), BOSS, BOX, .1) is None


def test_rare(detector):
    rare = ("rare", .8, "Rare A", None)
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), rare, BOX, .1) is None


def test_repeat(detector):
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), BOSS, BOX, .1) == (100, 100)
    for t in (.2, .6, 1.0, 1.4):
        assert detector.update(scene("glow"), BOSS, BOX, t) is None
    detector.update(scene(), BOSS, BOX, 1.5)
    assert detector.update(scene("glow"), BOSS, BOX, 1.6) == (100, 100)


def test_cooldown(detector):
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), BOSS, BOX, .1) == (100, 100)
    detector.update(scene(), BOSS, BOX, .2)
    assert detector.update(scene("glow"), BOSS, BOX, .3) is None


def test_title_switch(detector):
    other = ("boss", .9, "Boss B", None)
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), BOSS, BOX, .1) == (100, 100)
    assert detector.update(scene("glow"), other, BOX, .2) is None
    detector.update(scene(), other, BOX, .3)
    assert detector.update(scene("glow"), other, BOX, .4) == (100, 100)


def test_boss_hold(detector):
    held = dict(BOX, kind="boss_hold", bossTitle=True)
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), BOSS, held, .1) is None
    held["markLocked"] = True
    assert detector.update(scene("glow"), BOSS, held, .2) == (100, 100)


def test_stale_baseline(detector):
    detector.update(scene(), BOSS, BOX, 0)
    assert detector.update(scene("glow"), BOSS, BOX, .7) is None
