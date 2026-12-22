from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


@pytest.fixture
def scene(monkeypatch):
    frame = np.zeros((540, 960, 3), np.uint8)
    zones = SimpleNamespace(forbidden=np.zeros(frame.shape[:2], bool))
    monkeypatch.setattr(bot, "outline_center", lambda *args: (315, 220))
    monkeypatch.setattr(bot, "ground_label_at", lambda *args: False)
    monkeypatch.setattr(bot, "red_outline", lambda *args: False)
    monkeypatch.setattr(bot, "special_bar", lambda *args: None)
    monkeypatch.setattr(bot, "log_event", lambda *args, **kwargs: None)
    def acquire(boxes, bar=None):
        bot._cursor_outline(frame, zones, (300, 220), boxes, bar,
                            SimpleNamespace(active=False), None, None, 100)
        return bot._aim_for_target(boxes, zones)
    return acquire, frame, zones


def test_body_search_center_requires_live_matching_boss(scene, monkeypatch):
    _, frame, _ = scene
    aim = (300, 220)
    title = np.eye(32, dtype=np.uint8)
    box = dict(bodySearch=True, bossTitle=title)
    monkeypatch.setattr(bot, "special_bar", lambda frame: ("boss", 1, title))
    monkeypatch.setattr(bot, "outline_center",
                        lambda frame, point, large: (315, 220) if large and point == aim else None)
    assert bot._hover_outline_matches(frame, aim, box)
    for strict in (dict(mapTemplate=True), dict(aiOnly=True)):
        assert not bot._hover_outline_matches(frame, aim, strict)
    for bar in (None, ("boss", 0, title), ("rare", 1, title), ("boss", 1, np.fliplr(title))):
        monkeypatch.setattr(bot, "special_bar", lambda frame: bar)
        assert not bot._hover_outline_matches(frame, aim, box)
    monkeypatch.setattr(bot, "special_bar", lambda frame: ("boss", 1, title))
    monkeypatch.setattr(bot, "outline_center", lambda *args: None)
    assert not bot._hover_outline_matches(frame, aim, box)


def test_red_only_and_fresh_recheck(scene, monkeypatch):
    acquire, frame, zones = scene
    monkeypatch.setattr(bot, "outline_center", lambda *args: None)
    assert acquire([], ("boss", 1, "title")) == (None, None)
    monkeypatch.setattr(bot, "red_outline", lambda *args: True)
    box, aim = acquire([])
    assert aim == (300, 220) and box["aimX"] == 300
    monkeypatch.setattr(bot, "red_outline", lambda *args: False)
    assert not bot._hover_outline_matches(frame, aim, box)
    zones.forbidden[220, 300] = True
    assert bot._aim_for_target([box], zones) == (None, None)


@pytest.mark.parametrize("bar", [None, ("magic", 1), ("rare", 1), ("boss", 1, "title")])
def test_keep_hover_and_bar_identity(scene, bar):
    acquire, _, _ = scene
    assert acquire([], bar)[1] == (300, 220)
    original = dict(kind="hp_bar", trackId=42, aimX=318, aimY=220,
                    x=285, y=190, w=60, h=80, marked=True)
    boxes = [original]
    box, aim = acquire(boxes, bar)
    assert boxes == [box] and box["trackId"] == 42 and box["marked"]
    assert aim == box["hoverCursor"] == (300, 220)
    assert "hoverCursor" not in original


@pytest.mark.parametrize("bad", [dict(misses=1), dict(state="DEAD_CONFIRMED"), dict(attackAllowed=False)])
def test_no_replacement_for_invalid_bar(scene, bad):
    boxes = [dict(kind="hp_bar", trackId=42, aimX=315, aimY=220, **bad)]
    assert scene[0](boxes) == (None, None)
    assert len(boxes) == 1 and "outlineVerified" not in boxes[0]


def test_unsafe_points_and_ambiguous_bars(scene, monkeypatch):
    acquire, _, zones = scene
    zones.forbidden[220, 315] = True
    assert acquire([]) == (None, None)
    zones.forbidden[:] = False
    monkeypatch.setattr(bot, "ground_label_at", lambda frame, point: point == (300, 220))
    assert acquire([]) == (None, None)
    monkeypatch.setattr(bot, "ground_label_at", lambda *args: False)
    boxes = [dict(kind="hp_bar", trackId=i, aimX=315+i, aimY=220,
                  x=285, y=190, w=60, h=80) for i in (1, 2)]
    acquire(boxes)
    assert len(boxes) == 2 and all("hoverCursor" not in b for b in boxes)
