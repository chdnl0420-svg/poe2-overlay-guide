import cv2
import numpy as np
import pytest

import play_runtime.roll_relock as relock_module
from play_runtime.roll_relock import RollRelock
from play_runtime.roll_tracker import track_after_roll


def scene(seed=42):
    rng = np.random.default_rng(seed)
    image = rng.integers(15, 125, (576, 960, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 1)
    for _ in range(650):
        center = tuple(map(int, rng.integers((0, 0), (960, 576))))
        color = tuple(map(int, rng.integers(15, 150, 3)))
        cv2.circle(image, center, int(rng.integers(2, 12)), color, -1)
    return image


def pan(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (960, 576))


def sprite():
    rng = np.random.default_rng(91)
    patch = rng.integers(0, 90, (48, 48, 3), dtype=np.uint8)
    patch += np.uint8([35, 85, 155])
    cv2.line(patch, (4, 6), (43, 41), (30, 55, 115), 5)
    return patch


def paste(image, center, patch):
    x, y = center
    image[y-24:y+24, x-24:x+24] = patch


@pytest.mark.parametrize("dx,dy", [(90, -34), (220, 48), (300, -60), (-260, 38)])
def test_wide_pan_moving_deformed_sprite(dx, dy):
    background = scene()
    anchor = (320, 185) if dx > 0 else (690, 165)
    target = (anchor[0] + dx + 54, anchor[1] + dy + 24)
    before = background.copy()
    current = pan(background, dx, dy)
    patch = sprite()
    paste(before, anchor, patch)
    deformed = patch.copy()
    deformed[:20] = np.roll(deformed[:20], 7, axis=1)
    deformed[28:, 10:25] = (50, 110, 195)
    paste(current, target, deformed)
    result = track_after_roll(before, current, anchor,(dx,dy))
    assert result is not None
    assert np.linalg.norm(np.subtract(result, target)) <= 14


def test_static_pan_only():
    before = scene()
    paste(before, (310, 175), sprite())
    current = pan(before, 248, -32)
    assert track_after_roll(before, current, (310, 175),(248,-32)) is None


def test_no_overlap():
    before, current = scene(17), scene(83)
    assert track_after_roll(before, current, (310, 175),(248,-32)) is None


def test_anchor_outside_overlap():
    before = scene()
    paste(before, (820, 180), sprite())
    assert track_after_roll(before, pan(before, 260, 0), (820, 180),(260,0)) is None


def test_ambiguous_candidates():
    background = scene()
    before = background.copy()
    current = pan(background, 200, 0)
    patch = sprite()
    paste(before, (430, 155), patch)
    paste(current, (570, 155), patch)
    paste(current, (690, 155), patch)
    assert track_after_roll(before, current, (430, 155),(200,0)) is None


@pytest.fixture
def armed_relock(monkeypatch):
    monkeypatch.setattr(
        relock_module, "same_title",
        lambda bar, title: np.array_equal(bar[2], title),
    )
    title = np.arange(32, dtype=np.uint8).reshape(4, 8)
    bar = ("boss", 0.8, title.copy())
    previous = {"cursorBoss": True, "trackId": 7, "bossTitle": title}
    relock = RollRelock()
    relock.arm(previous, 10.0)
    before = scene()
    anchor = (320, 185)
    patch = sprite()
    paste(before, anchor, patch)
    relock.remember_view(before, anchor, patch, 10.0)
    return relock, bar, before, anchor, patch


def test_relock_predicts_hover_candidate(armed_relock):
    relock, bar, before, anchor, patch = armed_relock
    current = pan(scene(), 220, 48)
    target = (anchor[0] + 220 + 54, anchor[1] + 48 + 24)
    paste(current, target, patch)
    expected_before = before.copy()
    before.fill(0)
    patch.fill(0)

    def estimate(first, second):
        assert np.array_equal(first, expected_before)
        assert second is current
        return 220, 48, 0.95

    box = relock.predict(current, bar, 10.2, estimate)
    assert box is not None
    assert np.linalg.norm(np.subtract((box["aimX"], box["aimY"]), target)) <= 14
    assert box["kind"] == "motion"
    assert box["trackId"] == -92
    assert box["hits"] == 2 and box["misses"] == 0
    assert box["state"] == "ALIVE_CONFIRMED"
    assert box["attackAllowed"] and box["confirmed"]
    assert box["rollPrediction"] and box["rollRelock"]
    assert not box["marked"] and not box["frozen"]
    assert np.array_equal(box["bossTitle"], bar[2])
    assert box["x"] <= box["aimX"] < box["x"] + box["w"] <= 960
    assert box["y"] <= box["aimY"] < box["y"] + box["h"] <= 576


def test_relock_limits_attempts_and_rejects_duplicates(armed_relock, monkeypatch):
    relock, bar, before, anchor, patch = armed_relock
    calls = []

    def track(first, current, point, shift, ref):
        assert point == anchor
        assert shift == (90, -34)
        assert np.array_equal(ref, patch)
        calls.append(current)
        return 8, 570

    monkeypatch.setattr(relock_module, "track_after_roll", track)
    estimate = lambda *_: (90, -34, 1.0)
    current = pan(before, 90, -34)
    assert relock.predict(before.copy(), bar, 10.1, estimate) is None
    assert relock.predict(current, bar, 10.0, estimate) is None
    first = relock.predict(current, bar, 10.2, estimate)
    assert (first["x"], first["y"], first["w"], first["h"]) == (0, 546, 32, 30)
    assert relock.predict(current.copy(), bar, 10.3, estimate) is None
    current[0, 0] ^= 1
    assert relock.predict(current, bar, 10.2, estimate) is None
    assert relock.predict(current, bar, 10.1, estimate) is None
    assert relock.predict(current, bar, 10.4, estimate) is not None
    current[0, 0] ^= 2
    assert relock.predict(current, bar, 10.5, estimate) is None
    assert len(calls) == 2


def test_relock_failed_estimates_consume_attempts(armed_relock):
    relock, bar, before, _, _ = armed_relock
    calls = []

    def estimate(*args):
        calls.append(args)
        return None

    for i in range(3):
        current = pan(before, 80 + i, 0)
        assert relock.predict(current, bar, 10.1 + i * 0.1, estimate) is None
    assert len(calls) == 2


@pytest.mark.parametrize("invalid", [None, ("boss", 0), ("normal", 1), ("other", 1)])
def test_relock_requires_same_living_boss(armed_relock, invalid):
    relock, bar, before, _, _ = armed_relock
    if invalid is not None:
        kind, hp = invalid
        title = bar[2]
        if kind == "other":
            kind, title = "boss", title + 1
        invalid = (kind, hp, title)
    current = pan(before, 90, 0)
    assert relock.predict(current, invalid, 10.1, lambda *_: pytest.fail()) is None
    if invalid is not None:
        assert not relock.waiting


def test_relock_prediction_timeout_independent_of_priority(armed_relock):
    relock, bar, before, _, _ = armed_relock
    current = pan(before, 90, 0)
    assert relock.predict(current, bar, 9.9, lambda *_: pytest.fail()) is None
    relock.prioritize([], bar, 11.4)
    assert relock.predict(current, bar, 11.5, lambda *_: pytest.fail()) is None
    assert relock.waiting


def test_relock_new_roll_discards_previous_view(armed_relock):
    relock, bar, before, anchor, _ = armed_relock
    current = pan(before, 90, 0)
    assert relock.rolled_again(bar, 10.3)
    assert relock.predict(current, bar, 10.4, lambda *_: pytest.fail()) is None
    relock.remember_view(before, anchor, None, 10.4)
    relock.clear()
    assert relock.predict(current, bar, 10.5, lambda *_: pytest.fail()) is None


def test_relock_prediction_priority(armed_relock):
    relock, bar, _, _, _ = armed_relock
    body = {"aimX": 100, "aimY": 120, "largeBody": True, "hits": 2}
    prediction = dict(body, aimX=200, bossTitle=bar[2], confirmed=True,
                      rollPrediction=True, trackId=-92)
    outline = dict(body, aimX=300, outlineVerified=True)
    mark = dict(body, aimX=400, markLocked=True)
    assert relock.prioritize([body, prediction], bar, 10.1)["aimX"] == 200
    assert relock.prioritize([prediction, outline], bar, 10.2)["aimX"] == 300
    assert relock.prioritize([outline, prediction, mark], bar, 10.3)["aimX"] == 400
