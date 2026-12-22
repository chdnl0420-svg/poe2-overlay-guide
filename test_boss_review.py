import time
from threading import Event
from unittest.mock import Mock

import pytest

from play_runtime import boss_death as bd


import numpy as np

from play_runtime.boss_death import DeathPatterns


@pytest.fixture
def samples():
    rng = np.random.default_rng(42)
    frames = [np.full((576, 960, 3), 45, dtype=np.uint8) for _ in range(6)]
    texture = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for frame in frames[-2:]:
        frame[298:362, 548:612] = texture

    title = rng.integers(0, 2, (11, 352), dtype=np.uint8) * 255
    result = {
        "kind": "slam",
        "escape": "lateral",
        "frame": 4,
        "x": 484,
        "y": 274,
        "confidence": 0.92,
        "reason": "slam",
        "input_tokens": 3000,
        "output_tokens": 50,
        "cached_tokens": 0,
    }
    return "test_zone", title, frames, 1_700_000_000.0, result


def test_death_pattern_reload_and_match(tmp_path, samples):
    zone, title, frames, now, result = samples
    engine = DeathPatterns(tmp_path)
    engine.save(zone, title, frames, now, result)

    reloaded = DeathPatterns(tmp_path)
    frame = frames[-1]
    boss = ("boss", 50, title, None)
    different_title = np.bitwise_not(title)

    assert reloaded.match(frame, zone, boss) == (580, 330, "slam", "lateral")
    assert reloaded.match(frame, "other_zone", boss) is None
    assert reloaded.match(frame, zone, ("boss", 50, different_title, None)) is None
    assert reloaded.match(frame, zone, ("rare", 50, title, None)) is None
    assert reloaded.match(frames[0], zone, boss) is None


@pytest.mark.parametrize("case", ["low_confidence", "unknown", "static"])
def test_death_pattern_rejects_invalid_samples(tmp_path, samples, case):
    zone, title, frames, now, result = samples

    if case == "low_confidence":
        result["confidence"] = 0.1
    elif case == "unknown":
        result["kind"] = "unknown"
    elif case == "static":
        frames = [frames[-1].copy() for _ in range(6)]

    engine = DeathPatterns(tmp_path)
    engine.save(zone, title, frames, now, result)

    reloaded = DeathPatterns(tmp_path)
    boss = ("boss", 50, title, None)

    assert engine.match(frames[-1], zone, boss) is None
    assert reloaded.match(frames[-1], zone, boss) is None


@pytest.fixture
def death_runtime(tmp_path, monkeypatch, samples):
    zone, title, frames, now, result = samples
    review = Mock(return_value=result)

    monkeypatch.setattr(bd, "api_key", lambda: "test-key")
    monkeypatch.setattr(bd, "review_death", review)
    monkeypatch.setattr(bd, "log_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(bd.DeathPatterns, "_recap", lambda self, now: None)

    eng = bd.DeathPatterns(tmp_path)
    return eng, review


def observe_frames(eng, frames, zone, title, now, kind="boss"):
    for i, frame in enumerate(frames):
        timestamp = now - (len(frames) - 1 - i) * 0.15
        eng.observe(frame, zone, (kind, 80, title, None), timestamp)


def wait_until_idle(eng):
    deadline = time.monotonic() + 2.0
    while eng.busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not eng.busy, "Death review did not finish within 2 seconds"


def test_automatic_death_persists_and_matches_after_reload(
    tmp_path, samples, death_runtime
):
    zone, title, frames, now, result = samples
    eng, review = death_runtime

    observe_frames(eng, frames, zone, title, now)
    eng.died(zone, now)
    wait_until_idle(eng)

    review.assert_called_once()
    captured, recap, key, metrics = review.call_args.args
    assert len(metrics)==len(frames)
    assert len(captured) == len(frames)
    assert recap is None
    assert key == "test-key"

    assert any(path.is_file() for path in tmp_path.rglob("*"))

    reloaded = bd.DeathPatterns(tmp_path)
    match = reloaded.match(frames[-1], zone, ("boss",80,title,None))
    assert match is not None
    assert match[2:] == ("slam", "lateral")


@pytest.mark.parametrize(
    ("kind", "wrong_zone", "delay"),
    [
        pytest.param("rare", False, 0.0, id="rare"),
        pytest.param("boss", True, 0.0, id="wrong-zone"),
        pytest.param("boss", False, 5.0, id="stale"),
    ],
)
def test_unsafe_death_skips_review(
    samples, death_runtime, kind, wrong_zone, delay
):
    zone, title, frames, now, _ = samples
    eng, review = death_runtime

    observe_frames(eng, frames, zone, title, now, kind=kind)
    death_zone = f"{zone}-other" if wrong_zone else zone
    eng.died(death_zone, now + delay)
    wait_until_idle(eng)

    review.assert_not_called()


def test_different_deaths_queue_during_same_minute(samples, death_runtime):
    zone, title, frames, now, _ = samples
    eng, review = death_runtime
    eng.MIN_INTERVAL=.05
    now = (now // 60) * 60 + 10

    observe_frames(eng, frames, zone, title, now)
    eng.died(zone, now)
    wait_until_idle(eng)
    review.assert_called_once()

    observe_frames(eng, frames, zone, title, now + 20)
    eng.died(zone, now + 20)
    wait_until_idle(eng)

    assert review.call_count == 2


def test_death_while_review_busy_skips_duplicate(samples, death_runtime):
    zone, title, frames, now, result = samples
    eng, review = death_runtime
    started = Event()
    release = Event()

    def blocked_review(frames, recap, key, metrics):
        started.set()
        assert release.wait(timeout=2.0)
        return result

    review.side_effect = blocked_review

    observe_frames(eng, frames, zone, title, now)
    eng.died(zone, now)

    try:
        assert started.wait(timeout=2.0)
        assert eng.busy
        eng.died(zone, now + 0.1)
        review.assert_called_once()
    finally:
        release.set()
        wait_until_idle(eng)

    review.assert_called_once()


def test_learned_windup_includes_player_and_escapes_laterally(samples):
    _, title, _, _, _ = samples

    windup = bd.learned_windup((580, 330, "slam", "lateral"), title)

    assert windup is not None
    assert bd.cv2.pointPolygonTest(windup.area,(480,271),False)>=0
    assert windup.escape_mode == "lateral"


def synthetic_frames(movement, shift):
    rng = np.random.default_rng(42)
    before = np.zeros((576, 960, 3), dtype=np.uint8)
    texture = rng.integers(40, 256, (64, 80), dtype=np.uint8)
    texture = bd.cv2.GaussianBlur(texture, (3, 3), 0.7)
    before[239:303, 240:320] = texture[:, :, None]

    dx, dy = np.add(movement, shift)
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    current = bd.cv2.warpAffine(before, transform, (960, 576))
    return before, current


@pytest.mark.parametrize(
    "movement, shift, expected",
    [
        ((40, 0), (0, 0), (320, 271)),
        ((40, 0), (8, -6), (328, 265)),
        ((0, 0), (40, 0), None),
        ((-40, 0), (0, 0), None),
    ],
    ids=["approach", "approach_with_pan", "pan", "retreat"],
)
def test_incoming_slam(movement, shift, expected):
    before, current = synthetic_frames(movement, shift)
    result = bd.incoming_slam(before, current, shift, 0.1, 30)

    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert np.linalg.norm(np.subtract(result, expected)) < 15


from play_runtime.field_scan import FieldScan
from play_runtime.boss_death import death_window

def test_death_window_delayed_confirmation(monkeypatch):
    import threading
    from collections import deque

    import numpy as np

    scan = FieldScan.__new__(FieldScan)
    scan._cv = threading.Condition()
    scan._recent = deque(maxlen=20)

    def make_frame(value):
        return np.full((576, 960, 3), value, dtype=np.uint8)

    def fake_special_bar(frame):
        value = int(frame[0, 0, 0])
        if value == 0:
            return None
        if value == 1:
            return ("boss", "Previous Boss")
        return ("boss", "Current Boss")

    monkeypatch.setitem(death_window.__globals__, "special_bar", fake_special_bar)
    monkeypatch.setitem(
        death_window.__globals__, "same_title", lambda a, b: a[1] == b
    )

    samples = [(100.0 + i * 0.25, make_frame(i + 2)) for i in range(8)]
    scan._recent.extend([
        (97.0, make_frame(20)),
        (99.0, make_frame(21)),
        (99.5, make_frame(1)),
        *samples,
        (102.0, make_frame(0)),
        (102.5, make_frame(0)),
        (103.0, make_frame(0)),
    ])

    end = 103.0
    fallback = samples[::3]
    buffered = scan.recent_combat(end - 4.0, end)

    assert isinstance(buffered, tuple)
    assert all(end - 4.0 <= ts <= end for ts, _ in buffered)

    with scan._cv:
        scan._recent.clear()

    result = death_window(buffered, "Current Boss", fallback, end)

    assert [ts for ts, _ in result] == [ts for ts, _ in samples]
    assert all(actual is expected for (_, actual), (_, expected) in zip(result, samples))
    assert len({id(frame) for _, frame in result}) == 8

    stale = samples[:4]
    result = death_window(stale, "Current Boss", fallback, end)
    assert [ts for ts, _ in result] == [ts for ts, _ in fallback]

    result = death_window(samples[:3], "Current Boss", fallback, end)
    assert [ts for ts, _ in result] == [ts for ts, _ in fallback]

    duplicated = samples + [samples[-1], (101.8, samples[-1][1])]
    result = death_window(duplicated, "Current Boss", fallback, end)
    assert len(result) == 8
    assert len({id(frame) for _, frame in result}) == 8
    assert [ts for ts, _ in result] == sorted(ts for ts, _ in result)
