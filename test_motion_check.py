import pytest

from play_runtime.motion_check import MotionCheck


def _cand(**overrides):
    base = dict(
        trackId=11,
        kind="motion",
        state="CANDIDATE",
        hits=2,
        misses=0,
        flowMag=2.0,
    )
    base.update(overrides)
    return base


def test_starts_hold_on_valid_candidate():
    mc = MotionCheck()
    assert mc.update(
        10.0,
        1,
        moving=True,
        allowed=True,
        shift=5,
        boxes=[],
        candidates=[_cand()],
    ) is True


def test_hold_persists_until_two_distinct_stable_frames_and_dedupes_frame_id():
    mc = MotionCheck()
    assert mc.update(10.0, 1, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.1, 2, moving=False, allowed=True, shift=3.0, boxes=[], candidates=[]) is True
    assert mc.update(10.2, 3, moving=False, allowed=True, shift=2.5, boxes=[], candidates=[]) is True
    assert mc.update(10.25, 3, moving=False, allowed=True, shift=0.5, boxes=[], candidates=[]) is True
    assert mc.update(10.3, 4, moving=False, allowed=True, shift=2.5, boxes=[], candidates=[]) is False


def test_hold_expires_after_timeout():
    mc = MotionCheck()
    assert mc.update(10.0, 1, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.60, 2, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is True
    assert mc.update(10.66, 3, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is False


def test_cooldown_is_three_seconds_from_start():
    mc = MotionCheck()
    assert mc.update(10.0, 1, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.66, 2, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is False
    assert mc.update(12.9, 3, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is False
    assert mc.update(13.05, 4, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True


def test_false_instantly_on_confirmed_boxes():
    mc = MotionCheck()
    confirmed = [dict(trackId=1, state="CONFIRMED", x=10, y=10, w=20, h=20)]
    assert mc.update(10.0, 1, moving=True, allowed=True, shift=5, boxes=confirmed, candidates=[_cand()]) is False

    assert mc.update(10.1, 2, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.2, 3, moving=False, allowed=True, shift=5, boxes=confirmed, candidates=[]) is False
    assert mc.update(10.3, 4, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is False


def test_false_instantly_on_not_allowed():
    mc = MotionCheck()
    assert mc.update(10.0, 1, moving=True, allowed=False, shift=5, boxes=[], candidates=[_cand()]) is False

    assert mc.update(10.1, 2, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.2, 3, moving=False, allowed=False, shift=5, boxes=[], candidates=[]) is False
    assert mc.update(10.3, 4, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is False


@pytest.mark.parametrize(
    "moving,overrides",
    [
        (True, {"hits": 1}),
        (True, {"misses": 1}),
        (True, {"largeBody": True}),
        (True, {"motionFailShots": 1}),
        (False, {}),
    ],
)
def test_ignores_ineligible_candidates_and_not_moving(moving, overrides):
    mc = MotionCheck()
    assert mc.update(
        10.0,
        1,
        moving=moving,
        allowed=True,
        shift=5,
        boxes=[],
        candidates=[_cand(**overrides)],
    ) is False


def test_reset_clears_active_hold_stable_count_and_cooldown():
    mc = MotionCheck()
    assert mc.update(10.0, 1, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.1, 2, moving=False, allowed=True, shift=1.0, boxes=[], candidates=[]) is True

    mc.reset()

    assert mc.update(10.15, 3, moving=False, allowed=True, shift=5, boxes=[], candidates=[]) is False
    assert mc.update(10.2, 4, moving=True, allowed=True, shift=5, boxes=[], candidates=[_cand()]) is True
    assert mc.update(10.3, 5, moving=False, allowed=True, shift=1.0, boxes=[], candidates=[]) is True
    assert mc.update(10.4, 6, moving=False, allowed=True, shift=1.0, boxes=[], candidates=[]) is False
