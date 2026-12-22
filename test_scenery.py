import cv2
import numpy as np
import pytest
from play_runtime.scenery import anchored_scenery, visible_motion


def _vegetation(seed=42):
    rng = np.random.default_rng(seed)
    h, w = 280, 360

    noise = rng.integers(0, 65, (h, w), dtype=np.uint8)
    image = np.stack(
        (noise + 24, noise + 65, noise + 38),
        axis=2,
    )

    # Repeated plant silhouettes with locally distinct ground texture.
    for y in range(12, h, 24):
        for x in range(12, w, 24):
            cv2.line(image, (x, y + 7), (x, y - 6), (35, 86, 52), 2)

            for side in (-1, 1):
                cv2.ellipse(
                    image,
                    (x + side * 4, y - 2),
                    (5, 2),
                    side * 35,
                    0,
                    360,
                    (42, 145, 67),
                    -1,
                )

            cv2.circle(image, (x, y - 6), 2, (55, 167, 85), -1)

    return image


def _pan(image, dx, dy):
    return cv2.warpAffine(
        image,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _candidate(**kwargs):
    box = {
        "kind": "motion",
        "aimX": 180,
        "aimY": 140,
        "frozen": False,
        "damageConfirmed": False,
    }
    box.update(kwargs)
    return box


@pytest.mark.parametrize("seed", [1, 17, 42, 99])
@pytest.mark.parametrize("shift", [(8, -5), (-11, 7), (4, 12)])
@pytest.mark.parametrize("kind", ["motion", "boss_hold"])
def test_anchored_vegetation_pan(seed, shift, kind):
    before = _vegetation(seed)
    current = _pan(before, *shift)

    assert anchored_scenery(
        before, current, _candidate(kind=kind), shift
    )


@pytest.mark.parametrize("seed", [3, 13, 23])
def test_anchored_stationary_vegetation(seed):
    before = _vegetation(seed)

    assert anchored_scenery(
        before, before.copy(), _candidate(), (0, 0)
    )


def test_anchored_local_displacement_corrects_expected_shift():
    before = _vegetation()
    current = _pan(before, 9, -6)

    assert anchored_scenery(
        before, current, _candidate(), (4, -2)
    )


@pytest.mark.parametrize("shift", [(7, -4), (-8, 6), (0, 0)])
def test_anchored_tab_line_crossing(shift):
    before = _vegetation()
    current = _pan(before, *shift)

    cv2.line(before, (145, 114), (215, 166), (230, 145, 95), 2)
    cv2.line(current, (145, 166), (215, 114), (225, 140, 90), 2)

    assert anchored_scenery(before, current, _candidate(), shift)


@pytest.mark.parametrize("shift", [(0, 0), (8, -5), (-6, 7)])
def test_separate_moving_target(shift):
    background = _vegetation()
    before = background.copy()
    current = _pan(background, *shift)

    dx, dy = shift

    cv2.ellipse(
        before,
        (170 - dx, 140 - dy),
        (7, 11),
        0,
        0,
        360,
        (32, 45, 215),
        -1,
    )
    cv2.ellipse(
        current,
        (180, 140),
        (7, 11),
        0,
        0,
        360,
        (32, 45, 215),
        -1,
    )

    assert not anchored_scenery(before, current, _candidate(), shift)


@pytest.mark.parametrize("shift", [(0, 0), (7, -3)])
def test_isolated_small_movement_in_center(shift):
    background = _vegetation()
    before = background.copy()
    current = _pan(background, *shift)
    dx, dy = shift

    cv2.rectangle(
        before,
        (171 - dx, 137 - dy),
        (176 - dx, 142 - dy),
        (20, 25, 240),
        -1,
    )
    cv2.rectangle(
        current,
        (179, 137),
        (184, 142),
        (20, 25, 240),
        -1,
    )

    # At most 72 of 1152 pixels change, below the global threshold.
    assert not anchored_scenery(before, current, _candidate(), shift)


@pytest.mark.parametrize("kind", ["motion", "boss_hold"])
def test_legitimate_frozen_target(kind):
    before = _vegetation()
    cv2.circle(before, (180, 140), 9, (85, 175, 215), -1)
    current = _pan(before, 6, -4)

    assert not anchored_scenery(
        before,
        current,
        _candidate(kind=kind, frozen=True),
        (6, -4),
    )


def test_damage_confirmed_target():
    before = _vegetation()

    assert not anchored_scenery(
        before,
        before.copy(),
        _candidate(damageConfirmed=True),
        (0, 0),
    )


@pytest.mark.parametrize("kind", ["monster", "boss", "loot", None])
def test_unrelated_candidate_kind(kind):
    before = _vegetation()

    assert not anchored_scenery(
        before, before.copy(), _candidate(kind=kind), (0, 0)
    )


def test_insufficient_texture():
    before = np.full((280, 360, 3), 90, dtype=np.uint8)

    assert not anchored_scenery(
        before, before.copy(), _candidate(), (0, 0)
    )


def test_insufficient_center_texture():
    before = _vegetation()
    before[118:162, 160:200] = (40, 90, 55)

    assert not anchored_scenery(
        before, before.copy(), _candidate(), (0, 0)
    )


def test_insufficient_reference_agreement():
    before = _vegetation()
    current = _vegetation(999)

    current[122:158, 164:196] = before[122:158, 164:196]

    assert not anchored_scenery(before, current, _candidate(), (0, 0))


def test_map_obscures_center():
    before = _vegetation()
    current = before.copy()
    current[122:158, 164:196] = (220, 120, 80)

    assert not anchored_scenery(before, current, _candidate(), (0, 0))


def test_mismatched_sizes():
    before = _vegetation()

    assert not anchored_scenery(
        before, before[:-1], _candidate(), (0, 0)
    )


@pytest.mark.parametrize(
    "x,y",
    [(0, 0), (10, 140), (180, 8), (359, 279), (-1, 80), (500, 400)],
)
def test_unsafe_borders(x, y):
    before = _vegetation()

    assert not anchored_scenery(
        before,
        before.copy(),
        _candidate(aimX=x, aimY=y),
        (0, 0),
    )


def test_border_with_two_available_references():
    before = _vegetation()

    assert anchored_scenery(
        before,
        before.copy(),
        _candidate(aimX=22, aimY=24),
        (0, 0),
    )


def test_input_frames_remain_unchanged():
    before = _vegetation()
    current = _pan(before, 5, -3)
    cv2.line(current, (150, 125), (210, 155), (220, 120, 75), 2)

    original_before = before.copy()
    original_current = current.copy()

    anchored_scenery(before, current, _candidate(), (5, -3))

    assert np.array_equal(before, original_before)
    assert np.array_equal(current, original_current)


def test_non_motion():
    assert visible_motion({"trackId": 1, "kind": "vision"}, set(), {1}, False)
    assert not visible_motion({"trackId": 1, "kind": "boss_hold"}, set(), {1}, False)


def test_active_and_rejected():
    box = {"trackId": 1, "kind": "motion", "state": "ENGAGED"}
    assert visible_motion(box, {1}, set(), False)
    assert not visible_motion(box, {1}, {1}, True)


def test_unresolved_candidates():
    for state in ("DISCOVERED", "CANDIDATE"):
        box = dict(trackId=1, kind="motion", state=state, hits=2, flowMag=1.3)
        assert visible_motion(box, set(), set(), True)
        assert not visible_motion(box, set(), set(), False)
        for change in (dict(misses=1), dict(hits=1), dict(flowMag=1.29), dict(motionFailShots=1)):
            assert not visible_motion({**box, **change}, set(), set(), True)


def test_orphans_and_diagnostics():
    for state in ("ALIVE", "ENGAGED", "LOST", "DEAD_CONFIRMED"):
        box = dict(trackId=1, kind="motion", state=state, hits=3, flowMag=2)
        assert visible_motion(box, set(), set(), True) == (state in {"LOST", "DEAD_CONFIRMED"})
