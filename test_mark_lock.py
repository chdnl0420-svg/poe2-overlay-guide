import cv2
import numpy as np
import pytest

from play_runtime.mark_lock import MarkLock


@pytest.fixture
def frame():
    return np.full((576, 960, 3), 18, dtype=np.uint8)


@pytest.fixture
def bar():
    mask = np.zeros((11, 352), dtype=np.uint8)
    mask[2:9, 20:332:4] = 255
    return ("boss", 90, mask, None)


@pytest.fixture
def box():
    return {
        "kind": "hp_bar",
        "trackId": 7,
        "aimX": 610,
        "aimY": 260,
        "x": 580,
        "y": 205,
        "w": 60,
        "h": 110,
    }


@pytest.fixture
def lock():
    return MarkLock()


def marked(frame, dx=0):
    result = frame.copy()
    cv2.circle(result, (610 + dx, 189), 8, (0, 255, 0), 2)
    return result


def shifted(box, dx):
    return {**box, "x": box["x"] + dx, "aimX": box["aimX"] + dx}


def update(lock, frame, bar, box, now, dx=0, forbidden=None, boxes=None):
    mask = np.zeros(frame.shape[:2],np.uint8)
    for x,y,r,b in forbidden or []:
        mask[y:b,x:r]=255
    return lock.update(
        frame,
        bar,
        (dx, 0),
        now,
        mask,
        [box] if boxes is None else boxes,
    )


def acquire(lock, frame, bar, box):
    lock.begin(frame.copy(), bar, box.copy(), 1.0)
    first = marked(frame)
    second = marked(frame)

    assert first is not second
    assert update(lock, first, bar, box, 1.10) is None

    result = update(lock, second, bar, box, 1.20)
    assert result is not None
    assert result["trackId"] == 7
    assert result["aimX"] == 610
    assert result["aimY"] == 260
    assert lock.verify(second, bar, result)
    return result


def test_requires_two_consistent_frames(lock, frame, bar, box):
    acquire(lock, frame, bar, box)


def test_same_frame_cannot_confirm_twice(lock, frame, bar, box):
    lock.begin(frame, bar, box, 1.0)
    image = marked(frame)

    assert update(lock, image, bar, box, 1.10) is None
    assert update(lock, image, bar, box, 1.10) is None
    assert update(lock, image.copy(), bar, box, 1.20) is not None


def test_inconsistent_frames_do_not_confirm(lock, frame, bar, box):
    lock.begin(frame, bar, box, 1.0)

    assert update(lock, marked(frame), bar, box, 1.10) is None
    assert update(lock, frame.copy(), bar, box, 1.20) is None
    assert update(lock, marked(frame), bar, box, 1.30) is None
    assert update(lock, marked(frame), bar, box, 1.40) is not None


def test_tracks_shifted_emblem(lock, frame, bar, box):
    original = acquire(lock, frame, bar, box)
    original_x = original["aimX"]
    moved_box = shifted(box, 10)
    moved_frame = marked(frame, 10)

    result = update(lock, moved_frame, bar, moved_box, 1.30, dx=10)

    assert result is not None
    assert result["trackId"] == 7
    assert result["aimX"] == original_x + 10
    assert result["aimY"] == 260
    assert lock.verify(moved_frame, bar, result)


def test_disappeared_mark_rejects_target(lock, frame, bar, box):
    result = acquire(lock, frame, bar, box)

    assert not lock.verify(frame.copy(), bar, result)
    assert update(lock, frame.copy(), bar, box, 1.30) is None


def test_changed_title_rejects_target(lock, frame, bar, box):
    result = acquire(lock, frame, bar, box)
    changed_mask = np.zeros_like(bar[2])
    changed_mask[1:10:2, 40:312] = 255
    changed_bar = ("other_boss", 90, changed_mask, None)
    image = marked(frame)

    assert not lock.verify(image, changed_bar, result)
    assert update(lock, image, changed_bar, box, 1.30) is None


def test_preexisting_stationary_ring_rejected(lock, frame, bar, box):
    baseline = marked(frame)
    lock.begin(baseline.copy(), bar, box, 1.0)

    for now in (1.10, 1.20, 1.30, 1.40):
        assert update(lock, baseline.copy(), bar, box, now) is None


def test_forbidden_region_blocks_acquisition(lock, frame, bar, box):
    forbidden = [(596, 175, 624, 203)]
    lock.begin(frame, bar, box, 1.0)

    for now in (1.10, 1.20, 1.30):
        assert update(
            lock, marked(frame), bar, box, now, forbidden=forbidden
        ) is None


def test_forbidden_region_blocks_existing_lock(lock, frame, bar, box):
    acquire(lock, frame, bar, box)
    forbidden = [(596, 175, 624, 203)]

    assert update(
        lock, marked(frame), bar, box, 1.30, forbidden=forbidden
    ) is None


@pytest.mark.parametrize("dx", [-40, 40])
def test_competing_identical_mark_rejected(lock, frame, bar, box, dx):
    competitor = {**shifted(box, dx), "trackId": 8}
    boxes = [box, competitor]
    lock.begin(frame, bar, box, 1.0)

    for now in (1.10, 1.20, 1.30):
        image = marked(marked(frame), dx)
        assert update(lock, image, bar, box, now, boxes=boxes) is None


@pytest.mark.parametrize("dx", [-40, 40])
def test_existing_lock_rejects_ambiguous_marks(lock, frame, bar, box, dx):
    acquire(lock, frame, bar, box)
    competitor = {**shifted(box, dx), "trackId": 8}
    image = marked(marked(frame), dx)

    assert update(
        lock, image, bar, box, 1.30, boxes=[box, competitor]
    ) is None
