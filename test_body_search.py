import numpy as np
import pytest

from play_runtime.body_search import BodySearch


BAR = ("boss", .8, np.eye(12, dtype=np.uint8))


def scene(*centers, seed=1):
    frame = np.full((576, 960, 3), 45, np.uint8)
    noise = np.random.default_rng(seed).integers(0, 90, (60, 60, 1), dtype=np.uint8)
    for x, y in centers:
        frame[y-30:y+30, x-30:x+30] = noise + np.uint8([30, 80, 145])
    return frame


@pytest.fixture
def search():
    tracker = BodySearch()
    tracker.confirm(scene((300, 250)), BAR, (300, 250), 0)
    return tracker


def test_motion_without_roll_and_negative_hover(search):
    box = search.predict(scene((380, 250), seed=2), BAR, (0, 0), .2, None)
    assert box["bodySearch"] and box["trackId"] == -95
    point = box["aimX"], box["aimY"]
    assert np.linalg.norm(np.subtract(point, (380, 250))) < 24
    search.reject(point, .21)
    assert search.predict(scene((386, 250), seed=3), BAR, (0, 0), .4, None) is None


def test_accumulate_pan_across_skipped_frame(search):
    assert search.predict(scene((360, 250)), BAR, (60, 0), .03, None) is None
    assert search.predict(scene((380, 250)), BAR, (20, 0), .2, None) is None
    assert search.predict(scene((310, 250)), BAR, (0, 0), .4, None)


@pytest.mark.parametrize("centers", [
    [(300, 250)], [(220, 250), (380, 250)], [(480, 288)], [(300, 500)], [],
])
def test_no_unique_moving_body(search, centers):
    assert search.predict(scene(*centers), BAR, (0, 0), .2, None) is None


@pytest.mark.parametrize("bar", [None, ("rare", 1, BAR[2]), ("boss", 0, BAR[2]),
                                 ("boss", 1, 1-BAR[2])])
def test_requires_live_same_boss(search, bar):
    assert search.predict(scene((380, 250)), bar, (0, 0), .2, None) is None


def test_forbidden_and_zone_reset(search):
    mask = np.zeros((576, 960), bool)
    mask[210:290, 340:420] = True
    assert search.predict(scene((380, 250)), BAR, (0, 0), .2, mask) is None
    search.clear()
    assert search.predict(scene((300, 250)), BAR, (0, 0), .4, None) is None
