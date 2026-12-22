import cv2
import numpy as np
import pytest

from test_body_search import BAR, scene
from play_runtime.body_search import BodySearch


OLD = (300, 350)
TARGET = (480, 115)


def frozen(*centers, width=2, forbidden=None, bar=BAR, rejected=None, mismatch=False):
    search = BodySearch()
    search.confirm(scene(OLD), BAR, OLD, 0)
    search.reject(OLD, .01)
    frame = scene(*centers, seed=2)
    if mismatch:
        frame = frame[:, :, ::-1].copy()
    for center in centers:
        if width:
            cv2.ellipse(frame, center, (36, 40), 0, 0, 360, (45, 58, 210), width)
    if rejected:
        search.reject(rejected, .02)
    search.predict(frame, bar, (0, 0), .2, forbidden)
    return search.predict(frame, bar, (0, 0), .4, forbidden)


@pytest.mark.parametrize("point", [TARGET, (798, 380)])
def test_stationary_outline_only_requests_hover(point):
    box = frozen(point)
    assert box["bodySearch"] and not box["attackAllowed"]
    assert np.linalg.norm(np.subtract((box["aimX"], box["aimY"]), point)) < 6


def test_outline_exclusions():
    mask = np.zeros((576, 960), bool)
    mask[105:125, 470:490] = True
    assert frozen(TARGET, forbidden=mask) is None
    assert frozen(TARGET, rejected=TARGET) is None
    assert frozen(TARGET, (720, 240)) is None
    assert frozen(TARGET, mismatch=True) is None
    assert frozen((480, 288)) is None
    assert frozen((480, 98)) is None


@pytest.mark.parametrize("width", [0, -1, 12])
def test_no_outline_fill_or_glow(width):
    assert frozen(TARGET, width=width) is None


@pytest.mark.parametrize("bar", [None, ("boss", 0, BAR[2]), ("boss", 1, 1-BAR[2])])
def test_outline_requires_same_live_bar(bar):
    assert frozen(TARGET, bar=bar) is None
