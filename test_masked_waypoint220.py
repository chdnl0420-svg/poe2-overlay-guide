import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from play_runtime import panels, poe2_local_reflex_bot as bot


@pytest.mark.parametrize("name", ["obscured220", "regression218"])
def test_local_waypoint(name):
    path = Path(tempfile.gettempdir()) / f"poe-waypoint-{name}.jpg"
    if not path.is_file():
        pytest.skip("Local diagnostic capture unavailable")
    frame = cv2.imread(str(path))
    assert panels.waypoint_layout(frame)
    assert bot.detect_world_or_waypoint_ui_bgr(frame)
    assert panels.waypoint_map(frame)
    shot = dict(imageWidth=960, imageHeight=576)
    assert bot._validate_game_frame(shot, frame)[3] == "UI_OPEN_SAFE_PAUSE"


@pytest.mark.parametrize("stamp", [1797525075905, 1797528759586, 1797533671084])
def test_cached_non_waypoint(stamp):
    root = Path("C:/Users/NX3GAMES/AppData/Roaming/Poe2Guide/play/screenshots")
    path = root / f"screen_{stamp}.jpg"
    if not path.is_file():
        pytest.skip("Local screenshot evicted")
    frame = cv2.imread(str(path))
    assert frame is not None
    assert not panels.waypoint_layout(frame)
    assert not panels.waypoint_map(frame)
    assert not bot.detect_world_or_waypoint_ui_bgr(frame)


def masked_frame():
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[26:39, 606:619] = (10, 30, 65)
    for dx in (-3, 3):
        cv2.line(frame, (612-dx, 29), (612+dx, 35), (40, 100, 180))
    for x in (438, 480, 521):
        frame[47:59, x-16:x+17] = 24
        frame[47:50, x-16:x+17] = 49
        frame[51:56, x-2:x+3] = 110
    for y in (166, 197, 228, 259, 291, 322, 353):
        frame[y-5:y+6, 930:941] = (85, 115, 125)
    frame[223:234, 930:941] = (130, 125, 95)
    return frame


@pytest.mark.parametrize("missing", ["scene", "x", 438, 480, 521, "rail", "inventory", None])
def test_masked_evidence(monkeypatch, missing):
    import ui_header_detector
    frame = masked_frame()
    if missing == "scene":
        frame.fill(30)
    elif missing == "x":
        frame[26:39, 606:619] = 0
    elif isinstance(missing, int):
        frame[50:57, missing-6:missing+7] = 30
    elif missing == "rail":
        frame[:, 920:] = 110
    visible = {"inventory"} if missing == "inventory" else set()
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers",
                        lambda _: SimpleNamespace(visible_panels=visible))
    monkeypatch.setattr(panels, "_map_title", lambda _, title: title == "체크포인트")
    assert panels.waypoint_layout(frame) == (missing in (None, "inventory"))
    assert panels.waypoint_map(frame) == (missing is None)
    if missing == "rail":
        assert panels.checkpoint_map(frame)
