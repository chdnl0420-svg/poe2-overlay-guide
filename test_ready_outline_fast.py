import time
from unittest.mock import Mock

import pytest

from play_runtime import poe2_local_reflex_bot as bot


def test_prefer_only_allowed_cursor_without_displacing_combo():
    other = dict(trackId=1, kind="motion")
    ready = dict(trackId=-81, kind="hover", outlineVerified=True, hoverCursor=(482, 432))
    assert bot._prefer_cursor([other, ready], ready) == [ready, other]
    assert bot._prefer_cursor([other], ready) == [other]
    for flag in ("frozen", "rollRelock"):
        required = dict(other, **{flag: True})
        assert bot._prefer_cursor([required, ready], ready)[0] is required


@pytest.mark.parametrize("change", [{}, {"frameId": 1}, {"cursorX": 483}, {"scanTime": 0}])
def test_direct_click_requires_new_stationary_frame(monkeypatch, change):
    shot = dict(frameId=1, scanTime=time.monotonic()-.01, cursorX=482, cursorY=432)
    scan, guard = Mock(), Mock()
    fresh = (dict(shot, frameId=2, scanTime=time.monotonic()) | change, None, None, None)
    scan.next_attack_frame.return_value = fresh
    monkeypatch.setattr(bot.time, "sleep", lambda *_: pytest.fail("settled"))
    reply = bot._ready_cursor_click(scan, shot, 482, 432, guard)
    if change:
        assert not reply["ok"]
        guard.assert_not_called()
    else:
        guard.assert_called_once_with("click", dict(x=482, y=432, button="right", holdMs=14, aimed=True),
                                      hover_retry=fresh, stationary=True)
    shot["cursorY"] += 1
    assert bot._ready_cursor_click(scan, shot, 482, 432, guard) is None
