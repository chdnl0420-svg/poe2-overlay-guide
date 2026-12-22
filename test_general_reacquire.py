from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


def test_body_probe_accepts_red_or_contour_for_same_live_boss(monkeypatch):
    frame, aim = np.zeros((480, 640, 3), dtype=np.uint8), (340, 200)
    title = np.array([[255, 0, 255, 0], [255, 255, 0, 0]], dtype=np.uint8)
    live_boss = ("boss", 0.75, title.copy())
    bar = Mock(return_value=live_boss)
    contour = Mock(return_value=None)
    outline = Mock(return_value=False)
    monkeypatch.setattr(bot, "red_outline", outline)
    monkeypatch.setattr(bot, "outline_center", contour)
    monkeypatch.setattr(bot, "special_bar", bar)
    box = dict(bodySearch=True, outlineVerified=True, bossTitle=title)
    assert not bot._hover_outline_matches(frame, aim, box)
    contour.return_value = (350, 210)
    for bar.return_value in (None, ("boss", 0, title), ("boss", 0.75, 255 - title)):
        assert not bot._hover_outline_matches(frame, aim, box)
    bar.return_value = live_boss
    assert bot._hover_outline_matches(frame, aim, box)
    contour.return_value = None
    outline.return_value = True
    assert bot._hover_outline_matches(frame, aim, box)
    outline.assert_called_with(frame, aim)


def test_checked_candidate_only_enters_hover_path():
    box = dict(kind="motion", state="CANDIDATE", attackAllowed=False,
               bodySearch=True, misses=0, aimX=340, aimY=200)
    audit = Mock()
    audit.is_corpse_suppressed.return_value = False
    volley = SimpleNamespace(rmb_state="OFF", active=False, worker_confirmed=True)
    assert not bot._is_attack_eligible(box, volley, audit, 1)[0]
    assert bot._body_hover_ready(box, volley, audit, 1)
    for change in (dict(bodySearch=False), dict(misses=1), dict(state="LOST")):
        assert not bot._body_hover_ready(dict(box, **change), volley, audit, 1)
    volley.rmb_state = "WAIT_REL"
    assert not bot._body_hover_ready(box, volley, audit, 1)
    volley.rmb_state = "OFF"
    audit.is_corpse_suppressed.return_value = True
    assert not bot._body_hover_ready(box, volley, audit, 1)


@pytest.mark.parametrize("box", [dict(kind="hp_bar"), dict(kind="hover"),
                                 dict(kind="motion", damageConfirmed=True),
                                 dict(kind="motion", frozen=True)])
def test_first_sample_requires_live_cursor_outline(monkeypatch, box):
    import numpy as np
    from play_runtime import map_monsters

    local = bot._MapTargets(Mock(), {})
    local.enabled = True
    assert bot._first_map_sample(local, box, None)
    assert not bot._first_map_sample(local, dict(box, bossTitle="boss"), None)
    assert not bot._first_map_sample(local, dict(box, mapTemplate=True), None)
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    check = dict(cursorX=320, cursorY=200)
    zones, point = object(), (320, 200)
    for flag in ("STOP_FLAG", "PAUSE_FLAG"):
        monkeypatch.setattr(bot, flag, Mock(**{"exists.return_value": False}))
    monkeypatch.setattr(bot, "img_to_screen_xy", lambda x, y, shot: (x, y))
    monkeypatch.setattr(bot, "_map_point", lambda f, z, p: z is zones)
    monkeypatch.setattr(bot, "special_bar", lambda f: None)
    monkeypatch.setattr(map_monsters, "_header", lambda f, bar: "regular")
    outline = Mock(return_value=False)
    monkeypatch.setattr(bot, "red_outline", outline)
    local.observe(frame, check, zones, box, point, 1)
    outline.return_value = True
    local.observe(frame, dict(check, cursorX=100), zones, box, point, 2)
    local.memory.offer.assert_not_called()
    local.observe(frame, check, zones, box, point, 3)
    local.memory.offer.assert_called_once_with(frame, point, None, 3)
