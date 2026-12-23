from types import SimpleNamespace

import cv2
import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.poe2_quest_goal_matcher import read_world_signs, verified_world_signs


def town():
    zone = "지구라트 야영지"
    return dict(currentZone=zone, goalProfile=bot.build_goal_profile(zone),
                goalText="밀림 유적", portalPoints=[(478, 287, "일림 유적")])


def test_dark_sign_only_and_fresh_pixels(monkeypatch):
    frame = np.full((576, 960, 3), 78, np.uint8)
    frame[190:202, 380:426] = 30
    glyph = np.random.default_rng(7).integers(35, 220, (8, 33, 1))
    glyph[0, ::4] = 165
    glyph[-1, 10] = 165
    frame[192:200, 386:419] = glyph
    signs = read_world_signs(frame, "밀림유적", lambda crop: [{"text": "밀림 유적"}])
    goal = town()
    goal["worldSigns"] = verified_world_signs(frame, signs)
    monkeypatch.setattr(bot, "detect_zone_portal_exits_bgr", lambda *_: [])
    assert bot.quest_exit(frame, None, goal) == (402, 196, "밀림유적")
    frame[240:252, 380:426] = frame[190:202, 380:426]
    assert not verified_world_signs(frame, signs)
    frame[240:252, 380:426] = 125
    frame[192:200, 386:420] = 30
    assert not verified_world_signs(frame, signs)


def test_wrong_ambiguous_and_tab_are_not_clickable(monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(bot, "detect_zone_portal_exits_bgr", lambda *_: [])
    goal = town()
    good = (400, 210, "밀림유적")
    for signs in ([], [(400, 210, "독액 지하실")], [good, good], [(478, 275, "밀림유적")]):
        assert bot.quest_exit(frame, None, dict(goal, worldSigns=signs, goalPoints=[good])) is None


def test_bounded_wait_replan_and_confirm(monkeypatch):
    monkeypatch.setattr(bot, "log_event", lambda *a, **kw: None)
    gate = bot.TownGate()
    goal = town()
    gate.observe(goal, 0)
    assert not gate.approach(False)
    assert sum(gate.approach(True) for _ in range(100)) == 24
    for t in (1, 7, 13):
        assert gate.ready(t)
        gate.issued(t, True)
        assert not gate.ready(t + 1)
        if t < 13:
            assert gate.observe(goal, t+5) == "timeout"
    assert not gate.ready(30)
    assert gate.observe(dict(currentZone="밀림 유적"), 17) == "confirmed"


def test_wasd_exit_uses_guarded_left_click(monkeypatch):
    monkeypatch.setattr(bot, "img_to_screen_xy", lambda x, y, shot: (x, y))
    monkeypatch.setattr(bot, "read_json_safe", lambda *_: {})
    monkeypatch.setattr(bot, "smooth_click", lambda worker, x, y, **kw: (worker.__name__, x, y, kw["button"]))
    analysis = SimpleNamespace(navigation={"questExit": (400, 210, "밀림유적")}, danger=None)
    skills = SimpleNamespace(input_mode="wasd", reload_keys=lambda: None)
    assert bot.send_frame_input({}, None, (400, 210), "move", None, 0, town(), None,
                                analysis, skills) == ("guarded_worker", 400, 210, "left")
