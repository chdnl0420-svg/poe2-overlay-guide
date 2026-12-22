from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


def test_readiness_flicker_only_tolerated_for_live_lock():
    skills = NS(slots={"RMB": "Ice_Shot"}, ready=set())
    assert bot._can_continue_ice(skills, True, ("boss", 1))
    assert not bot._can_continue_ice(skills, False, ("boss", 1))
    assert not bot._can_continue_ice(skills, True, None)
    skills.slots["RMB"] = "other"
    assert not bot._can_continue_ice(skills, True, ("boss", 1))


def test_walking_rechecks_worker_title_and_life(monkeypatch):
    title = np.ones((11, 352), np.uint8)
    monkeypatch.setattr(bot, "same_title", lambda bar, ref: np.array_equal(bar[2], ref))
    volley = bot.IceVolley.__new__(bot.IceVolley)
    volley.active = volley.boss_lock = volley.worker_confirmed = True
    volley.rmb_state = "HELD"
    volley.last_box = {"bossTitle": title}
    skills = NS(slots={"RMB": "Ice_Shot"}, ready=set())
    live = ("boss", 10, title)
    assert bot._boss_step_allowed(volley, skills, live, 1)
    assert not bot._boss_step_allowed(volley, skills, ("boss", 0, title), 1.1)
    assert not bot._boss_step_allowed(volley, skills, ("boss", 10, title*0), 1.1)
    volley.worker_confirmed = False
    assert not bot._boss_step_allowed(volley, skills, live, 1.1)


def test_optional_mark_keeps_locked_boss():
    volley = NS(active=True, locked=True, boss_lock=True, last_step=1, release=Mock())
    skills = NS(choose=lambda *a, **kw: "Q", role=lambda key: "mark")
    box = dict(kind="hp_bar")
    result = bot.resolve_combat_action(
        box, (20, 30), [box], None, skills, volley, now=1, dist=.2, hp=1, mp=1,
        retreat=False, action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=1, limit=3, previous_side=None)
    assert result[0] == "RMB"
    volley.release.assert_not_called()


@pytest.mark.parametrize("case,expected,count", [
    ("first", None, 1), ("second", None, 2), ("miss", "NO_HOVER_OUTLINE", 2),
    ("duplicate", "NO_HOVER_OUTLINE", 2), ("danger", "PATTERN_CHANGED", 2),
    ("cursor", "CURSOR_CHANGED", 2), ("timeout", "NO_HOVER_OUTLINE", 2),
])
def test_hover_scan(monkeypatch, case, expected, count):
    def stub(name, value):
        monkeypatch.setattr(bot, name, Mock(return_value=value))

    img = np.zeros((100, 100, 3), np.uint8)
    aim = (50, 50)
    ts = bot.time.time()
    def frame(i):
        return dict(ok=True, frameId=i, cursorX=60 if case=="cursor" and i==2 else 50,
                    cursorY=50), img.copy(), img.copy(), None
    first = frame(1)
    second = None if case=="timeout" else frame(1 if case=="duplicate" else 2)
    scan = Mock()
    scan.next_attack_frame.side_effect = [first, second]
    analysis = NS(attack_scan=scan, danger=None, patterns=[], navigation={})
    for flag in ("STOP_FLAG", "PAUSE_FLAG"):
        monkeypatch.setattr(bot, flag, NS(exists=lambda: False))
    for name, value in dict(img_to_screen_xy=aim, game_window_matches=True,
            load_tools_state={"auto_attack":True}, check_all_modules_ready=(True,),
            _zones_for_frame=NS(forbidden=np.zeros((100,100),bool),waypoints=[]),
            _is_in_hud_mask=False, attack_marker=False, detect_attack_cues=[],
            preview_only=False, special_bar=None, outline_center=None,
            is_town_or_ui_safe_pause=False, img_box_to_screen_box={}, call_worker={"ok":True},
            read_json_safe=dict(ts=ts,mode="COMBAT",boxes=[{}],activeAim=dict(x=50,y=50))).items():
        stub(name, value)
    monkeypatch.setattr(bot, "aim_and_fire_target", lambda worker,*a,**kw: worker("click",{"button":"right"}))
    monkeypatch.setattr(bot, "red_outline", lambda f,p: case=="first" or (f is not first[1] and case!="miss"))
    monkeypatch.setattr(bot, "predict_attacks", Mock(side_effect=[None, case=="danger"]))
    result = bot.send_frame_input({"frameId":0}, img, aim, "RMB",
        dict(kind="motion",aimX=50,aimY=50), ts, {}, NS(step=lambda f:{}), analysis)
    assert result.get("error") == expected
    assert bot.call_worker.call_count == int(expected is None)
    assert scan.next_attack_frame.call_count == count
    if count == 2:
        call = scan.next_attack_frame.call_args
        assert call.args == (1,) and call.kwargs["timeout"] <= .045
