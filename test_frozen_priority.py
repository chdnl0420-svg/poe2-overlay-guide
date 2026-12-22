from types import SimpleNamespace
from unittest.mock import Mock

from play_runtime import poe2_local_reflex_bot as bot


def setup_hold():
    skills = object.__new__(bot.SkillBar)
    skills.slots = {"R": "mark", "T": "buff", "F": "channel", "RMB": "primary"}
    skills.meta = {role: (role, role) for role in skills.slots.values()}
    skills.ready = set(skills.slots)
    skills.until = {}
    skills.follow_up = 0
    volley = SimpleNamespace(active=True, outline_lock=True, target=7, aim=(100, 100), release=Mock())
    box = dict(trackId=7, kind="motion", confirmed=True, frozen=True, aimX=101, aimY=100)
    return skills, volley, box


def test_held_motion_and_ordinary_hold(monkeypatch):
    monkeypatch.setattr(bot, "log_event", Mock())
    skills, volley, box = setup_hold()
    def decide(mp=1, pending=False):
        return bot.resolve_combat_action(
            box, volley.aim, [box], None, skills, volley, now=10, dist=.2, hp=1, mp=mp,
            retreat=False, action=None, point=None, move_due=False, just_strafed=False,
            shots_since_orbit=0, limit=3, previous_side=None, waiting_impact=pending)[0]
    box["frozen"] = False
    assert decide() == "RMB"
    box["frozen"] = True
    assert decide(.1) == decide(pending=True) == "RMB"
    skills.ready = {"RMB"}
    assert decide() == "RMB"
    volley.release.assert_not_called()
    skills.ready = set(skills.slots)
    assert decide() == "R"
    volley.release.assert_called_once_with("frozen_combo")


def test_held_boss_priority(monkeypatch):
    monkeypatch.setattr(bot, "log_event", Mock())
    skills, volley, box = setup_hold()
    box.update(marked=True, bossTitle="boss")
    volley.boss_lock = True
    volley.last_box = dict(box)
    monkeypatch.setattr(bot, "same_title", lambda bar, title: bar[2] == title)
    def choose():
        return bot._frozen_key(box, skills, volley, 10, .2, 1, 1, 1, False, boss_bar=("boss", 1, "boss"))
    box["bossTitle"] = "other"
    assert choose() is None
    box["bossTitle"] = "boss"
    box["attackAllowed"] = False
    assert choose() is None
    box["attackAllowed"] = True
    assert choose() == "T"
    skills.follow_up = 11
    assert choose() == "F"


def test_outline_same_track_only():
    _, _, box = setup_hold()
    box["marked"] = True
    body = dict(trackId=7, aimX=100, aimY=100, frozen=False, marked=False)
    bot._inherit_outline(body, [dict(box, trackId=8), dict(box, aimX=200)])
    assert not body["frozen"] and not body["marked"]
    bot._inherit_outline(body, [box])
    assert body["frozen"] and body["marked"]
