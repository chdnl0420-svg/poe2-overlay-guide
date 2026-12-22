from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.poe2_quest_goal_matcher import (
    build_goal_profile, classify_label_target, field_interaction_target, normalize_ko_text,
)


def goal(objective, label):
    zone = "독액 지하실"
    return dict(currentZone=zone, questObjective=objective, stageId=objective,
                instanceKey="A", goalProfile=build_goal_profile(zone, objective),
                goalPoints=[(420, 240, label)], goalText=objective)


@pytest.mark.parametrize("objective,label", [
    ("독액 지하실에서 시체를 조사하기", "시체"),
    ("시체 약병 줍기", "시체 약병"),
    ("시체 약병 회수하기", "시체 약병"),
    ("봉인된 상자 열기", "봉인된 상자"),
    ("고대 제단과 상호작용하기", "고대 제단"),
    ("알바와 대화하기", "알바"),
    ("두건 쓴 자에게 보고하기", "두건 쓴 자"),
])
def test_exact_field_goal_is_never_exit(objective, label):
    current = goal(objective, label)
    profile = current["goalProfile"]
    assert profile["questInteraction"] == normalize_ko_text(label)
    assert classify_label_target(label, profile) == "goal"
    assert not bot.allowed_exit(label, current)
    assert bot.quest_exit(np.zeros((576, 960, 3), np.uint8), None, current) is None


@pytest.mark.parametrize("objective", [
    "야영지에서 알바와 대화하기", "보관함 열기", "상인과 대화하기", "거점 조사",
    "검문소 조사", "포탈 열기", "시체 찾기", "영구 보상 선택", "알바와 대화 후 이동",
])
def test_reject_unsafe_objective(objective):
    assert not field_interaction_target(objective, "독액 지하실")


def test_viewport_and_scope(monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[238:243, 411:429] = 200
    current = goal("시체 조사", "시체")
    monkeypatch.setattr(bot, "detect_zone_portal_exits_bgr", lambda *a: [])
    monkeypatch.setattr(bot, "extract_dark_label_boxes_bgr", lambda f: [(400, 232, 40, 16)])
    assert bot.quest_interaction(frame, None, current) == (420, 240, "시체")
    avoided = dict(current, goalPoints=[], avoidBoxes=[dict(cx=420, cy=240, label="시체")])
    assert bot.quest_interaction(frame, None, avoided) == (420, 240, "시체")
    for other in ("시체 약병", "상자", "알바", "보관함", "거점"):
        assert not bot.quest_interaction(frame, None, dict(current, goalPoints=[(420, 240, other)]))
    assert not bot.quest_interaction(frame, None, dict(current, portalPoints=[(420, 240, "")]))
    assert not bot.quest_interaction(frame, None, dict(current, rawQuestOcr="시체 약병 줍기"))
    assert not bot.quest_interaction(frame * 0, None, current)


def test_issued_not_verified_until_confirmed_successor(monkeypatch):
    events = []
    monkeypatch.setattr(bot, "log_event", lambda _, event, **kw: events.append(event))
    state = bot.InteractionAttempts()
    current = goal("시체 조사", "시체")
    assert state.observe(current, True, 1)
    state.issued(1, {"ok": True})
    assert not state.observe(current, True, 2)
    assert not state.observe(current, None, 2.1)
    assert events == ["quest_interaction_issued"]
    pickup = dict(goal("시체 약병 줍기", "시체 약병"), actionKind="collect")
    assert state.observe(pickup, True, 3)
    assert events[-1] == "quest_interaction_verified"
    state.issued(3, {"ok": True})
    assert state.observe(dict(pickup, instanceKey="B"), True, 3.1)
    assert events[-1] == "quest_interaction_unresolved"


@pytest.mark.parametrize("manual,emergency,danger", [(True, False, None), (False, True, None), (False, False, object())])
def test_input_inhibited(manual, emergency, danger):
    analysis = SimpleNamespace(danger=danger, boxes=[], patterns=[], hazards=[])
    assert not bot.interaction_allowed(analysis, manual, emergency)
