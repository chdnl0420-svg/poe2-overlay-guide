from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


def story(zone):
    objective = "아자크 습지대로 이동"
    return dict(currentZone=zone, questObjective=objective, goalText="아자크 습지대",
                goalProfile=bot.build_goal_profile(zone, objective))


def test_town_transit_requires_computed_hop():
    goal = story("지구라트 야영지")
    assert bot.town_destination(goal) == "밀림유적"
    assert not bot.town_destination(dict(goal, goalText="독액 지하실"))
    assert not bot.town_destination(dict(goal, farmingMode=True))
    goal["goalProfile"].update(routeHop="물에 잠긴 도시", goalSummary="물에 잠긴 도시",
                               goalKeywords=["물에 잠긴 도시"], avoidKeywords=[])
    assert not bot.town_destination(goal)


@pytest.fixture
def field(monkeypatch):
    frame = np.full((576, 960, 3), 78, np.uint8)
    monkeypatch.setattr(bot, "detect_zone_portal_exits_bgr", lambda *_: [])
    monkeypatch.setattr(bot, "waypoint_destination", lambda *_: False)
    monkeypatch.setattr(bot, "extract_dark_label_boxes_bgr", lambda *_: [])
    goal = story("밀림 유적")
    assert goal["goalProfile"]["routeHop"] == "들끓는 불모지"
    goal.update(worldSignObserved=True, worldSigns=[(400, 210, "들끓는불모지")],
                goalPoints=[(400, 210, "들끓는 불모지")])
    return frame, goal


def test_field_verified_sign_without_legacy_box(field, monkeypatch):
    frame, goal = field
    assert bot.quest_exit(frame, None, goal) == (400, 210, "들끓는불모지")
    monkeypatch.setattr(bot, "waypoint_destination", lambda *_: True)
    assert bot.quest_exit(frame, None, goal) is None


@pytest.mark.parametrize("change", [
    dict(zoneChanged=True), dict(instanceChanged=True), dict(navigationPaused=True),
    dict(farmingMode=True), dict(questObjective="독액 지하실로 이동"),
    dict(portalPoints=[(400, 225, "들끓는 불모지")]),
    dict(worldSigns=[]), dict(worldSigns=[(400, 210, "아자크 습지대")]),
    dict(worldSigns=[(400, 210, "들끓는불모지")] * 2),
])
def test_rejected_sign_cannot_fall_back_to_dark_box(field, change, monkeypatch):
    frame, goal = field
    monkeypatch.setattr(bot, "extract_dark_label_boxes_bgr", lambda *_: [(360, 200, 80, 20)])
    monkeypatch.setattr(bot, "_has_dark_label_band", lambda *_: True)
    assert bot.quest_exit(frame, None, dict(goal, **change)) is None


def test_field_click_rechecks_scope_and_threats(field, monkeypatch):
    frame, goal = field
    zones = SimpleNamespace(waypoint_mask=None)
    monsters, hazards = [], []
    monkeypatch.setattr(bot, "detect_monsters_with_boxes_bgr", lambda *a, **kw: ([], monsters))
    monkeypatch.setattr(bot, "detect_danger_hazards_bgr", lambda *a, **kw: hazards)

    def safe(**changes):
        return bot._field_sign_still_safe(frame, None, zones, goal, dict(goal, **changes))

    assert safe()
    assert not safe(instanceKey="other")
    assert not safe(stageId="other")
    assert not safe(worldSigns=[])
    hazards.append({})
    assert not safe()
    hazards.clear()
    monsters.append({})
    assert not safe()
