import math
import pytest
from play_runtime.boss_goal import BossGoal

@pytest.fixture(autouse=True)
def simple_title(monkeypatch):
    monkeypatch.setattr("play_runtime.boss_goal.same_title",lambda bar, title:bar[2]==title)

def test_boss_goal_search():
    goal = BossGoal()
    assert not goal.update(("rare", 100, "Rare"), [], None, 0, "A")
    assert not goal.update(("boss", 100, ""), [], None, 0, "A")
    assert goal.update(("boss", 100, "Alpha"), [], None, 1, "A")
    assert goal.source == "search"
    assert goal.point is None

    atlas = {"visited": [(10, 20)]}
    nav = {
        "originImg": (320, 240),
        "questExit": (500, 400),
        "destinationActive": True,
        "frontierImg": (600, 300),
        "pathImg": [(1, 2)],
        "moveImg": (400, 300),
        "atlas": atlas,
    }
    goal.apply(nav)
    assert nav["goalKind"] == "boss_chase"
    assert nav["goalImg"] == nav["goalProjectedImg"] == (320, 240)
    assert nav["goalText"] == "보스 위치 확인 중"
    assert nav["questExit"] is None
    assert nav["destinationActive"] is False
    assert nav["frontierImg"] is None
    assert nav["pathImg"] == []
    assert nav["moveImg"] is None
    assert nav["atlas"] is atlas
    assert atlas == {"visited": [(10, 20)]}


def test_boss_goal_priority():
    goal = BossGoal()
    bar = ("boss", 80, "Alpha")
    large = {"largeBody": True, "aim": (100, 110)}
    confirmed = {
        "bossTitle": "Alpha",
        "confirmed": True,
        "aimX": 200,
        "aimY": 210,
    }
    mark = {"markLocked": True, "aim": (300, 310)}
    rejected = [
        {"markLocked": True, "source": "boss_hold", "aim": (1, 1)},
        {"markLocked": True, "missed": 1, "aim": (2, 2)},
        {"markLocked": True, "eligible": False, "aim": (3, 3)},
        {"markLocked": True, "ineligible": True, "aim": (4, 4)},
        {"markLocked": True, "bossTitle": "Beta", "aim": (5, 5)},
        {"markLocked": True, "aim": (math.nan, 10)},
    ]

    assert goal.update(bar, rejected + [large, confirmed, mark], None, 0, "A")
    assert goal.point == (300, 310)
    assert goal.source == "mark"

    nav = {"originImg": (0, 0)}
    goal.apply(nav)
    assert nav["goalImg"] == nav["goalProjectedImg"] == (300, 310)

    assert goal.update(bar, rejected + [large, confirmed], None, 1, "A")
    assert goal.point == (200, 210)
    assert goal.source == "body"

    assert goal.update(bar, rejected + [large], None, 2, "A")
    assert goal.point == (100, 110)
    assert goal.source == "body"


def test_boss_goal_last_known_shift():
    goal = BossGoal()
    bar = ("boss", 60, "Alpha")
    boxes = [{"markLocked": True, "aim": (300, 200)}]

    assert goal.update(bar, boxes, (50, 50), 0, "A")
    assert goal.point == (300, 200)
    assert goal.last_seen == 0

    assert goal.update(None, [], (10, -5), 0.4, "A")
    assert goal.point == (310, 195)
    assert goal.source == "last_seen"
    assert goal.last_seen == 0

    assert goal.update(bar, [], (-3, 8), 0.6, "A")
    assert goal.point == (307, 203)
    assert goal.source == "last_seen"
    assert goal.last_seen == 0

    assert goal.update(bar, [], None, 5.0, "A")
    assert goal.point == (307, 203)
    assert goal.source == "last_seen"
    assert goal.last_seen == 0

    assert goal.update(bar, [], (4, -6), 5.01, "A")
    assert goal.point == (311, 197)
    assert goal.source == "last_seen"
    assert goal.last_seen == 0

    assert goal.update(bar, [], (-1, 3), 12.0, "A")
    assert goal.point == (310, 200)
    assert goal.source == "last_seen"
    assert goal.last_seen == 0

    assert goal.update(bar, [{"largeBody": True, "aim": (420, 260)}], (9, 9), 12.5, "A")
    assert goal.point == (420, 260)
    assert goal.source == "body"
    assert goal.last_seen == 12.5


def test_boss_goal_loss():
    goal = BossGoal()
    bar = ("boss", 50, "Alpha")
    boxes = [{"largeBody": True, "aim": (100, 200)}]

    assert goal.update(bar, boxes, None, 0, "A")
    assert goal.update(None, [], None, 0.7, "A")
    assert not goal.update(None, boxes, None, 0.71, "A")
    assert not goal.active
    assert goal.point is None
    assert goal.title is None
    assert goal.last_seen is None

    assert goal.update(bar, boxes, None, 1, "A")
    assert goal.update(bar, [], (5, -5), 7.0, "A")
    assert goal.point == (105, 195)
    assert goal.source == "last_seen"
    assert goal.update(None, [], None, 7.6, "A")
    assert not goal.update(None, boxes, None, 7.71, "A")
    assert not goal.active
    assert goal.point is None
    assert goal.title is None
    assert goal.last_seen is None

    nav = {"goalKind": "quest", "moveImg": (10, 20)}
    goal.apply(nav)
    assert nav == {"goalKind": "quest", "moveImg": (10, 20)}

    assert goal.update(bar, boxes, None, 10, "A")
    assert goal.update(bar, [], (5, 0), 16, "A")
    assert goal.point == (105, 200)
    assert not goal.update(None, [], None, 16.1, "B")
    assert not goal.active
    assert goal.point is None
    assert goal.last_seen is None

    assert goal.update(bar, boxes, None, 17, "A")
    assert goal.update(bar, [], None, 17.1, "B")
    assert goal.zone == "B"
    assert goal.point is None
    assert goal.source == "search"
    assert goal.last_seen is None

    assert goal.update(bar, boxes, None, 20, "B")
    assert goal.update(("boss", 90, "Beta"), [], None, 20.1, "B")
    assert goal.title == "Beta"
    assert goal.point is None
    assert goal.source == "search"
    assert goal.last_seen is None

    assert goal.update(("boss", 90, "Beta"), boxes, None, 21, "B")
    assert goal.update(("boss", 90, "Beta"), [], (10, 0), 27, "B")
    assert goal.point == (110, 200)
    assert goal.source == "last_seen"
    assert not goal.update(("boss", 0, "Beta"), boxes, None, 27.1, "B")
    assert not goal.active
    assert goal.point is None
    assert goal.title is None
    assert goal.last_seen is None


def test_failed_hover_preserves_position():
    goal = BossGoal()
    bar = ("boss", 80, "Alpha")
    assert goal.update(bar, [dict(largeBody=True, aimX=500, aimY=200)], None, 1, "A")
    reject = getattr(goal, "reject", None)
    if callable(reject):
        reject(dict(aimX=360, aimY=180))
        reject(dict(aimX=506, aimY=198))
    assert goal.point == (500, 200)
    assert goal.last_seen == 1
    assert goal.source in ("body", "last_seen")
    assert goal.active

    assert goal.update(bar, [dict(largeBody=True, aimX=506, aimY=198, missed=1)], (10, -5), 7, "A")
    assert goal.point == (510, 195)
    assert goal.source == "last_seen"
    assert goal.last_seen == 1
    if callable(reject):
        reject(dict(aimX=510, aimY=195))
    assert goal.point == (510, 195)
    assert goal.source == "last_seen"
    assert goal.last_seen == 1
    assert goal.active
