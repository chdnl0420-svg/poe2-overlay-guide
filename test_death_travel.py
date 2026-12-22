from types import SimpleNamespace

import pytest


from play_runtime.controller import previous_combat_zone
from play_runtime.farm_travel import death_travel_due


def test_no_act_metadata(zones):
    for row in zones:
        row.pop("act")
    names = [row["name_ko"] for row in zones]
    assert previous_combat_zone(names[5], zones, [names[3], names[0]]) == names[3]


@pytest.fixture
def zones():
    return [
        {"name_ko": "1막 전투", "act": 1, "is_town": False},
        {"name_ko": "2막 전투", "act": 2, "is_town": False},
        {"name_ko": "3막 초반", "act": 3, "is_town": False},
        {"name_ko": "3막 직전", "act": 3, "is_town": False},
        {"name_ko": "3막 마을", "act": 3, "is_town": True},
        {"name_ko": "3막 목표", "act": 3, "is_town": False},
        {"name_ko": "3막 이후", "act": 3, "is_town": False},
        {"name_ko": "4막 전투", "act": 4, "is_town": False},
    ]


@pytest.fixture
def app():
    return SimpleNamespace(
        storage=False,
        inventory_opened=False,
        manual=False,
    )


def test_previous_visited_combat_prefers_same_act_over_ancient_visit(zones):
    visited = ["3막 초반", "3막 직전", "1막 전투", "3막 목표"]
    assert previous_combat_zone("3막 목표", zones, visited) == "3막 직전"


def test_previous_visited_combat_uses_campaign_order(zones):
    visited = ["3막 직전", "3막 초반", "3막 마을", "1막 전투"]
    assert previous_combat_zone("3막 목표", zones, visited) == "3막 직전"


def test_previous_visited_combat_falls_back_to_prior_act(zones):
    visited = ["2막 전투", "1막 전투", "3막 마을"]
    assert previous_combat_zone("3막 목표", zones, visited) == "2막 전투"


def test_previous_visited_combat_never_returns_later_zones(zones):
    visited = ["3막 이후", "4막 전투", "3막 목표", "3막 마을"]
    assert previous_combat_zone("3막 목표", zones, visited) == ""


def test_previous_visited_combat_unknown_target(zones):
    assert previous_combat_zone("없는 지역", zones, ["1막 전투"]) == ""


def test_previous_visited_combat_no_visits(zones):
    assert previous_combat_zone("3막 목표", zones, []) == ""


def test_death_travel_due_non_gold_fallback(app):
    info = {
        "farmingFallback": True,
        "farmReturning": False,
        "farmDestination": "3막 직전",
        "goldFarming": False,
        "resting": False,
    }
    assert death_travel_due(info, app) is True


def test_death_travel_due_non_gold_returning(app):
    info = {
        "farmingFallback": False,
        "farmReturning": True,
        "farmDestination": "3막 목표",
        "goldFarming": False,
        "resting": False,
    }
    assert death_travel_due(info, app) is True


@pytest.mark.parametrize("destination", [None, "", "   ", False, 123])
def test_death_travel_due_invalid_destination(app, destination):
    info = {
        "farmingFallback": True,
        "farmDestination": destination,
    }
    assert death_travel_due(info, app) is False


@pytest.mark.parametrize("flag", ["goldFarming", "resting"])
@pytest.mark.parametrize("mode", ["farmingFallback", "farmReturning"])
def test_death_travel_due_blocked_by_info(app, flag, mode):
    info = {
        mode: True,
        "farmDestination": "3막 직전",
        flag: True,
    }
    assert death_travel_due(info, app) is False


@pytest.mark.parametrize("flag", ["storage", "inventory_opened", "manual"])
@pytest.mark.parametrize("mode", ["farmingFallback", "farmReturning"])
def test_death_travel_due_blocked_by_app(app, flag, mode):
    setattr(app, flag, True)
    info = {
        mode: True,
        "farmDestination": "3막 직전",
    }
    assert death_travel_due(info, app) is False


def test_death_travel_due_without_local_farming_mode(app):
    assert death_travel_due({"farmDestination": "3막 직전"}, app) is False


def test_death_travel_due_empty_info(app):
    assert death_travel_due({}, app) is False
@pytest.mark.parametrize("act,expected", [(3,"act3"), (None,None), (4,None)])
def test_destination_tab(monkeypatch,act,expected):
    from play_runtime import controller, farm_travel
    row=dict(name_ko="target",is_town=False,act=act)
    monkeypatch.setattr(controller,"_load_acts_zones",lambda:[row])
    assert farm_travel.destination_tab("target")==expected
    row["is_town"]=True
    assert farm_travel.destination_tab("target") is None


@pytest.mark.parametrize("flag", ["tradeActive","instanceResetNeeded"])
def test_return_interlocks(app,flag):
    info=dict(farmReturning=True,farmDestination="origin",originZone="origin")
    info[flag]=True
    assert not death_travel_due(info,app)


@pytest.mark.parametrize("mode", ["farmingFallback", "farmReturning"])
def test_tick_routes_before_cleanup(tmp_path, monkeypatch, app, mode):
    from queue import Queue
    from threading import Event
    from play_runtime import live, farm_travel

    app.cards = []
    session = SimpleNamespace(computer=app, root=tmp_path, stop=Event(),
                              messages=Queue(), order=SimpleNamespace(stage=None), gold_target=0)
    info = {mode: True, "farmDestination": "target"}
    monkeypatch.setattr(live, "read", lambda path: info if path.name == "continuous_stream_status.json" else {})
    calls = []
    monkeypatch.setattr(farm_travel, "local_reset", lambda a, data, now: calls.append(data) is None)
    live.Live.tick(session, None)
    assert calls == [info]
