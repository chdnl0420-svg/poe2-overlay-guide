from types import SimpleNamespace

from play_runtime import live
from play_runtime import poe2_local_reflex_bot as bot


def test_only_outbound_origin():
    info = dict(farmingFallback=True, originZone="A", fallbackZone="B", farmDestination="B")
    assert bot.death_departure(info, "A")
    assert not bot.death_departure(info, "B")
    for change in (dict(goldFarming=True), dict(farmReturning=True), dict(farmDestination="C"),
                   dict(fallbackZone="A", farmDestination="A"), dict(farmingFallback=False)):
        assert not bot.death_departure(dict(info, **change), "A")


def test_block_transition_releases_guard(monkeypatch):
    events = []
    monkeypatch.setattr(live, "log_event", lambda *a, **kw: events.append(kw))
    app = SimpleNamespace(review_until=90)
    for key in ("bossFight", "deathTravelBlocked"):
        assert live.travel_blocked(app, {key: True})
    assert app.review_until == 0 and len(events) == 1
    assert not live.travel_blocked(app, {})
    assert len(events) == 2


def test_retreat_requires_fresh_anchor_and_safe_path(monkeypatch):
    view = SimpleNamespace(navigation=dict(originImg=(200, 200)), zones=None, hazards=[], hsv=None)
    frame = SimpleNamespace(shape=(400, 400))
    goal = SimpleNamespace(point=(300, 200), last_seen=1)
    monkeypatch.setattr(bot, "detect_ground_loot_label_candidates_bgr", lambda *a: [])
    monkeypatch.setattr(bot, "attack_marker", lambda *a: False)
    monkeypatch.setattr(bot, "ground_label_at", lambda *a: False)
    monkeypatch.setattr(bot, "_escape_floor_score", lambda *a: 1)
    monkeypatch.setattr(bot, "safe_move_point", lambda v, p: p[0] < 200)
    assert bot.boss_retreat(view, frame, goal, {}, 1.1)[0] < 200
    assert bot.boss_retreat(view, frame, goal, {}, 2) is None
    monkeypatch.setattr(bot, "safe_move_point", lambda *a: False)
    assert bot.boss_retreat(view, frame, goal, {}, 1.1) is None
