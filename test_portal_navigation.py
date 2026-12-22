from types import SimpleNamespace
from unittest.mock import Mock

from play_runtime.portal_navigation import PortalRoute, allowed_exit


def snapshot():
    return dict(currentZone="출발지", instanceKey="a", stageId="one",
                goalProfile=dict(currentZone="출발지", goalKeywords=["독액지하실"]),
                portalPoints=[(902, 243, "독액 지하실")])


def test_projection_gap_and_scope():
    for field in ("currentZone", "instanceKey", "stageId"):
        goal = snapshot()
        atlas = SimpleNamespace(position=(1000, 900), destination_id=None, goal=None)
        def assign(point, now, reason):
            atlas.goal = point
            atlas.destination_id = "new" if point else None
        atlas.set_destination = Mock(side_effect=assign)
        route = PortalRoute(Mock())
        route.update(atlas, goal, (500, 400), 1, None)
        assert atlas.goal == (1402, 743)
        goal["portalPoints"] = []
        for now, reason in ((35, "storage"), (91, "monsters"), (180, None)):
            assert not route.update(atlas, goal, None, now, reason)
            assert route.owner and atlas.goal == (1402, 743)
        goal["portalPoints"] = snapshot()["portalPoints"]
        assert not route.update(atlas, goal, (500, 400), 240, None)
        atlas.set_destination.assert_called_once()
        goal[field] = "changed"
        route.update(atlas, goal, (500, 400), 241, None)
        assert atlas.goal is None


def test_portal_revalidates_quest_even_without_pins():
    goal = snapshot()
    atlas = SimpleNamespace(position=(0, 0), destination_id="pin", set_destination=Mock())
    route = PortalRoute(Mock())
    assert route.update(atlas, goal, (500, 400), 1, None)
    goal["portalPoints"] = []
    goal["goalProfile"]["goalKeywords"] = []
    assert route.update(atlas, goal, None, 2, "storage")
    assert not route.owner and atlas.set_destination.call_count == 2
    assert atlas.set_destination.call_args.args[0] is None


def test_portal_yields_to_loot_and_replacement():
    goal = snapshot()
    atlas = SimpleNamespace(position=(0, 0), destination_id="pin", set_destination=Mock(),
                            loot_return=SimpleNamespace(target=(10, 20)))
    route = PortalRoute(Mock())
    assert not route.update(atlas, goal, (500, 400), 1, None)
    atlas.loot_return.target = None
    assert route.update(atlas, goal, (500, 400), 2, None)
    atlas.destination_id = "other"
    assert not route.update(atlas, goal, (500, 400), 55, None)
    assert not route.update(atlas, goal, (500, 400), 101, None)
    assert not route.owner
    atlas.set_destination.assert_called_once()


def test_page_change_releases_only_old_pin():
    goal = snapshot()
    old = SimpleNamespace(position=(0, 0), destination_id="pin", set_destination=Mock())
    new = SimpleNamespace(set_destination=Mock())
    route = PortalRoute(Mock())
    assert route.update(old, goal, (500, 400), 1, None)
    assert not route.update(new, goal, None, 2, "unaligned")
    assert not route.owner and old.set_destination.call_args.args[0] is None
    new.set_destination.assert_not_called()


def test_junk_and_paused_boss():
    goal = snapshot()
    assert not allowed_exit("독액지하실점", goal)
    atlas = SimpleNamespace(set_destination=Mock(), encounter=("zone", "key", 1, (1, 2)))
    PortalRoute(Mock()).update(atlas, goal, (500, 400), 1, None)
    atlas.set_destination.assert_not_called()


def test_tab_caption_never_clicks():
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import quest_exit
    goal = snapshot()
    goal.update(portalPoints=[(640, 360, "독액 지하실")],
                goalPoints=[(640, 340, "독액 지하실")])
    assert quest_exit(np.zeros((720, 1280, 3), dtype=np.uint8), None, goal) is None
