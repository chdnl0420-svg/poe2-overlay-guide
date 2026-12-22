import cv2
import base64
import numpy as np

def test_priority_drops(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from play_runtime.computer import priority_drops

    monkeypatch.setattr(
        "play_runtime.computer.town", lambda zone: zone == "Town"
    )
    monkeypatch.setattr(
        "play_runtime.computer.bag_mask", lambda reference: reference
    )

    ok, encoded = cv2.imencode(".png", np.zeros((16, 16, 3), np.uint8))
    assert ok
    image = base64.b64encode(encoded.tobytes()).decode("ascii")
    cards = {"pickup": {"x": 8, "y": 8}}
    agent = {
        "running": True,
        "mode": "MOVE",
        "detectedMonsters": [],
        "bossPattern": False,
        "lastHpRatio": 0.65,
        "currentZone": "Field",
    }

    def make_app():
        return SimpleNamespace(
            local_only=True,
            storage="check_bag",
            manual=False,
            inventory_opened=False,
            stop=SimpleNamespace(is_set=Mock(return_value=False)),
            requested_stash=False,
            next_scan=100,
            gear_reference=None,
            safe_field=Mock(return_value=True),
            offer=Mock(return_value=cards),
            cleanup_checked=True,
            service_cards={"cleanup": True},
            in_combat=True,
        )

    app = make_app()
    assert priority_drops(app, image, agent, 100) == cards
    app.offer.assert_called_once()
    assert app.storage is None
    assert app.cleanup_checked is False
    assert app.service_cards == {}
    assert app.in_combat is False

    app = make_app()
    app.safe_field.return_value = False
    assert priority_drops(app, image, agent, 100) == {}
    app.offer.assert_not_called()
    assert app.storage == "check_bag"
    assert app.cleanup_checked is True
    assert app.service_cards == {"cleanup": True}
    assert app.in_combat is True

    app = make_app()
    assert priority_drops(app, image, {**agent, "currentZone": "Town"}, 100) == {}
    app.offer.assert_not_called()

    app = make_app()
    app.gear_reference = np.ones((5, 12), dtype=bool)
    assert priority_drops(app, image, agent, 100) == {}
    app.offer.assert_not_called()

    app = make_app()
    app.storage = "stash"
    assert priority_drops(app, image, agent, 100) == {}
    app.offer.assert_not_called()
    assert app.storage == "stash"

    app = make_app()
    app.offer.return_value = {}
    assert priority_drops(app, image, agent, 100) == {}
    assert app.storage == "check_bag"
    assert app.cleanup_checked is True
    assert app.service_cards == {"cleanup": True}
    assert app.in_combat is True

    app = make_app()
    app.storage = None
    assert priority_drops(app, image, agent, 100) == cards
    assert priority_drops(app, image, agent, 101) == cards
    assert app.offer.call_count == 2
    assert app.cleanup_checked is True
    assert app.service_cards == {"cleanup": True}
    assert app.in_combat is False

    for flag in ("manual", "inventory_opened", "requested_stash"):
        app = make_app()
        setattr(app, flag, True)
        assert priority_drops(app, image, agent, 100) == {}
        app.offer.assert_not_called()

    for override in (
        {"running": False},
        {"mode": "COMBAT"},
        {"detectedMonsters": [1]},
        {"bossPattern": True},
        {"lastHpRatio": 0.64},
    ):
        app = make_app()
        assert priority_drops(app, image, {**agent, **override}, 100) == {}
        app.offer.assert_not_called()

    app = make_app()
    app.stop.is_set.return_value = True
    assert priority_drops(app, image, agent, 100) == {}
    app.offer.assert_not_called()

    app = make_app()
    assert priority_drops(app, image, agent, 99) == {}
    assert priority_drops(app, "", agent, 100) == {}
    app.offer.assert_not_called()
