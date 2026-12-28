from unittest.mock import Mock, call

import numpy as np
import pytest

from play_runtime import vision_actions


@pytest.fixture
def context():
    return dict(shot={"client": (-1200, 80, 1000, 600)},
                frame=np.zeros((576, 960, 3), dtype=np.uint8),
                bindings={87: "move_up", 65: "move_left", 83: "move_down",
                          68: "move_right", 1: "mouse_left", 2: "mouse_right",
                          32: "dodge", 81: "skill_5", 123: "skill_6"},
                allow=Mock(return_value=True), worker=Mock(return_value={"ok": True}))


def predict(*keys):
    return dict(keys=list(keys), cursor=[.6, .5], confidence=.95)


def test_single_left_dispatches_without_virtual_cooldown(context, monkeypatch):
    adapter = vision_actions.VisionActions()
    monkeypatch.setattr(vision_actions, "monotonic", lambda: 10)
    assert adapter.step(predict("mouse_left"), **context)
    assert adapter.step(predict("mouse_left"), **context)
    assert context["worker"].call_args_list == [
        call("mouse_curve", dict(x=-600, y=380, duration=55)),
        call("click", dict(x=-600, y=380, button="left", aimed=True, holdMs=40)),
        call("mouse_curve", dict(x=-600, y=380, duration=55)),
        call("click", dict(x=-600, y=380, button="left", aimed=True, holdMs=40)),
    ]


@pytest.mark.parametrize("extra", ["move_up", "skill_5", "dodge", "mouse_right", "Ctrl"])
def test_left_must_be_alone(context, extra):
    assert not vision_actions.VisionActions().step(predict("mouse_left", extra), **context)
    context["worker"].assert_not_called()


def test_combined_pulses(context):
    adapter = vision_actions.VisionActions()
    prediction = predict("move_left", "move_up", "mouse_right", "skill_5")
    assert adapter.step(prediction, **context)
    assert adapter.release(context["worker"])
    assert context["worker"].call_args_list == [
        call("mouse_curve", dict(x=-600, y=380, duration=55)),
        call("click", dict(x=-600, y=380, button="right", aimed=True, holdMs=40)),
        call("press_key", dict(keys="Q", holdMs=45)),
        call("walk_pulse", dict(direction="up+left", holdMs=110)),
    ]
    assert context["allow"].call_count == 4


@pytest.mark.parametrize("name,key", [("dodge", "Space"), ("skill_5", "Q")])
def test_key(context, name, key):
    assert vision_actions.VisionActions().step(predict(name), **context)
    action, params = context["worker"].call_args.args
    assert action == "press_key" and params["keys"] == key
    assert params.get("dodge", False) == (name == "dodge")


@pytest.mark.parametrize("change", [
    dict(confidence=.1), dict(confidence=float("nan")), dict(cursor=[.01, .5]),
    dict(cursor=[.5, .99]), dict(cursor=[float("inf"), .4]), dict(cursor=None),
    dict(keys=[]), dict(keys=["move_left", "move_right"]),
    dict(keys=["move_down", "move_up"]), dict(keys=["mouse_left", "mouse_right"]),
    dict(keys=["skill_5", "skill_6"]), dict(keys=["move_left", "skill_7"]),
    dict(keys=["mouse_left", "mouse_left"]), dict(keys=["unknown"]),
])
def test_reject_before_cursor(context, change):
    context["bindings"][70] = "unknown"
    assert not vision_actions.VisionActions().step(predict("mouse_right") | change, **context)
    context["worker"].assert_not_called()


@pytest.mark.parametrize("rect", [None, (1, 2, 0, 600), (0, 0, 960), (0, 0, 960, -1)])
def test_invalid_client(context, rect):
    context["shot"]["client"] = rect
    assert not vision_actions.VisionActions().step(predict("move_up"), **context)
    context["worker"].assert_not_called()


@pytest.mark.parametrize("failure", [False, {"ok": False}, TimeoutError(), None])
def test_abort_mid_step(context, failure):
    if failure is False:
        context["allow"].side_effect = [True, False]
    else:
        context["worker"].side_effect = [failure]
    assert not vision_actions.VisionActions().step(predict("mouse_right", "move_up"), **context)
    assert context["worker"].call_count == 1


@pytest.mark.parametrize("action", ["mouse_left", "mouse_x1", "skill_6", "logout",
                                    "/exit", "trade", "chat", "weapon_swap", "Ctrl+Q",
                                    "inventory", "character", "press_key", "Shift"])
def test_unsafe_mix_blocks_whole_prediction(context, action):
    context["bindings"].setdefault(70, action)
    assert not vision_actions.VisionActions().step(predict("move_up", action), **context)
    context["worker"].assert_not_called()


def test_inventory_target(context):
    frame = context["frame"]
    frame[40:56, 740:860:2] = (30, 175, 225)
    frame[40:56, 741:860:2] = (20, 95, 130)
    frame[42:54, 935:948:2] = (30, 150, 210)
    prediction = predict("mouse_right") | dict(cursor=[.72, .45])
    assert not vision_actions.VisionActions().step(prediction, **context)
    context["worker"].assert_not_called()


def test_guard_loss_after_attack(context):
    context["allow"].side_effect = [True, True, RuntimeError()]
    assert not vision_actions.VisionActions().step(predict("mouse_right", "move_up"), **context)
    assert context["worker"].call_count == 2


@pytest.mark.parametrize("kwargs", [
    dict(max_commands=0), dict(max_commands=-5), dict(max_commands=True), dict(max_commands=1.5),
    dict(window_seconds=0), dict(window_seconds=-1.0), dict(window_seconds=float("nan")),
    dict(window_seconds=float("inf")), dict(window_seconds=False),
])
def test_invalid_rate_cap_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        vision_actions.VisionActions(**kwargs)
