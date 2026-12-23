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


def test_single_left_and_shared_cooldown(context, monkeypatch):
    adapter = vision_actions.VisionActions()
    monkeypatch.setattr(vision_actions, "monotonic", lambda: 10)
    assert adapter.step(predict("mouse_left"), **context)
    assert not adapter.step(predict("mouse_left"), **context)
    assert context["worker"].call_args_list == [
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
    dict(confidence=.1), dict(confidence=float("nan")), dict(cursor=[.2, .6]),
    dict(cursor=[.5, .95]), dict(cursor=[float("inf"), .4]), dict(cursor=None),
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


def test_cooldown_keeps_movement_and_recovers(context, monkeypatch):
    clock = Mock(return_value=10.)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]
    prediction = predict("mouse_right", "skill_5", "move_left")
    assert adapter.step(prediction, **context)
    assert worker.call_args_list[1].args[1]["button"] == "right"
    worker.reset_mock()
    assert adapter.step(prediction, **context)
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "walk_pulse"]
    clock.return_value += 1
    worker.reset_mock()
    assert adapter.step(prediction, **context)
    assert [c.args[0] for c in worker.call_args_list] == [
        "mouse_curve", "click", "press_key", "walk_pulse"]


@pytest.mark.parametrize("action", ["mouse_left", "mouse_x1", "skill_6", "logout",
                                    "/exit", "trade", "chat", "weapon_swap", "Ctrl+Q",
                                    "inventory", "character", "press_key", "Shift"])
def test_unsafe_mix_blocks_whole_prediction(context, action):
    context["bindings"].setdefault(70, action)
    assert not vision_actions.VisionActions().step(predict("move_up", action), **context)
    context["worker"].assert_not_called()


def test_inventory_target(context):
    prediction = predict("mouse_right") | dict(cursor=[.72, .45])
    assert not vision_actions.VisionActions().step(prediction, **context)
    context["worker"].assert_not_called()


def test_guard_loss_after_attack(context):
    context["allow"].side_effect = [True, True, RuntimeError()]
    assert not vision_actions.VisionActions().step(predict("mouse_right", "move_up"), **context)
    assert context["worker"].call_count == 2


def test_rolling_second_cap_across_all_command_types(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]
    allow = context["allow"]

    assert adapter.step(predict("mouse_right", "skill_5", "move_left"), **context)
    clock.return_value = 10.1
    assert adapter.step(predict("dodge", "move_up"), **context)
    clock.return_value = 10.2
    assert adapter.step(predict("mouse_right", "move_left"), **context)
    clock.return_value = 10.3
    assert adapter.step(predict("skill_5", "move_down"), **context)
    clock.return_value = 10.4
    assert adapter.step(predict("mouse_right", "move_right"), **context)
    clock.return_value = 10.5
    assert adapter.step(predict("move_left"), **context)
    clock.return_value = 10.6
    assert adapter.step(predict("move_left"), **context)
    clock.return_value = 10.7
    assert adapter.step(predict("move_left"), **context)
    clock.return_value = 10.8
    assert adapter.step(predict("move_left"), **context)

    assert worker.call_count == 20
    assert {c.args[0] for c in worker.call_args_list} == {
        "mouse_curve", "click", "press_key", "walk_pulse"}

    worker.reset_mock()
    allow.reset_mock()
    clock.return_value = 10.99
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()
    allow.assert_not_called()

    clock.return_value = 11.0
    assert adapter.step(predict("mouse_right", "skill_5", "move_left"), **context)
    assert worker.call_count == 4

    worker.reset_mock()
    allow.reset_mock()
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()
    allow.assert_not_called()


def test_insufficient_budget_rejects_whole_plan_without_partial_dispatch(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]
    allow = context["allow"]

    for _ in range(18):
        assert adapter.step(predict("move_left"), **context)
    assert worker.call_count == 18

    worker.reset_mock()
    allow.reset_mock()
    clock.return_value = 10.95
    assert not adapter.step(predict("mouse_right", "skill_5", "move_left"), **context)
    worker.assert_not_called()
    allow.assert_not_called()

    assert adapter.step(predict("move_left"), **context)
    assert [c.args[0] for c in worker.call_args_list] == ["walk_pulse"]

    worker.reset_mock()
    clock.return_value = 11.0
    assert adapter.step(predict("mouse_right", "skill_5", "move_left"), **context)
    assert [c.args[0] for c in worker.call_args_list] == [
        "mouse_curve", "click", "press_key", "walk_pulse"]


@pytest.mark.parametrize("failure", [TimeoutError(), RuntimeError(), {"ok": False}, None])
def test_attempted_calls_counted_on_exceptions_and_failures(context, monkeypatch, failure):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]
    worker.side_effect = [failure] * 20

    for _ in range(20):
        assert not adapter.step(predict("move_left"), **context)
    assert worker.call_count == 20

    worker.reset_mock()
    worker.side_effect = None
    worker.return_value = {"ok": True}
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()

    clock.return_value = 11.0
    assert adapter.step(predict("move_left"), **context)
    assert worker.call_count == 1


def test_mid_plan_exception_counts_each_attempted_call(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]

    for _ in range(18):
        assert adapter.step(predict("move_left"), **context)
    worker.reset_mock()
    worker.side_effect = [{"ok": True}, TimeoutError()]
    assert not adapter.step(predict("dodge"), **context)
    assert worker.call_count == 2

    worker.reset_mock()
    worker.side_effect = None
    worker.return_value = {"ok": True}
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()


def test_allow_stop_never_counts_unattempted_commands(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]
    allow = context["allow"]

    for _ in range(16):
        assert adapter.step(predict("move_left"), **context)
    assert worker.call_count == 16

    worker.reset_mock()
    allow.side_effect = [True, False]
    assert not adapter.step(predict("mouse_right", "move_left"), **context)
    assert worker.call_count == 1

    worker.reset_mock()
    allow.side_effect = None
    allow.return_value = True
    assert adapter.step(predict("mouse_right", "move_left"), **context)
    assert worker.call_count == 3

    worker.reset_mock()
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()


def test_release_never_delayed_and_does_not_reset_budget(context, monkeypatch):
    import time

    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sleep_spy = Mock(side_effect=AssertionError("must not sleep"))
    monkeypatch.setattr(time, "sleep", sleep_spy)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]

    for _ in range(20):
        assert adapter.step(predict("move_left"), **context)
    worker.reset_mock()

    assert not adapter.step(predict("move_left"), **context)
    assert adapter.release(worker) is True
    assert not hasattr(adapter, "reset")

    clock.return_value = 10.5
    assert not adapter.step(predict("move_left"), **context)
    worker.assert_not_called()
    sleep_spy.assert_not_called()


def test_cap_is_per_dispatcher_and_preserves_individual_cooldowns(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter_a = vision_actions.VisionActions()
    adapter_b = vision_actions.VisionActions()
    worker = context["worker"]

    for _ in range(20):
        assert adapter_a.step(predict("move_left"), **context)
    worker.reset_mock()

    assert not adapter_a.step(predict("move_left"), **context)
    assert adapter_b.step(predict("mouse_right", "skill_5", "move_left"), **context)
    assert worker.call_count == 4

    for _ in range(14):
        assert adapter_b.step(predict("move_left"), **context)
    assert worker.call_count == 18

    worker.reset_mock()
    clock.return_value = 10.1
    assert adapter_b.step(predict("mouse_right", "skill_5", "move_left"), **context)
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "walk_pulse"]


@pytest.mark.parametrize("kwargs", [
    dict(max_commands=0), dict(max_commands=-5), dict(max_commands=True), dict(max_commands=1.5),
    dict(window_seconds=0), dict(window_seconds=-1.0), dict(window_seconds=float("nan")),
    dict(window_seconds=float("inf")), dict(window_seconds=False),
])
def test_invalid_rate_cap_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        vision_actions.VisionActions(**kwargs)
