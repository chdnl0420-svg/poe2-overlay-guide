import re
from unittest.mock import Mock, call

import numpy as np
import pytest

from play_runtime import vision_actions, vision_feedback, vision_ranged
from play_runtime.vision_score_scene import Option


def _make_bindings():
    return {
        87: "move_up",
        65: "move_left",
        83: "move_down",
        68: "move_right",
        1: "mouse_left",
        2: "mouse_right",
        32: "dodge",
        81: "skill_4",
        69: "skill_5",
        49: "skill_1",
        123: "skill_6",
    }


def _make_realistic_worker():
    state = {"held": False, "direction": "", "attack": "", "owner": "", "seq": 0}

    def _respond(action, params):
        if action == "vision_hold":
            direction = params["direction"]
            attack = params["attack"]
            state["held"] = bool(direction or attack)
            state["direction"] = direction
            state["attack"] = attack
            state["owner"] = params["owner"]
            state["seq"] = params["seq"]
            return {
                "ok": True,
                "direction": direction,
                "attack": attack,
                "seq": params["seq"],
            }
        if action == "vision_release":
            state["held"] = False
            state["direction"] = ""
            state["attack"] = ""
            state["seq"] = params["seq"]
            return {"ok": True, "direction": "", "attack": "", "seq": params["seq"]}
        if action == "mouse_curve":
            return {"ok": True}
        state["held"] = False
        state["direction"] = ""
        state["attack"] = ""
        return {"ok": True}

    worker = Mock(side_effect=_respond)
    worker.hold_state = state
    return worker


def _make_worker():
    return _make_realistic_worker()


@pytest.fixture
def sustained_ctx():
    return dict(
        shot={"client": (-1200, 80, 1000, 600), "ok": True, "cropFallback": False, "frameId": 1, "captureStart": 10.0, "gameHwnd": 77},
        frame=np.zeros((576, 960, 3), dtype=np.uint8),
        bindings=_make_bindings(),
        allow=Mock(return_value=True),
        worker=_make_worker(),
        role_by_key={"mouse_right": "primary", "skill_4": "channel", "skill_1": "channel", "skill_5": "area"},
        release_worker=Mock(return_value={"ok": True}),
    )


def _pred(*keys, cursor=(0.6, 0.5), confidence=0.95):
    return dict(keys=list(keys), cursor=list(cursor), confidence=confidence)


def _sample(adapter, ctx, keys, point=()):
    x, y = point or (480, 200)
    return adapter.step_sustained(
        _pred(*keys, cursor=(x / 960, y / 576)), sampled=Option("play", keys, point), **ctx
    )


@pytest.mark.parametrize("first,next_keys", [
    (("mouse_right",), ("mouse_right",)),
    (("skill_4",), ("move_up", "mouse_right")),
    (("move_right", "mouse_right"), ("move_up", "skill_5")),
])
def test_sampled_attack_releases_at_original_aim_before_curve(sustained_ctx, first, next_keys):
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]
    sustained_ctx["release_worker"] = worker
    assert _sample(adapter, sustained_ctx, first, (490, 210))
    worker.reset_mock()
    assert _sample(adapter, sustained_ctx, next_keys, (560, 180))
    assert [c.args[0] for c in worker.call_args_list][:2] == ["vision_release", "mouse_curve"]
    assert worker.call_args_list[-1].args[0] == "vision_hold"
    assert worker.call_args_list[-1].args[1]["leaseMs"] == 350


def test_sampled_same_aim_keeps_primary_while_moving(sustained_ctx):
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]
    sustained_ctx["release_worker"] = worker
    assert _sample(adapter, sustained_ctx, ("mouse_right",), (490, 210))
    worker.reset_mock()
    assert _sample(adapter, sustained_ctx, ("move_up", "mouse_right"), (490, 210))
    assert [c.args[0] for c in worker.call_args_list] == ["vision_hold"]
    assert adapter.held_keys == {"move_up", "mouse_right"}


def test_sampled_attack_reaim_aborts_when_release_fails(sustained_ctx):
    adapter = vision_actions.VisionActions()
    assert _sample(adapter, sustained_ctx, ("mouse_right",), (490, 210))
    sustained_ctx["worker"].reset_mock()
    sustained_ctx["release_worker"].return_value = {"ok": False}
    assert not _sample(adapter, sustained_ctx, ("mouse_right",), (560, 180))
    sustained_ctx["worker"].assert_not_called()
    assert not _sample(adapter, sustained_ctx, ("mouse_right",), (560, 180))
    sustained_ctx["worker"].assert_not_called()


def test_sampled_small_aim_correction_checks_again_without_releasing(sustained_ctx, monkeypatch):
    monkeypatch.setattr(vision_actions, "monotonic", lambda: 10.)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]
    assert _sample(adapter, sustained_ctx, ("mouse_right",), (490, 210))
    worker.reset_mock()
    sustained_ctx["allow"] = Mock(side_effect=[True, False])
    assert not _sample(adapter, sustained_ctx, ("mouse_right",), (494, 210))
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve"]
    assert sustained_ctx["release_worker"].call_count == 1


def test_sampled_channel_reaim_keeps_original_channel_cap(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    assert _sample(adapter, sustained_ctx, ("skill_4",), (490, 210))
    clock.return_value = 11.7
    assert _sample(adapter, sustained_ctx, ("skill_4",), (560, 180))
    clock.return_value = 12.01
    assert not _sample(adapter, sustained_ctx, ("skill_4",), (560, 180))
    assert adapter.last_drop_reason == "channel_cap"


@pytest.mark.parametrize("duration", [.95, 1.45, 2.4])
def test_sampled_channel_lease_never_outlives_choice_or_cap(sustained_ctx, monkeypatch, duration):
    adapter = vision_actions.VisionActions()
    clock = Mock(return_value=10.)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    choice = Option("play", ("skill_4",), (480, 200), duration=duration)
    prediction = _pred("skill_4", cursor=(.5, 200/576))
    worker = sustained_ctx["worker"]
    deadline = 10. + min(duration, 2.)
    for elapsed in range(0, round(min(duration, 2.) * 1000), 200):
        t = 10. + elapsed / 1000
        clock.return_value = t
        assert adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
        lease = worker.call_args.args[1]["leaseMs"]
        assert adapter.hold_deadline == pytest.approx(min(deadline,t+.35))
        assert 1 <= lease <= 350
        assert t + lease/1000 <= deadline + 1e-9
        assert min(350, (deadline-t)*1000) - lease < 1.01
    clock.return_value = deadline
    worker.reset_mock()
    assert not adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    assert not adapter.holding
    worker.assert_not_called()


def test_sampled_channel_expires_while_renewal_is_being_validated(sustained_ctx, monkeypatch):
    adapter = vision_actions.VisionActions()
    clock = Mock(return_value=10.)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    choice = Option("play", ("skill_4",), (480, 200), duration=.95)
    prediction = _pred("skill_4", cursor=(.5, 200/576))
    assert adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    def delayed_check():
        clock.return_value = 11.
        return True
    clock.return_value = 10.87
    sustained_ctx["worker"].reset_mock()
    sustained_ctx["allow"] = delayed_check
    assert not adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    sustained_ctx["worker"].assert_not_called()
    assert not adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    sustained_ctx["worker"].assert_not_called()


@pytest.mark.parametrize("role", ["primary", "channel"])
def test_sampled_right_keeps_full_worker_lease(sustained_ctx, monkeypatch, role):
    adapter = vision_actions.VisionActions()
    clock = Mock(return_value=10.)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sustained_ctx["role_by_key"]["mouse_right"] = role
    choice = Option("play", ("mouse_right",), (480, 200), duration=.25)
    prediction = _pred("mouse_right", cursor=(.5, 200/576))
    assert adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    clock.return_value = 10.2
    assert adapter.step_sustained(prediction, sampled=choice, **sustained_ctx)
    assert sustained_ctx["worker"].call_args.args[1]["leaseMs"] == 350


@pytest.mark.parametrize("sampled,role,keys,allowed", [
    (True, "buff", ("skill_2",), True),
    (False, "buff", ("skill_2",), False),
    (True, "area", ("skill_2",), False),
    (True, "buff", ("move_up", "skill_2"), False),
])
def test_only_sampled_single_bound_m4_buff_is_a_side_click(sustained_ctx, sampled, role, keys, allowed):
    adapter = vision_actions.VisionActions()
    sustained_ctx["bindings"][5] = "skill_2"
    sustained_ctx["role_by_key"]["skill_2"] = role
    if sampled:
        result = _sample(adapter, sustained_ctx, keys)
    else:
        result = adapter.step_sustained(_pred(*keys), **sustained_ctx)
    assert result is allowed
    worker = sustained_ctx["worker"]
    if allowed:
        assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "click"]
        assert worker.call_args.args[1] == dict(x=-700, y=288, button="x1", holdMs=45, aimed=True)
        assert not adapter.holding
    else:
        worker.assert_not_called()


def test_initial_properties_and_unique_owner_and_increasing_seq(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    a = vision_actions.VisionActions()
    b = vision_actions.VisionActions()

    assert a.held_keys == set()
    assert a.held_attack == ""
    assert a.holding is False

    assert a.step_sustained(_pred("move_up"), **sustained_ctx) is True
    first_params = sustained_ctx["worker"].call_args_list[-1].args[1]
    assert re.fullmatch(r"[0-9a-f]{32}", first_params["owner"])
    assert first_params["seq"] == 1
    assert first_params["leaseMs"] == 350

    assert b.step_sustained(_pred("move_down"), **sustained_ctx) is True
    second_params = sustained_ctx["worker"].call_args_list[-1].args[1]
    assert re.fullmatch(r"[0-9a-f]{32}", second_params["owner"])
    assert second_params["owner"] != first_params["owner"]
    assert second_params["seq"] == 1

    assert a.step_sustained(_pred("move_right"), **sustained_ctx) is True
    assert sustained_ctx["worker"].call_args_list[-1].args[1]["seq"] == 2

    assert a.release(sustained_ctx["release_worker"]) is True
    rel_action, rel_params = sustained_ctx["release_worker"].call_args.args
    assert rel_action == "vision_release"
    assert rel_params == {"owner": first_params["owner"], "seq": 3}


def test_walk_only_sustained_canonical_directions_without_mouse_curve_or_walk_pulse(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_right", "move_up"), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["vision_hold"]
    params = sustained_ctx["worker"].call_args.args[1]
    assert set(params) == {"direction", "attack", "leaseMs", "seq", "owner"}
    assert params["direction"] == "up+right"
    assert params["attack"] == ""
    assert params["leaseMs"] == 350
    assert adapter.held_keys == {"move_up", "move_right"}
    assert adapter.held_attack == ""
    assert adapter.holding is True

    mutated = adapter.held_keys
    mutated.add("tampered")
    assert "tampered" not in adapter.held_keys


def test_verified_primary_right_aims_with_mouse_curve_and_holds_without_repeated_click_down(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    calls = sustained_ctx["worker"].call_args_list
    assert [c.args[0] for c in calls] == ["mouse_curve", "vision_hold"]
    assert calls[0] == call("mouse_curve", dict(x=-600, y=380, duration=55))
    assert calls[1].args[1]["direction"] == "up"
    assert calls[1].args[1]["attack"] == "right"
    assert adapter.held_keys == {"move_up", "mouse_right"}
    assert adapter.held_attack == "right"
    assert adapter.holding is True
    assert adapter.last_hold_was_keep is False

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.04
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    sustained_ctx["worker"].assert_not_called()
    assert adapter.last_hold_was_keep is True

    clock.return_value = 10.08
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    sustained_ctx["worker"].assert_not_called()

    clock.return_value = 10.12
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["vision_hold"]
    assert sustained_ctx["worker"].call_args.args[1]["seq"] == 2
    assert adapter.last_hold_was_keep is True

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.15
    assert adapter.step_sustained(_pred("move_up", "mouse_right", cursor=(0.5, 0.4)), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["mouse_curve"]
    assert sustained_ctx["worker"].call_args == call("mouse_curve", dict(x=-700, y=320, duration=55))

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.18
    assert adapter.step_sustained(_pred("move_down", "mouse_right", cursor=(0.5, 0.4)), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["vision_hold"]
    assert sustained_ctx["worker"].call_args.args[1]["direction"] == "down"
    assert sustained_ctx["worker"].call_args.args[1]["attack"] == "right"
    assert adapter.held_keys == {"move_down", "mouse_right"}

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.20
    assert adapter.step_sustained(_pred("move_down"), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["vision_hold"]
    assert sustained_ctx["worker"].call_args.args[1]["direction"] == "down"
    assert sustained_ctx["worker"].call_args.args[1]["attack"] == ""
    assert adapter.held_keys == {"move_down"}
    assert adapter.held_attack == ""
    assert adapter.holding is True


def test_primary_right_holds_past_channel_cap_without_locking(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    for i in range(1, 35):
        clock.return_value = 10.0 + i * 0.12
        assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
        assert adapter.holding is True
        assert adapter.held_attack == "right"
    sustained_ctx["release_worker"].assert_not_called()


@pytest.mark.parametrize("role_map", [{}, {"mouse_right": "area"}, {"mouse_right": "unknown"}, {"mouse_right": None}])
def test_unverified_right_uses_bounded_oneshot_not_hold_and_no_walk_pulse(sustained_ctx, monkeypatch, role_map):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sustained_ctx["role_by_key"] = role_map
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    actions = [c.args[0] for c in sustained_ctx["worker"].call_args_list]
    assert actions == ["mouse_curve", "click", "vision_hold"]
    assert sustained_ctx["worker"].call_args_list[1] == call(
        "click", dict(x=-600, y=380, button="right", holdMs=40, aimed=True)
    )
    assert sustained_ctx["worker"].call_args_list[2].args[1]["direction"] == "up"
    assert sustained_ctx["worker"].call_args_list[2].args[1]["attack"] == ""
    assert sustained_ctx["worker"].call_args_list[2].args[1]["leaseMs"] == 350
    assert adapter.held_keys == {"move_up"}
    assert adapter.held_attack == ""
    assert adapter.holding is True
    assert sustained_ctx["worker"].hold_state["held"] is True
    assert sustained_ctx["worker"].hold_state["direction"] == "up"
    assert sustained_ctx["worker"].hold_state["attack"] == ""


def test_keyboard_channel_letter_and_digit_cap_release_once_and_lock_until_clear(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("skill_4"), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["mouse_curve", "vision_hold"]
    assert sustained_ctx["worker"].call_args_list[1].args[1]["attack"] == "channel:Q"
    assert adapter.held_keys == {"skill_4"}
    assert adapter.held_attack == "channel:Q"
    assert adapter.holding is True

    clock.return_value = 11.0
    assert adapter.step_sustained(_pred("move_left", "skill_4"), **sustained_ctx) is True
    assert adapter.held_keys == {"move_left", "skill_4"}
    assert adapter.held_attack == "channel:Q"

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 12.0
    assert adapter.step_sustained(_pred("move_left", "skill_4"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "channel_cap"
    assert sustained_ctx["release_worker"].call_count == 1
    assert sustained_ctx["release_worker"].call_args.args[0] == "vision_release"
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""
    sustained_ctx["worker"].assert_not_called()

    clock.return_value = 12.1
    assert adapter.step_sustained(_pred("skill_4"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "channel_locked"
    assert sustained_ctx["release_worker"].call_count == 1
    sustained_ctx["worker"].assert_not_called()

    clock.return_value = 12.2
    assert adapter.step_sustained(_pred(confidence=0.0), **sustained_ctx) is False
    assert sustained_ctx["release_worker"].call_count == 1

    clock.return_value = 12.3
    assert adapter.step_sustained(_pred("skill_4"), **sustained_ctx) is True
    assert adapter.held_attack == "channel:Q"
    assert adapter.held_keys == {"skill_4"}

    assert adapter.release(sustained_ctx["release_worker"]) is True
    sustained_ctx["worker"].reset_mock()
    clock.return_value = 13.0
    assert adapter.step_sustained(_pred("skill_1"), **sustained_ctx) is True
    assert sustained_ctx["worker"].call_args_list[1].args[1]["attack"] == "channel:1"
    assert adapter.held_attack == "channel:1"
    assert adapter.held_keys == {"skill_1"}


def test_rmb_channel_holds_via_right_and_caps_then_locks_until_clear(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sustained_ctx["role_by_key"] = {"mouse_right": "channel"}
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert sustained_ctx["worker"].call_args_list[1].args[1]["attack"] == "right"
    assert adapter.held_attack == "right"
    assert adapter.held_keys == {"mouse_right"}

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 12.0
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "channel_cap"
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    assert adapter.held_attack == ""

    clock.return_value = 12.1
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "channel_locked"
    assert sustained_ctx["release_worker"].call_count == 1
    sustained_ctx["worker"].assert_not_called()

    clock.return_value = 12.2
    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert adapter.held_keys == {"move_up"}

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 12.4
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert adapter.held_attack == "right"


def test_left_dodge_and_instant_skills_remain_bounded_oneshot_and_no_held_left(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True
    sustained_ctx["worker"].reset_mock()

    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("mouse_left"), **sustained_ctx) is True
    assert sustained_ctx["release_worker"].call_count == 1
    assert sustained_ctx["worker"].call_args_list == [
        call("mouse_curve", dict(x=-600, y=380, duration=55)),
        call("click", dict(x=-600, y=380, button="left", holdMs=40, aimed=True)),
    ]
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.7
    assert adapter.step_sustained(_pred("mouse_left"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "cooldown"
    sustained_ctx["worker"].assert_not_called()

    clock.return_value = 11.2
    assert adapter.step_sustained(_pred("move_up", "dodge", "skill_5"), **sustained_ctx) is True
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == [
        "mouse_curve",
        "press_key",
        "press_key",
        "vision_hold",
    ]
    assert adapter.held_keys == {"move_up"}
    assert adapter.held_attack == ""
    assert sustained_ctx["worker"].hold_state["held"] is True
    assert sustained_ctx["worker"].hold_state["direction"] == "up"
    assert sustained_ctx["worker"].hold_state["attack"] == ""

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 11.25
    assert adapter.step_sustained(_pred("move_up", "dodge", "skill_5"), **sustained_ctx) is True
    sustained_ctx["worker"].assert_not_called()


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        {"ok": False, "direction": "up", "attack": "right", "seq": 1},
        {"ok": True, "direction": "down", "attack": "right", "seq": 1},
        {"ok": True, "direction": "up", "attack": "", "seq": 1},
        {"ok": True, "direction": "up", "attack": "right", "seq": 99},
        {"ok": True, "direction": "up", "attack": "right", "seq": True},
        {"ok": True},
        TimeoutError("worker timeout"),
    ],
)
def test_hold_response_echo_validation_and_immediate_raw_release_on_mismatch(sustained_ctx, monkeypatch, bad_response):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    def failing_worker(action, params):
        if action == "vision_hold":
            if isinstance(bad_response, Exception):
                raise bad_response
            return bad_response
        return {"ok": True}

    sustained_ctx["worker"] = Mock(side_effect=failing_worker)
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "worker_error"
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""
    assert sustained_ctx["release_worker"].call_count == 1
    rel_action, rel_params = sustained_ctx["release_worker"].call_args.args
    assert rel_action == "vision_release"
    assert rel_params["seq"] == 2
    assert all(c.args[0] != "vision_release" for c in sustained_ctx["worker"].call_args_list)


def test_raw_release_bypasses_allow_cooldown_and_clears_state_even_on_errors(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True

    sustained_ctx["allow"].return_value = False
    sustained_ctx["release_worker"].side_effect = RuntimeError("release transport failed")
    clock.return_value = 10.03
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "allow_veto"
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""

    sustained_ctx["release_worker"].reset_mock()
    assert adapter.release(sustained_ctx["release_worker"]) is True
    sustained_ctx["release_worker"].assert_not_called()


@pytest.mark.parametrize(
    "bad_pred",
    [
        None,
        _pred(confidence=0.2),
        _pred("move_up", confidence=float("nan")),
        _pred("mouse_right", cursor=(0.85, 0.5)),
        _pred("move_up", "move_down"),
        _pred("mouse_left", "move_up"),
        _pred("skill_6"),
        _pred(),
    ],
)
def test_immediate_release_on_invalid_input_or_plan(sustained_ctx, monkeypatch, bad_pred):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True
    sustained_ctx["worker"].reset_mock()

    clock.return_value = 10.04
    assert adapter.step_sustained(bad_pred, **sustained_ctx) is False
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    assert adapter.held_keys == set()
    sustained_ctx["worker"].assert_not_called()


def test_immediate_release_on_changed_binding_key_while_holding(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("skill_4"), **sustained_ctx) is True
    assert adapter.held_attack == "channel:Q"
    sustained_ctx["worker"].reset_mock()

    rebound = dict(sustained_ctx["bindings"])
    del rebound[81]
    rebound[82] = "skill_4"
    sustained_ctx["bindings"] = rebound
    clock.return_value = 10.05
    assert adapter.step_sustained(_pred("skill_4"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "changed_key"
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    assert adapter.held_attack == ""
    sustained_ctx["worker"].assert_not_called()


def test_ranged_permit_respected_in_sustained_mode_without_invented_direction(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    pred = _pred("move_up", "mouse_right", cursor=(0.72, 0.45))
    assert adapter.step_sustained(pred, **sustained_ctx) is False
    assert adapter.last_drop_reason == "cursor_bounds"
    sustained_ctx["worker"].assert_not_called()

    permit = vision_ranged.RightAttackPermit(
        frame_id=1,
        capture_start=10.0,
        client=(-1200, 80, 1000, 600),
        aim=(691, 259),
        game_hwnd=77,
        _token=vision_ranged._PERMIT_TOKEN,
    )
    vision_ranged.attach_permit(sustained_ctx["shot"], permit)
    assert adapter.step_sustained(pred, **sustained_ctx) is True
    assert adapter.held_keys == {"move_up", "mouse_right"}
    assert adapter.held_attack == "right"

    assert adapter.release(sustained_ctx["release_worker"]) is True
    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.05
    assert adapter.step_sustained(pred, **sustained_ctx) is False
    assert adapter.last_drop_reason == "cooldown"
    sustained_ctx["worker"].assert_not_called()


def test_rate_limit_enforced_and_releases_when_keep_cannot_be_sent(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions(max_commands=2, window_seconds=1.0)

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True
    sustained_ctx["worker"].reset_mock()

    clock.return_value = 10.15
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "rate_limit"
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    sustained_ctx["worker"].assert_not_called()


def test_vision_feedback_executed_sustained_labels_and_keep_suppression():
    bindings = _make_bindings()

    assert vision_feedback.executed(
        "vision_hold",
        {"direction": "up+right", "attack": "right", "leaseMs": 350, "seq": 1, "owner": "a" * 32},
        bindings,
    ) == ["move_up", "move_right", "mouse_right"]

    assert vision_feedback.executed(
        "vision_hold",
        {"direction": "left", "attack": "channel:Q", "leaseMs": 350, "seq": 2, "owner": "a" * 32},
        bindings,
    ) == ["move_left", "skill_4"]

    assert vision_feedback.executed(
        "vision_hold",
        {"direction": "", "attack": "channel:1", "leaseMs": 350, "seq": 3, "owner": "a" * 32},
        bindings,
    ) == ["skill_1"]

    assert vision_feedback.executed(
        "vision_hold",
        {"direction": "", "attack": "", "leaseMs": 350, "seq": 4, "owner": "a" * 32},
        bindings,
    ) == []

    assert vision_feedback.executed(
        "vision_release",
        {"owner": "a" * 32, "seq": 5},
        bindings,
    ) == []

    hold_params = {"direction": "up", "attack": "right", "leaseMs": 350, "seq": 6, "owner": "a" * 32}
    assert vision_feedback.executed("vision_hold", hold_params, bindings, keep=True) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, result={"ok": True, "keep": True}) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, result={"ok": True, "changed": False}) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, result={"ok": False}) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, previous={"move_up", "mouse_right"}) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, previous={"direction": "up", "attack": "right"}) == []
    assert vision_feedback.executed("vision_hold", hold_params, bindings, previous={"move_up"}) == ["move_up", "mouse_right"]
    assert vision_feedback.executed("vision_hold", hold_params, bindings, result={"ok": True, "changed": True}) == ["move_up", "mouse_right"]


def test_release_while_rate_exhausted_bypasses_budget_and_preserves_cooldowns(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions(max_commands=2, window_seconds=1.0)

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True
    assert adapter.is_click_on_cooldown(10.05) is True

    assert adapter.release(sustained_ctx["release_worker"]) is True
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    assert adapter.is_click_on_cooldown(10.05) is True

    sustained_ctx["worker"].reset_mock()
    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "rate_limit"
    sustained_ctx["worker"].assert_not_called()

    assert adapter.release(None) is True


def test_release_with_none_or_error_clears_active_hold_safely(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert adapter.holding is True
    assert adapter.release(None) is False
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""


@pytest.mark.parametrize("bad_vk", [88, 73, 67, 87, 123, 27])
def test_unsafe_channel_binding_rejected_and_releases_prior_hold(sustained_ctx, monkeypatch, bad_vk):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert adapter.holding is True
    sustained_ctx["worker"].reset_mock()

    bad_bindings = dict(sustained_ctx["bindings"])
    bad_bindings[bad_vk] = "skill_7"
    sustained_ctx["bindings"] = bad_bindings
    sustained_ctx["role_by_key"] = {**sustained_ctx["role_by_key"], "skill_7": "channel"}

    clock.return_value = 10.05
    assert adapter.step_sustained(_pred("skill_7"), **sustained_ctx) is False
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    sustained_ctx["worker"].assert_not_called()


def test_role_downgrade_mid_hold_releases_right_and_invalid_role_map_releases(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert adapter.held_attack == "right"
    sustained_ctx["worker"].reset_mock()

    sustained_ctx["role_by_key"] = {}
    clock.return_value = 10.30
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert sustained_ctx["release_worker"].call_count == 1
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == ["mouse_curve", "click"]
    assert adapter.holding is False
    assert adapter.held_attack == ""

    sustained_ctx["role_by_key"] = {"mouse_right": "primary"}
    clock.return_value = 10.60
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True

    sustained_ctx["role_by_key"] = "primary"
    clock.return_value = 10.65
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "invalid_roles"
    assert sustained_ctx["release_worker"].call_count == 2
    assert adapter.holding is False


def test_legacy_step_releases_prior_sustained_hold_and_preserves_legacy_timings(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert adapter.holding is True
    sustained_ctx["worker"].reset_mock()

    clock.return_value = 10.5
    assert adapter.step(
        _pred("move_up", "mouse_right"),
        shot=sustained_ctx["shot"],
        frame=sustained_ctx["frame"],
        bindings=sustained_ctx["bindings"],
        allow=sustained_ctx["allow"],
        worker=sustained_ctx["worker"],
    ) is True
    assert adapter.holding is False
    assert [c.args[0] for c in sustained_ctx["worker"].call_args_list] == [
        "vision_release",
        "mouse_curve",
        "click",
        "walk_pulse",
    ]


def test_session_feedback_coordination_skips_keep_and_records_transitions(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    recorded = []
    base_worker = _make_worker()

    def session_worker(action, params):
        prev = adapter.held_keys
        res = base_worker(action, params)
        labels = vision_feedback.executed(
            action,
            params,
            sustained_ctx["bindings"],
            result=res,
            previous=prev,
            keep=adapter.last_hold_was_keep,
        )
        if labels:
            recorded.append(labels)
        return res

    sustained_ctx["worker"] = Mock(side_effect=session_worker)

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    clock.return_value = 10.05
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    clock.return_value = 10.12
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    clock.return_value = 10.18
    assert adapter.step_sustained(_pred("move_up", "move_right", "mouse_right"), **sustained_ctx) is True
    clock.return_value = 10.30
    assert adapter.step_sustained(_pred("move_up", "move_right", "mouse_right"), **sustained_ctx) is True

    assert recorded == [
        ["move_up", "mouse_right"],
        ["move_up", "move_right", "mouse_right"],
    ]


def test_mixed_move_and_approved_attack_restores_single_fresh_hold_after_oneshot_without_ghost_hold(
    sustained_ctx, monkeypatch
):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == "right"

    worker.reset_mock()
    clock.return_value = 10.04
    assert adapter.step_sustained(_pred("move_up", "mouse_right", "skill_5"), **sustained_ctx) is True
    actions = [c.args[0] for c in worker.call_args_list]
    assert actions == ["mouse_curve", "press_key", "vision_hold"]
    assert actions.count("vision_hold") == 1
    assert worker.call_args_list[1] == call("press_key", dict(keys="E", holdMs=45))
    hold_params = worker.call_args_list[2].args[1]
    assert hold_params["direction"] == "up"
    assert hold_params["attack"] == "right"
    assert hold_params["leaseMs"] == 350
    assert adapter.holding is True
    assert adapter.held_keys == {"move_up", "mouse_right"}
    assert adapter.held_attack == "right"
    assert adapter.last_hold_was_keep is False
    assert worker.hold_state["held"] is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == "right"

    worker.reset_mock()
    clock.return_value = 10.08
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    worker.assert_not_called()
    assert worker.hold_state["held"] is True

    worker.reset_mock()
    clock.return_value = 10.40
    assert adapter.step_sustained(_pred("move_up", "mouse_right", "skill_5"), **sustained_ctx) is True
    actions_due = [c.args[0] for c in worker.call_args_list]
    assert actions_due == ["mouse_curve", "press_key", "vision_hold"]
    assert actions_due.count("vision_hold") == 1
    assert worker.hold_state["held"] is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == "right"


def test_mixed_move_and_unverified_click_restores_move_hold_when_already_holding(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sustained_ctx["role_by_key"] = {}
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert worker.hold_state["direction"] == "up"

    worker.reset_mock()
    clock.return_value = 10.05
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "click", "vision_hold"]
    assert worker.call_args_list[2].args[1]["direction"] == "up"
    assert worker.call_args_list[2].args[1]["attack"] == ""
    assert worker.hold_state["held"] is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == ""
    assert adapter.held_keys == {"move_up"}
    assert adapter.held_attack == ""


def test_channel_cap_preserved_across_instant_skill_oneshot_restore(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    sustained_ctx["role_by_key"] = {"mouse_right": "channel", "skill_5": "area"}
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    clock.return_value = 11.2
    assert adapter.step_sustained(_pred("move_up", "mouse_right", "skill_5"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True
    assert worker.hold_state["attack"] == "right"

    worker.reset_mock()
    clock.return_value = 12.0
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "channel_cap"
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    worker.assert_not_called()


def test_dodge_breaks_aim_clears_attack_requires_reacquisition_and_retains_movement(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == "right"

    worker.reset_mock()
    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("move_up", "mouse_right", "dodge"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "press_key", "vision_hold"]
    assert worker.call_args_list[1] == call("press_key", dict(keys="Space", dodge=True, holdMs=45))
    assert worker.call_args_list[2].args[1]["direction"] == "up"
    assert worker.call_args_list[2].args[1]["attack"] == ""
    assert adapter.holding is True
    assert adapter.held_keys == {"move_up"}
    assert adapter.held_attack == ""
    assert worker.hold_state["held"] is True
    assert worker.hold_state["direction"] == "up"
    assert worker.hold_state["attack"] == ""

    worker.reset_mock()
    clock.return_value = 10.55
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "vision_hold"]
    assert worker.call_args_list[1].args[1]["direction"] == "up"
    assert worker.call_args_list[1].args[1]["attack"] == "right"
    assert adapter.held_keys == {"move_up", "mouse_right"}
    assert adapter.held_attack == "right"
    assert worker.hold_state["attack"] == "right"


def test_dodge_without_movement_clears_attack_without_restoring_hold(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True
    assert worker.hold_state["attack"] == "right"

    worker.reset_mock()
    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("mouse_right", "dodge"), **sustained_ctx) is True
    assert sustained_ctx["release_worker"].call_count == 1
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "press_key"]
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""
    assert worker.hold_state["held"] is False

    worker.reset_mock()
    clock.return_value = 10.55
    assert adapter.step_sustained(_pred("mouse_right"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "vision_hold"]
    assert adapter.held_attack == "right"
    assert worker.hold_state["held"] is True


def test_dodge_clears_channel_skill_attack_and_keeps_movement_while_cooldown_dodge_does_not(
    sustained_ctx, monkeypatch
):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_left", "skill_4"), **sustained_ctx) is True
    assert adapter.held_attack == "channel:Q"

    worker.reset_mock()
    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("move_left", "skill_4", "dodge"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "press_key", "vision_hold"]
    assert worker.call_args_list[2].args[1]["direction"] == "left"
    assert worker.call_args_list[2].args[1]["attack"] == ""
    assert adapter.held_keys == {"move_left"}
    assert adapter.held_attack == ""
    assert worker.hold_state["direction"] == "left"
    assert worker.hold_state["attack"] == ""

    worker.reset_mock()
    clock.return_value = 10.6
    assert adapter.step_sustained(_pred("move_left", "skill_4", "dodge"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "vision_hold"]
    assert worker.call_args_list[1].args[1]["direction"] == "left"
    assert worker.call_args_list[1].args[1]["attack"] == "channel:Q"
    assert adapter.held_attack == "channel:Q"
    assert worker.hold_state["attack"] == "channel:Q"


def test_dodge_with_ranged_permit_blocks_unexecuted_right_side_aim_and_releases(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    worker.reset_mock()

    permit = vision_ranged.RightAttackPermit(
        frame_id=1,
        capture_start=10.0,
        client=(-1200, 80, 1000, 600),
        aim=(691, 259),
        game_hwnd=77,
        _token=vision_ranged._PERMIT_TOKEN,
    )
    vision_ranged.attach_permit(sustained_ctx["shot"], permit)
    clock.return_value = 10.5
    assert adapter.step_sustained(
        _pred("move_up", "mouse_right", "dodge", cursor=(0.72, 0.45)),
        **sustained_ctx,
    ) is False
    assert sustained_ctx["release_worker"].call_count == 1
    assert adapter.holding is False
    worker.assert_not_called()


def test_budget_failure_and_mid_sequence_veto_or_error_prevent_unsafe_or_ghost_hold(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    worker = sustained_ctx["worker"]

    tight = vision_actions.VisionActions(max_commands=2, window_seconds=1.0)
    assert tight.step_sustained(_pred("move_up", "skill_5"), **sustained_ctx) is False
    assert tight.last_drop_reason == "rate_limit"
    assert tight.holding is False
    assert worker.hold_state["held"] is False
    worker.assert_not_called()

    held_tight = vision_actions.VisionActions(max_commands=2, window_seconds=1.0)
    assert held_tight.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True
    worker.reset_mock()
    clock.return_value = 10.05
    assert held_tight.step_sustained(_pred("move_up", "skill_5"), **sustained_ctx) is False
    assert held_tight.last_drop_reason == "rate_limit"
    assert held_tight.holding is False
    assert sustained_ctx["release_worker"].call_count == 1
    worker.assert_not_called()

    adapter = vision_actions.VisionActions()
    worker = _make_realistic_worker()
    sustained_ctx["worker"] = worker
    sustained_ctx["release_worker"] = Mock(side_effect=worker)
    assert adapter.step_sustained(_pred("move_up", "mouse_right"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True

    worker.reset_mock()
    sustained_ctx["release_worker"].reset_mock()
    sustained_ctx["allow"] = Mock(side_effect=[True, True, False])
    clock.return_value = 10.05
    assert adapter.step_sustained(_pred("move_up", "mouse_right", "skill_5"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "allow_veto"
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "press_key", "vision_release"]
    assert adapter.holding is False
    assert adapter.held_keys == set()
    assert adapter.held_attack == ""
    assert worker.hold_state["held"] is False

    sustained_ctx["allow"] = Mock(return_value=True)
    worker = _make_realistic_worker()
    sustained_ctx["worker"] = worker
    sustained_ctx["release_worker"] = Mock(side_effect=worker)
    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert worker.hold_state["held"] is True

    def fail_press(action, params):
        if action == "press_key":
            raise RuntimeError("press transport failed")
        return worker(action, params)

    sustained_ctx["worker"] = Mock(side_effect=fail_press)
    clock.return_value = 10.5
    assert adapter.step_sustained(_pred("move_up", "skill_5"), **sustained_ctx) is False
    assert adapter.last_drop_reason == "worker_error"
    assert adapter.holding is False
    assert worker.hold_state["held"] is False


def test_exact_120ms_keep_interval_floating_point_boundary(sustained_ctx, monkeypatch):
    clock = Mock(return_value=10.00)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = sustained_ctx["worker"]

    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    worker.reset_mock()

    clock.return_value = 10.119
    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    worker.assert_not_called()
    assert adapter.last_hold_was_keep is True

    clock.return_value = 10.12
    assert (10.12 - 10.00) < 0.12
    assert adapter.step_sustained(_pred("move_up"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["vision_hold"]
    assert adapter.last_hold_was_keep is True

    worker.reset_mock()
    clock.return_value = 10.18
    assert adapter.step_sustained(_pred("move_down"), **sustained_ctx) is True
    worker.reset_mock()

    clock.return_value = 10.30
    assert (10.30 - 10.18) > 0.12
    assert adapter.step_sustained(_pred("move_down"), **sustained_ctx) is True
    assert [c.args[0] for c in worker.call_args_list] == ["vision_hold"]
    assert adapter.last_hold_was_keep is True
