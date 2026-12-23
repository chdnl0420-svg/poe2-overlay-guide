import math
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from play_runtime import vision_actions
from play_runtime import vision_policy as vp


def _logit(prob):
    return math.log(prob / (1.0 - prob))


def _make_policy(tmp_path, monkeypatch, keys, outputs):
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: torch.nn.Identity())
    monkeypatch.setattr(vp, "_features", lambda *args: torch.zeros(1, vp.DIM))
    model = vp._Head(len(keys))
    path = tmp_path / "candidate.pt"
    torch.save(dict(keys=list(keys), head=model.state_dict(), encoder={}), path)
    policy = vp.VisionPolicy(path, "cpu")
    queue = list(outputs)

    def fake_head(x, state=None):
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(item):
            return item(x, state)
        return item, state

    policy.head = fake_head
    return policy


@pytest.fixture
def context():
    return dict(
        shot={"client": (-1200, 80, 1000, 600)},
        frame=np.zeros((576, 960, 3), dtype=np.uint8),
        bindings={
            87: "move_up",
            65: "move_left",
            83: "move_down",
            68: "move_right",
            1: "mouse_left",
            2: "mouse_right",
            32: "dodge",
            81: "skill_5",
            123: "skill_6",
        },
        allow=Mock(return_value=True),
        worker=Mock(return_value={"ok": True}),
    )


def _predict(*keys, cursor=(.55, .40), confidence=.95):
    return dict(keys=list(keys), cursor=list(cursor), confidence=confidence)


def test_strong_movement_ignores_uncertain_unrelated_actions_and_dispatches_walk(
    tmp_path, monkeypatch, context
):
    keys = ["move_up", "move_down", "move_left", "move_right", "mouse_right", "skill_5", "dodge"]
    logits = torch.tensor([[[
        _logit(.10),
        _logit(.05),
        _logit(.12),
        _logit(.92),
        _logit(.42),
        _logit(.58),
        _logit(.46),
        0.0,
        -0.4,
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [logits])

    pred = policy.predict(context["frame"])
    assert pred["keys"] == ["move_right"]
    assert pred["confidence"] == pytest.approx(.92, abs=1e-4)
    assert len(pred["cursor"]) == 2
    assert all(0.0 <= c <= 1.0 for c in pred["cursor"])
    assert vision_actions.drop_reason(pred, context["shot"], context["frame"], context["bindings"]) == ""

    adapter = vision_actions.VisionActions()
    assert adapter.step(pred, **context) is True
    assert context["worker"].call_args_list == [
        call("walk_pulse", dict(direction="right", holdMs=110)),
    ]


def test_confidence_is_min_over_emitted_keys_only(tmp_path, monkeypatch):
    keys = ["move_up", "move_left", "skill_5", "dodge"]
    logits = torch.tensor([[[
        _logit(.96),
        _logit(.74),
        _logit(.61),
        _logit(.48),
        0.0,
        0.0,
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [logits])

    pred = policy.predict(np.zeros((576, 960, 3), dtype=np.uint8))
    assert pred["keys"] == ["move_up", "move_left"]
    assert pred["confidence"] == pytest.approx(.74, abs=1e-4)


def test_predict_retains_decode_conflict_resolution(tmp_path, monkeypatch):
    keys = ["move_left", "move_right", "move_up", "move_down"]
    winner = torch.tensor([[[
        _logit(.94),
        _logit(.85),
        _logit(.80),
        _logit(.80),
        0.0,
        0.0,
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [winner])

    pred = policy.predict(np.zeros((576, 960, 3), dtype=np.uint8))
    assert pred["keys"] == ["move_left"]
    assert pred["confidence"] == pytest.approx(.94, abs=1e-4)


def test_predict_no_action_when_all_keys_below_threshold(tmp_path, monkeypatch, context):
    keys = ["move_up", "mouse_right", "dodge"]
    logits = torch.tensor([[[
        _logit(.69),
        _logit(.55),
        _logit(.15),
        0.0,
        -0.2,
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [logits])

    pred = policy.predict(context["frame"])
    assert pred["keys"] == []
    assert pred["confidence"] == 0.0
    assert len(pred["cursor"]) == 2
    reason = vision_actions.drop_reason(pred, context["shot"], context["frame"], context["bindings"])
    assert isinstance(reason, str) and reason != ""
    assert vision_actions.VisionActions().step(pred, **context) is False
    context["worker"].assert_not_called()


def test_predict_exact_threshold_keeps_strong_and_drops_just_below(tmp_path, monkeypatch):
    keys = ["move_up", "dodge"]
    logits = torch.tensor([[[
        _logit(.7001),
        _logit(.6999),
        0.0,
        0.0,
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [logits])

    pred = policy.predict(np.zeros((576, 960, 3), dtype=np.uint8))
    assert pred["keys"] == ["move_up"]
    assert pred["confidence"] >= .70


@pytest.mark.parametrize("bad_output", [
    torch.tensor([[[5.0, float("nan"), 0.0, 0.0]]], dtype=torch.float32),
    torch.tensor([[[5.0, float("inf"), 0.0, 0.0]]], dtype=torch.float32),
    torch.tensor([[[5.0, float("-inf"), 0.0, 0.0]]], dtype=torch.float32),
    torch.tensor([[[5.0, -5.0, float("nan"), 0.0]]], dtype=torch.float32),
    torch.tensor([[[5.0, -5.0, 0.0, float("inf")]]], dtype=torch.float32),
    torch.tensor([[[5.0, 0.0, 0.0]]], dtype=torch.float32),
])
def test_predict_fails_closed_on_invalid_or_nonfinite(tmp_path, monkeypatch, context, bad_output):
    keys = ["move_up", "dodge"]
    good = torch.tensor([[[_logit(.91), _logit(.10), 0.0, -0.4]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [bad_output, good])

    pred = policy.predict(context["frame"])
    assert set(pred) == {"keys", "cursor", "confidence"}
    assert pred["keys"] == []
    assert pred["confidence"] == 0.0
    assert len(pred["cursor"]) == 2
    assert all(type(c) is float and math.isfinite(c) for c in pred["cursor"])
    assert vision_actions.VisionActions().step(pred, **context) is False
    context["worker"].assert_not_called()

    recovered = policy.predict(context["frame"])
    assert recovered["keys"] == ["move_up"]
    assert recovered["confidence"] >= .70


def test_decode_training_threshold_unchanged():
    keys = ["move_left", "move_right", "skill_5"]
    decoded = vp._decode(keys, torch.tensor([[0.1, 0.05, 0.01]]))
    assert decoded.tolist() == [[True, False, True]]


@pytest.mark.parametrize("keys,expected", [
    (["move_up"], True),
    (["move_down", "move_left"], True),
    (("move_up", "move_right"), True),
    ([], False),
    (None, False),
    ("move_up", False),
    (["move_up", "move_up"], False),
    (["move_left", "move_right"], False),
    (["move_up", "move_down"], False),
    (["move_up", "mouse_right"], False),
    (["move_up", "dodge"], False),
    (["move_up", "skill_5"], False),
    (["mouse_left"], False),
    (["unknown"], False),
    ([123], False),
])
def test_is_walk_only(keys, expected):
    result = vision_actions.is_walk_only(keys)
    assert type(result) is bool
    assert result is expected


def test_drop_reason_empty_for_valid_and_short_code_for_invalid(context):
    shot = context["shot"]
    frame = context["frame"]
    bindings = context["bindings"]

    assert vision_actions.drop_reason(_predict("move_up"), shot, frame, bindings) == ""
    assert vision_actions.drop_reason(_predict("move_up", "mouse_right"), shot, frame, bindings) == ""
    assert vision_actions.drop_reason(_predict("move_up", cursor=(.72, .45)), shot, frame, bindings) == ""
    assert vision_actions.drop_reason(_predict("move_down", cursor=(.20, .60)), shot, frame, bindings) == ""
    assert vision_actions.drop_reason(_predict("move_left", "move_up", cursor=(.02, .95)), shot, frame, bindings) == ""

    cases = [
        (_predict("move_up", confidence=.69), shot, frame, bindings),
        (_predict("move_up", confidence=float("nan")), shot, frame, bindings),
        (_predict("move_up", confidence=True), shot, frame, bindings),
        (_predict(), shot, frame, bindings),
        (_predict("move_left", "move_right"), shot, frame, bindings),
        (_predict("mouse_left", "move_up"), shot, frame, bindings),
        (_predict("skill_5", "skill_6"), shot, frame, bindings),
        (_predict("move_up", "skill_7"), shot, frame, bindings),
        (_predict("mouse_right", cursor=(.72, .45)), shot, frame, bindings),
        (_predict("mouse_right", cursor=(.20, .60)), shot, frame, bindings),
        (_predict("move_up", "mouse_right", cursor=(.72, .45)), shot, frame, bindings),
        (_predict("move_up", "skill_5", cursor=(.20, .60)), shot, frame, bindings),
        (_predict("move_up", cursor=(float("inf"), .40)), shot, frame, bindings),
        (_predict("move_up") | dict(cursor=None), shot, frame, bindings),
        (_predict("move_up"), {"client": (0, 0, 100, 100)}, frame, bindings),
        (_predict("move_up"), shot, np.zeros((100, 100, 3), dtype=np.uint8), bindings),
        (None, shot, frame, bindings),
        (_predict("move_up"), None, frame, bindings),
        (_predict("move_up"), shot, None, bindings),
        (_predict("move_up"), shot, frame, None),
    ]
    for pred, s, f, b in cases:
        reason = vision_actions.drop_reason(pred, s, f, b)
        assert isinstance(reason, str) and 0 < len(reason) <= 32
        assert " " not in reason


def test_pure_walk_skips_mouse_curve_and_preserves_guards(context):
    adapter = vision_actions.VisionActions()
    assert adapter.step(_predict("move_left", "move_up"), **context) is True
    assert context["worker"].call_args_list == [
        call("walk_pulse", dict(direction="up+left", holdMs=110)),
    ]
    assert context["allow"].call_count == 1

    for bad_cursor in ((.72, .45), (.20, .60), (.02, .95), (.98, .05)):
        context["worker"].reset_mock()
        context["allow"].reset_mock()
        pred = _predict("move_down", cursor=bad_cursor)
        pt = vision_actions._point(pred, context["shot"], context["frame"])
        assert isinstance(pt, dict) and set(pt) == {"x", "y"}
        x, y, w, h = context["shot"]["client"]
        dx, dy = pt["x"] - x, pt["y"] - y
        assert dx * 100 < 62 * w and dy >= 35
        assert not (dx * 960 < 435 * w and dy * 576 >= 245 * h)
        assert vision_actions.drop_reason(pred, context["shot"], context["frame"], context["bindings"]) == ""
        assert adapter.step(pred, **context) is True
        assert context["worker"].call_args_list == [
            call("walk_pulse", dict(direction="down", holdMs=110)),
        ]
        assert context["allow"].call_count == 1

    context["worker"].reset_mock()
    assert adapter.step(_predict("move_up", "mouse_right", cursor=(.72, .45)), **context) is False
    assert adapter.step(_predict("move_up", "mouse_right", cursor=(.20, .60)), **context) is False
    assert adapter.step(_predict("mouse_right", cursor=(.72, .45)), **context) is False
    assert adapter.step(_predict("mouse_left", cursor=(.20, .60)), **context) is False
    assert adapter.step(_predict("skill_5", cursor=(.20, .60)), **context) is False
    assert adapter.step(_predict("dodge", cursor=(.72, .45)), **context) is False
    assert adapter.step(_predict("move_up", confidence=.69), **context) is False
    assert adapter.step(_predict("move_up", cursor=(float("inf"), .40)), **context) is False
    assert adapter.step(_predict("move_up") | dict(cursor=None), **context) is False
    context["worker"].assert_not_called()


def test_pure_walk_safe_point_minimum_client_and_policy_masked_cursor_e2e(
    tmp_path, monkeypatch, context
):
    min_shot = {"client": (-100, 50, 320, 200)}
    pred = _predict("move_down", cursor=(.22, .74), confidence=.82)
    pt = vision_actions._point(pred, min_shot, context["frame"])
    assert isinstance(pt, dict) and set(pt) == {"x", "y"}
    assert type(pt["x"]) is int and type(pt["y"]) is int
    dx, dy = pt["x"] - (-100), pt["y"] - 50
    assert dx * 100 < 62 * 320 and dy >= 35
    assert not (dx * 960 < 435 * 320 and dy * 576 >= 245 * 200)

    keys = ["move_down", "move_right", "mouse_right", "skill_5", "dodge"]
    step1 = torch.tensor([[[
        _logit(.82),
        _logit(.48),
        _logit(.07),
        _logit(.02),
        _logit(.01),
        _logit(.22),
        _logit(.74),
    ]]], dtype=torch.float32)
    step2_stationary = torch.tensor([[[
        _logit(.64),
        _logit(.47),
        _logit(.07),
        _logit(.02),
        _logit(.01),
        _logit(.22),
        _logit(.74),
    ]]], dtype=torch.float32)
    policy = _make_policy(tmp_path, monkeypatch, keys, [step1, step2_stationary])

    p1 = policy.predict(context["frame"])
    assert p1["keys"] == ["move_down"]
    assert p1["confidence"] >= .70
    assert vision_actions.drop_reason(p1, context["shot"], context["frame"], context["bindings"]) == ""
    adapter = vision_actions.VisionActions()
    assert adapter.step(p1, **context) is True
    assert context["worker"].call_args_list == [
        call("walk_pulse", dict(direction="down", holdMs=110)),
    ]

    context["worker"].reset_mock()
    p2 = policy.predict(context["frame"])
    assert p2["keys"] == []
    assert p2["confidence"] == 0.0
    assert vision_actions.drop_reason(p2, context["shot"], context["frame"], context["bindings"]) == "empty_keys"
    assert adapter.step(p2, **context) is False
    context["worker"].assert_not_called()


def test_pure_walk_cooldown_and_budget_interaction(context, monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(vision_actions, "monotonic", clock)
    adapter = vision_actions.VisionActions()
    worker = context["worker"]

    assert adapter.step(_predict("mouse_right", "skill_5", "move_left"), **context) is True
    assert [c.args[0] for c in worker.call_args_list] == [
        "mouse_curve", "click", "press_key", "walk_pulse"
    ]

    worker.reset_mock()
    clock.return_value = 10.05
    assert adapter.step(_predict("mouse_right", "skill_5", "move_left"), **context) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "walk_pulse"]

    worker.reset_mock()
    for i in range(14):
        clock.return_value = 10.1 + i * 0.01
        assert adapter.step(_predict("move_right"), **context) is True
    assert worker.call_count == 14
    assert all(c.args[0] == "walk_pulse" for c in worker.call_args_list)

    worker.reset_mock()
    clock.return_value = 10.5
    assert adapter.step(_predict("move_right"), **context) is False
    worker.assert_not_called()

    clock.return_value = 11.0
    assert adapter.step(_predict("mouse_right", "skill_5", "move_left"), **context) is True
    assert [c.args[0] for c in worker.call_args_list] == [
        "mouse_curve", "click", "press_key", "walk_pulse"
    ]
