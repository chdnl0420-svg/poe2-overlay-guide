from unittest.mock import patch

from play_runtime import skill_bar
from play_runtime.legacy_feedback import acknowledged
from play_runtime.vision_feedback import right_slot
from play_runtime.vision_judge import _category


def test_legacy_right_click_needs_receipt_and_escape_icon():
    params = dict(button="right", x=100, y=200)
    reply = dict(ok=True, rightDownMs=123, button="right")
    actions = acknowledged("click", params, reply, {})
    assert actions == ["mouse_right"]
    row = dict(actions=actions, right_slot=5, segment=0, t=1, cursor=None)
    frame = object()
    with patch.object(skill_bar, "identify", return_value="Escape_Shot") as identify:
        assert _category(row, frame) == "escape_shot"
        identify.assert_called_once_with(frame, 5)
        identify.return_value = None
        assert _category(row, frame) == "attack"
    reply["button"] = "left"
    assert not acknowledged("click", params, reply, {})


def test_strafe_requires_matching_hold():
    params = dict(direction="left", iceEpoch=4)
    reply = dict(ok=True, keys="A", iceHeld=True, iceEpoch=4)
    assert acknowledged("walk_pulse", params, reply, {65: "move_left"}) == [
        "move_left", "mouse_right"]
    reply["iceEpoch"] = 5
    assert not acknowledged("walk_pulse", params, reply, {65: "move_left"})


def test_escape_receipt_preserves_remapped_slot():
    params = dict(keys="F4")
    reply = dict(ok=True, keys="F4")
    assert acknowledged("press_key", params, reply, {115: "skill_6"}) == ["skill_6"]
    assert not acknowledged("press_key", params, reply, {115: "move_up"})
    with patch.object(skill_bar, "CONFIG") as config:
        config.read_text.return_value = "[ACTION_KEYS]\nuse_bound_skill7=2"
        assert right_slot() == 7
