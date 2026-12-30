import inspect
import numpy as np

from play_runtime import vision_session as session
from play_runtime.vision_actions import VisionActions
from play_runtime.vision_score_scene import Option


def test_v11512_sent_command_labels_maps_right_click_and_all_actions():
    bindings = {1: "mouse_left", 2: "mouse_right", 5: "skill_2", 32: "dodge", 65: "move_left", 82: "skill_6"}
    choice_right = Option("play", ("mouse_right",), (480, 240), duration=0.58)
    assert session._sent_command_labels(
        "click", {"x": 480, "y": 240, "button": "right", "holdMs": 40, "aimed": True}, choice_right, bindings
    ) == ["mouse_right"]
    assert session._sent_command_labels(
        "click", {"x": 480, "y": 240, "button": "left", "holdMs": 40, "aimed": True}, Option("click", point=(480, 240)), bindings
    ) == ["mouse_left"]
    assert session._sent_command_labels(
        "click", {"x": 480, "y": 240, "button": "x1", "holdMs": 45, "aimed": True}, Option("play", ("skill_2",), (480, 240)), bindings
    ) == ["skill_2"]
    assert session._sent_command_labels(
        "press_key", {"keys": "R", "holdMs": 45}, Option("play", ("skill_6",), (480, 240)), bindings
    ) == ["skill_6"]
    assert session._sent_command_labels(
        "press_key", {"keys": "Space", "dodge": True, "holdMs": 45}, Option("play", ("dodge",), (480, 240)), bindings
    ) == ["dodge"]
    assert session._sent_command_labels(
        "vision_hold", {"direction": "left", "attack": "right"}, Option("play", ("move_left", "mouse_right")), bindings
    ) == ["move_left", "mouse_right"]
    assert session._sent_command_labels(
        "vision_hold", {"direction": "", "attack": "channel:R"}, Option("play", ("skill_6",), (480, 240)), bindings
    ) == ["skill_6"]
    assert session._sent_command_labels(
        "game_panel", {"panel": "market"}, Option("panel", label="open_market"), bindings
    ) == ["open_market"]
    assert session._sent_command_labels(
        "market_text", {"text": "경로석"}, Option("market_text", label="waystone_search"), bindings
    ) == ["waystone_search"]
    assert session._sent_command_labels(
        "click", {"x": 480, "y": 240, "button": "x1", "holdMs": 45, "aimed": True}, Option("play", ("skill_2",), (480, 240)), {5: ""}
    ) == ["skill_2"]
    assert session._sent_command_labels(
        "click", {"x": 480, "y": 240, "button": "right", "holdMs": 40, "aimed": True}, Option("play", ("skill_3",), (480, 240)), {2: "skill_3"}
    ) == ["skill_3"]
    assert session._sent_command_labels(
        "mouse_curve", {"x": 480, "y": 240, "duration": 55}, choice_right, bindings
    ) == []


def test_v11512_oneshot_mouse_right_and_move_combo_match_sent_labels():
    frame = np.zeros((576, 960, 3), np.uint8)
    shot = {"client": (0, 0, 960, 576)}
    bindings = {2: "mouse_right", 87: "move_up"}
    for keys, expected_sent in (
        (("mouse_right",), ["mouse_right"]),
        (("move_up", "mouse_right"), ["mouse_right", "move_up"]),
    ):
        choice = Option("play", keys, (640, 288), duration=0.58)
        prediction = {"keys": list(keys), "confidence": 0.9, "cursor": [640 / 960, 288 / 576]}
        actions = VisionActions()
        sent = []

        def worker(command, params, _choice=choice, _sent=sent):
            labels = session._sent_command_labels(command, params, _choice, bindings)
            if command != "mouse_curve":
                _sent.extend(labels)
            if command == "vision_hold":
                return {
                    "ok": True,
                    "direction": params["direction"],
                    "attack": params["attack"],
                    "seq": params["seq"],
                }
            return {"ok": True, "button": params.get("button", "")}

        ok = actions.step_sustained(
            prediction,
            shot=shot,
            frame=frame,
            bindings=bindings,
            sampled=choice,
            allow=lambda: True,
            worker=worker,
            role_by_key={"mouse_right": "unknown"},
        )
        assert ok is True
        assert set(sent) == set(choice.keys)
        assert sent == expected_sent


def test_v11512_vision_session_send_uses_sent_command_labels():
    src = inspect.getsource(session._play)
    assert "_sent_command_labels(" in src
