from unittest.mock import Mock
import threading

import numpy as np
import pytest

from play_runtime import vision_session as session


def test_escape_shot_allowed_only_by_icon(monkeypatch):
    from play_runtime import skill_bar
    identify = Mock(return_value="Escape_Shot")
    monkeypatch.setattr(skill_bar, "identify", identify)
    session._verify_attacks(None, ["move_left", "mouse_right"], {"mouse_right": 6})
    identify.assert_called_once_with(None, 6)


def test_unpromoted_never_starts(tmp_path, monkeypatch):
    folder = tmp_path / "vision-policy"
    folder.mkdir()
    (folder / "candidate.pt").touch()
    bridge = Mock()
    bridge.model_ready.return_value = False
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    start = Mock()
    monkeypatch.setattr(session, "_play", start)
    args = tmp_path / "training", threading.Event(), Mock()
    assert "승인" in session.run(*args, preview=False)
    start.assert_not_called()
    session.run(*args, preview=True)
    start.assert_called_once()
    bridge.model_ready.assert_called_once_with(folder)


def test_prediction_mask_preserves_safety_frame():
    frame = np.ones((576, 960, 3), dtype=np.uint8)
    predictor = Mock()
    session._predict(predictor, frame)
    pixels = predictor.predict.call_args.args[0]
    assert not pixels[245:, :435].any()
    assert pixels[:245].all() and pixels[:, 435:].all() and frame.all()


@pytest.mark.parametrize("change", [{"gameHwnd": 8}, {"cropFallback": True},
                                    {"captureStart": 1}, {"emergencyStopped": True},
                                    {"ok": False}, {"nativeFatal": True}])
def test_capture_rejected(change, monkeypatch):
    monkeypatch.setattr(session.time, "monotonic", lambda: 2)
    shot = dict(ok=True, gameHwnd=7, cropFallback=False, captureStart=1.95)
    session._capture_ok(shot, 7, 1.9)
    with pytest.raises(session._Stop):
        session._capture_ok(shot | change, 7, 1.9)


def test_overlay_requires_current_process_and_recent_update(tmp_path, monkeypatch):
    path = tmp_path / "overlay.json"
    path.touch()
    now = path.stat().st_mtime
    monkeypatch.setattr(session.time, "time", lambda: now)
    read = Mock(return_value=dict(pid=7, running=True, ts=now))
    assert session._healthy(read, path, 7)
    assert not session._healthy(read, path, 8)
    read.return_value["ts"] -= 2
    assert not session._healthy(read, path, 7)

_CONFIG = """[GENERAL]
user_input_mode=wasd
last_selected_KBM_input_mode=wasd
[WASD_ACTION_KEYS]
move_up=87
move_left=65
move_down=83
move_right=68
use_bound_skill1=1
use_bound_skill3=2
use_bound_skill5=81
use_dodge_roll=32
"""


@pytest.mark.parametrize("name", ["inventory", "character", "weapon_swap", "logout", "chat"])
@pytest.mark.parametrize("code", [87, 1, 2, 81, 32])
def test_active_conflicts(name, code):
    bindings, slots = session._play_bindings(_CONFIG)
    assert bindings[1] == "mouse_left"
    assert code in bindings and slots == {"mouse_right": 3, "skill_5": 5}
    with pytest.raises(session._Stop):
        session._play_bindings(_CONFIG + f"{name}={code}\n")


def test_remapped_move():
    with pytest.raises(session._Stop):
        session._play_bindings(_CONFIG.replace("move_up=87", "move_up=69"))


def test_preview_keeps_left():
    predictor = Mock()
    predictor.predict.return_value = {"keys": ["mouse_left"]}
    assert session._predict(predictor, np.zeros((576, 960, 3)))["keys"] == ["mouse_left"]


@pytest.mark.parametrize("role", ["buff", "travel", "retreat", None])
def test_non_attack_slot_stops(monkeypatch, role):
    from play_runtime import skill_bar
    monkeypatch.setattr(skill_bar, "identify", lambda frame, slot: "icon")
    monkeypatch.setattr(skill_bar, "catalog", lambda: ([], {"icon": ("label", role)}))
    with pytest.raises(session._Stop):
        session._verify_attacks(None, ["mouse_right"], {"mouse_right": 3})

def test_contextual_bindings():
    config = _CONFIG + "detonate_mines=68 2\nuse_bound_skill9=81 2\nclose_panels=32\n"
    assert session._play_bindings(config) == session._play_bindings(_CONFIG)
    for extra in ("inventory=32", "inventory=68", "inventory=81"):
        with pytest.raises(session._Stop):
            session._play_bindings(config + extra)


@pytest.mark.parametrize("held", [1, 2, 4, 5, 6, 16, 17, 18, 91, 92, *range(160, 166)])
def test_held_input_blocks_dispatch(monkeypatch, held):
    monkeypatch.setattr(session.demo, "_down", lambda vk: vk == held)
    with pytest.raises(session._Stop):
        session._hands_off()


@pytest.mark.parametrize("danger", ["forbidden", "waypoint_mask", "ground_label_at",
                                    "waypoint_destination", "missing"])
def test_interaction_veto(danger):
    frame = np.zeros((576, 960, 3), np.uint8)
    bot = Mock()
    zones = bot.build_interaction_zones_bgr.return_value
    zones.forbidden = frame[:, :, 0]
    zones.waypoint_mask = frame[:, :, 1]
    bot.ground_label_at.return_value = bot.waypoint_destination.return_value = False
    session._clear_aim(bot, frame, (480, 200))
    if danger == "missing":
        zones.forbidden = np.zeros((1, 1), np.uint8)
    elif danger in ("forbidden", "waypoint_mask"):
        getattr(zones, danger)[205, 485] = 1
    else:
        getattr(bot, danger).return_value = True
    with pytest.raises(session._Stop):
        session._clear_aim(bot, frame, (480, 200))


def test_consecutive_right_aim():
    assert not session._confirmed(None, (480, 200))
    assert not session._confirmed((480, 200), (520, 200))
    assert session._confirmed((480, 200), (485, 200))


@pytest.mark.parametrize("result", [{"ok": False}, RuntimeError(), {"ok": True, "error": "failed"}])
def test_worker_failure_latches_stop(monkeypatch, result):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    lost = threading.Event()
    call = Mock(side_effect=[result])
    with pytest.raises(Exception):
        session._dispatch(call, lost, "mouse_curve", {})
    assert lost.is_set()


@pytest.mark.parametrize("raw", ["use_bound_skill2=1", "use_bound_skill1=1 2", "interact=1"])
def test_unverified_left(raw):
    assert 1 not in session._play_bindings(_CONFIG.replace("use_bound_skill1=1", raw))[0]


def test_button_confirmation_and_release():
    gate = session._ClickGate()
    aim = (480, 200)
    assert not gate.accept("mouse_right", aim)
    assert not gate.accept("mouse_left", aim)
    assert not gate.accept("mouse_left", (520, 200))
    assert gate.accept("mouse_left", (521, 200))
    gate.reset_pair()
    assert not gate.accept("mouse_left", aim)
    assert not gate.accept("mouse_left", aim)
    assert gate.accept(None, aim)
    assert not gate.accept("mouse_left", aim)
    assert gate.accept("mouse_left", aim)


def test_left_dispatch_requires_cursor(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    call = Mock(return_value={"ok": True})
    params = dict(button="left", x=480, y=200, aimed=True, holdMs=40)
    monkeypatch.setattr(session, "_cursor_position", Mock(side_effect=[(480, 200), (500, 200)]))
    session._dispatch(call, threading.Event(), "click", params)
    with pytest.raises(session._Stop):
        session._dispatch(call, threading.Event(), "click", params)
    call.assert_called_once_with("click", params)


def test_malformed_click_dispatch(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    call = Mock()
    for params in ({}, {"button": "left"}):
        with pytest.raises(session._Stop):
            session._dispatch(call, threading.Event(), "click", params)
    call.assert_not_called()


@pytest.mark.parametrize("button", ["mouse_left", "mouse_right"])
@pytest.mark.parametrize("blocked_at", [0, 1])
def test_fresh_veto_before_cursor_and_click(monkeypatch, blocked_at, button):
    from play_runtime.vision_actions import VisionActions
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    frames = [np.zeros((576, 960, 3), np.uint8) for _ in range(2)]
    frames[blocked_at][200, 480, 0] = 255
    bot = Mock()
    bot.ground_label_at.return_value = bot.waypoint_destination.return_value = False
    bot.build_interaction_zones_bgr.side_effect = [
        Mock(forbidden=f[:, :, 0], waypoint_mask=f[:, :, 1]) for f in frames]
    fresh = iter(frames)

    def allow():
        session._clear_aim(bot, next(fresh), (480, 200))
        return True

    worker = Mock(return_value={"ok": True})
    prediction = dict(keys=[button], confidence=.95, cursor=(.5, 200/576))
    assert not VisionActions().step(prediction, shot=dict(client=(0, 0, 960, 576)),
                                    frame=frames[0], bindings=session._play_bindings(_CONFIG)[0],
                                    allow=allow, worker=worker)
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve"][:blocked_at]
    assert bot.build_interaction_zones_bgr.call_count == blocked_at + 1
