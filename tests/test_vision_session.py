from unittest.mock import Mock
import threading

import numpy as np
import pytest

from play_runtime import vision_session as session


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


def test_interaction_veto():
    frame = np.zeros((576, 960, 3), np.uint8)
    bot = Mock()
    session._clear_aim(bot, frame, (480, 200))
    session._clear_aim(bot, frame, (750, 200))
    with pytest.raises(session._Stop) as exc:
        session._clear_aim(bot, frame, (5, 200))
    assert exc.value.code == "aim_out_of_bounds"
    inv_frame = frame.copy()
    inv_frame[40:56, 740:860:2] = (30, 175, 225)
    inv_frame[40:56, 741:860:2] = (20, 95, 130)
    inv_frame[42:54, 935:948:2] = (30, 150, 210)
    with pytest.raises(session._Stop) as exc_inv:
        session._clear_aim(bot, inv_frame, (750, 240))
    assert exc_inv.value.code == "equipped_danger_zone_blocked"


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


def test_malformed_click_dispatch(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    call = Mock()
    for params in ({}, {"button": "left"}):
        with pytest.raises(session._Stop):
            session._dispatch(call, threading.Event(), "click", params)
    call.assert_not_called()


def test_default_run_still_blocks_below_threshold_practice_candidate(tmp_path, monkeypatch):
    folder = tmp_path / "vision-policy"
    folder.mkdir()
    (folder / "candidate.pt").write_bytes(b"candidate")
    (folder / "metrics.json").write_text("{}")
    bridge = Mock()
    bridge.model_ready.return_value = False
    bridge.practice_ready.return_value = True
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    start = Mock()
    monkeypatch.setattr(session, "_play", start)
    args = tmp_path / "training", threading.Event(), Mock()

    assert "승인" in session.run(*args, preview=False)
    start.assert_not_called()
    bridge.practice_ready.assert_not_called()

    result = session.run(*args, preview=False, practice=True)
    assert "연습" in result or "중지" in result
    start.assert_called_once()
    assert start.call_args.kwargs.get("practice") is True
    bridge.practice_ready.assert_called_once_with(folder)


def test_practice_run_rejects_invalid_qualified_preview_or_changed_files(tmp_path, monkeypatch):
    folder = tmp_path / "vision-policy"
    folder.mkdir()
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(b"candidate")
    metrics.write_text("{}")
    bridge = Mock()
    bridge.model_ready.return_value = False
    bridge.practice_ready.return_value = False
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    start = Mock()
    monkeypatch.setattr(session, "_play", start)
    args = tmp_path / "training", threading.Event(), Mock()

    assert "유효한" in session.run(*args, preview=False, practice=True)
    start.assert_not_called()

    bridge.practice_ready.return_value = Mock()
    assert "유효한" in session.run(*args, preview=False, practice=True)
    start.assert_not_called()

    bridge.model_ready.return_value = True
    bridge.practice_ready.return_value = True
    assert "일반" in session.run(*args, preview=False, practice=True)
    start.assert_not_called()

    bridge.model_ready.return_value = False
    assert "동시" in session.run(*args, preview=True, practice=True)
    start.assert_not_called()

    assert "모드" in session.run(*args, preview=False, practice=1)
    start.assert_not_called()

    snapshot = session._file_snapshot((candidate, metrics))
    candidate.write_bytes(b"swapped")
    assert "변경" in session.run(*args, preview=False, practice=True, expected_files=snapshot)
    start.assert_not_called()

    same = session._file_snapshot((candidate, metrics))
    session.run(*args, preview=False, practice=True, expected_files=same)
    start.assert_called_once()
