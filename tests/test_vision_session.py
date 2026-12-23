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


def test_practice_play_keeps_guard_feedback_veto_and_stop(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from types import SimpleNamespace
    import sys

    folder = tmp_path / "vision-policy"
    folder.mkdir()
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(b"candidate")
    metrics.write_text("{}")
    files = (candidate, metrics)
    baseline = session.demo._flags(files)

    config = tmp_path / "config.ini"
    config.write_text(_CONFIG, encoding="utf-8")
    cancel = threading.Event()
    statuses = []

    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    fake_shot = dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=10.0, frameId=1)

    clock = [10.02]

    class FakeFrames:
        def __init__(self, fg, counter):
            self.calls = 0

        def start(self):
            pass

        def read(self, timeout=.3, after=None):
            self.calls += 1
            if self.calls == 1:
                return dict(fake_shot, captureStart=10.0), fake_frame
            clock[0] = 10.07
            return dict(fake_shot, captureStart=10.06), fake_frame

        def close(self):
            pass

    feedback_inst = Mock()
    panel_veto = Mock(return_value=False)
    actions_inst = Mock()

    def on_feedback(*args):
        if feedback_inst.offer.call_count >= 2:
            cancel.set()

    feedback_inst.offer.side_effect = on_feedback

    def step_action(prediction, *, shot, frame, bindings, allow, worker):
        assert allow() is True
        worker("press_key", {"key": "Q"})
        return True

    actions_inst.step.side_effect = step_action

    worker_proc = Mock()
    worker_proc.pid = 999
    worker_proc.poll.return_value = None
    overlay_proc = Mock()
    overlay_proc.pid = 998
    overlay_proc.poll.return_value = None

    class FakeSession:
        def __init__(self, q):
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.worker = worker_proc
            self.children = []

        def watch_escape(self):
            pass

        def start_worker(self, hwnd, pid):
            return True

        def spawn(self, cmd):
            return overlay_proc

        def stop(self, reason=""):
            pass

        def close_children(self):
            pass

    overlay_hb = tmp_path / "overlay_hb.json"
    overlay_hb.touch()
    status_file = tmp_path / "status.json"
    status_file.touch()
    stream_file = tmp_path / "stream.json"
    stream_file.touch()
    worker_file = tmp_path / "worker.json"
    worker_file.touch()

    now = max(p.stat().st_mtime for p in (overlay_hb, status_file, stream_file)) + 0.01
    bot_mock = SimpleNamespace(
        STOP_FLAG=tmp_path / "stop.flag",
        OVERLAY_STOP_FLAG=tmp_path / "ostop.flag",
        STREAM_STOP_FLAG=tmp_path / "sstop.flag",
        PAUSE_FLAG=tmp_path / "pause.flag",
        STATUS_FILE=status_file,
        STREAM_STATUS_FILE=stream_file,
        WORKER_FILE=worker_file,
        OVERLAY_HEARTBEAT_FILE=overlay_hb,
        call_worker=Mock(return_value={"ok": True, "pid": 999, "emergencyStopped": False,
                                       "userInputSeq": 0, "userMouseTouchSeq": 0}),
        write_json_safe=Mock(return_value=True),
        build_interaction_zones_bgr=Mock(return_value=SimpleNamespace(
            forbidden=np.zeros((576, 960), np.uint8),
            waypoint_mask=np.zeros((576, 960), np.uint8))),
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
    )

    def fake_read(path):
        if path == worker_file:
            return {"pid": 999}
        if path == overlay_hb:
            return {"pid": 998, "running": True, "ts": now}
        if path in (status_file, stream_file):
            return {"pid": session.os.getpid(), "running": True, "ts": now,
                    "updatedAt": now, "frameId": 1, "mode": "vision"}
        return {}

    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        game_target=Mock(return_value=(77, 123)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
    )
    from play_runtime import skill_bar
    identify_mock = Mock(return_value="Ice_Shot")
    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "movement_bindings",
                        Mock(return_value=("wasd", dict(up="W", left="A", down="S", right="D"))))
    monkeypatch.setattr(skill_bar, "identify", identify_mock)
    monkeypatch.setattr(skill_bar, "catalog",
                        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})))
    predictor = Mock()
    predictor.predict.return_value = {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.6}
    bridge = SimpleNamespace(Predictor=Mock(return_value=predictor))

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", lambda target: target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (fake_frame, None))
    monkeypatch.setattr(session.demo, "_check_screen", Mock())
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    import play_runtime

    live_trainer_inst = Mock()
    live_trainer_cls = Mock(return_value=live_trainer_inst)

    for name, module in (
        ("controller", controller_mock),
        ("poe2_local_reflex_bot", bot_mock),
        ("vision_actions", SimpleNamespace(
            VisionActions=Mock(return_value=actions_inst),
            _point=Mock(return_value={"x": 480, "y": 230}),
            _plan=Mock(return_value=True),
        )),
        ("vision_feedback", SimpleNamespace(
            Feedback=Mock(return_value=feedback_inst),
            executed=Mock(return_value=["skill_5"]),
        )),
        ("legacy_safety", SimpleNamespace(
            load_veto=Mock(return_value=panel_veto),
        )),
        ("vision_live_training", SimpleNamespace(
            LiveTrainer=live_trainer_cls,
        )),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    with ExitStack() as stack:
        session._play(stack, tmp_path / "training", cancel, statuses.append,
                      False, bridge, files, baseline, practice=True)

    assert any(s.startswith("연습 AI") for s in statuses)
    panel_veto.assert_called_once()
    bot_mock.build_interaction_zones_bgr.assert_called_once()
    identify_mock.assert_called_once()
    assert feedback_inst.offer.call_count == 2
    feedback_inst.close.assert_called_once()
    actions_inst.release.assert_called_once()
    live_trainer_cls.assert_called_once_with(tmp_path / "training", cancel)
    live_trainer_inst.finish.assert_called_once_with()
