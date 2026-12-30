import hashlib
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from play_runtime import vision_actions
from play_runtime import vision_session as session


_WASD_CONFIG = (
    "[GENERAL]\n"
    "user_input_mode=wasd\n"
    "last_selected_KBM_input_mode=wasd\n"
    "[WASD_ACTION_KEYS]\n"
    "move_up=87\n"
    "move_left=65\n"
    "move_down=83\n"
    "move_right=68\n"
    "use_bound_skill1=1\n"
    "use_bound_skill3=2\n"
    "use_bound_skill5=81\n"
    "use_dodge_roll=32\n"
)


def _make_model_dir(base, content=b"approved-model", *, promoted=True):
    folder = base / "vision-policy"
    folder.mkdir(exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(content)
    data = dict(
        promoted=promoted,
        sha256=hashlib.sha256(content).hexdigest(),
        train_sessions=["s1"],
        validation_sessions=["s2"],
        validation_frames=120,
        active_frames=100 if promoted else 50,
        mouse_frames=30 if promoted else 10,
        attacks=30 if promoted else 8,
        dodges=10 if promoted else 2,
        active_accuracy=0.9 if promoted else 0.55,
        baseline=0.5 if promoted else 0.4,
        attack_precision=0.9 if promoted else 0.5,
        attack_recall=0.9 if promoted else 0.4,
        dodge_recall=0.8 if promoted else 0.2,
        cursor_error=0.1 if promoted else 0.25,
        center_error=0.3,
    )
    metrics.write_text(json.dumps(data), encoding="utf-8")
    return folder, candidate, metrics


def _build_env(
    tmp_path,
    monkeypatch,
    *,
    practice=False,
    use_real_actions=False,
    clock_step=0.05,
):
    import play_runtime
    from play_runtime import skill_bar

    folder, candidate, metrics = _make_model_dir(tmp_path, promoted=not practice)
    root = tmp_path / "training"
    root.mkdir(exist_ok=True)
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    clock = [100.0]
    wall = [1_700_000_000.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    events = []
    active_workers = []
    max_live_workers = [0]
    worker_starts = [0]
    overlay_spawns = [0]
    source_starts = [0]
    feedback_inits = [0]
    live_trainer_inits = [0]
    predictor_inits = [0]
    predictor_resets = [0]

    state = SimpleNamespace(
        fg_game=(77, 123, 1.0),
        target_ok=True,
        down_keys=set(),
        check_screen_fn=lambda bot, frame: None,
        panel_veto_fn=lambda screen: False,
        read_frame_fn=None,
        predict_fn=None,
        write_json_fn=None,
        call_worker_fn=None,
        start_worker_fn=None,
        overlay_healthy_fn=lambda: True,
        overlay_poll_fn=lambda: None,
        worker_poll_fn=lambda: None,
        user_seq=[0, 0],
        emergency_stopped=False,
        forbidden_mask_fn=lambda frame: np.zeros((576, 960), np.uint8),
        ground_label_fn=lambda frame, pt: False,
        identify_fn=lambda frame, slot: "Ice_Shot",
        model_ready_fn=lambda d: not practice,
        practice_ready_fn=lambda d: practice,
        client_rect=(0, 0, 960, 576),
    )

    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    frame_seq = [0]

    def default_read_frame(after):
        frame_seq[0] += 1
        t = clock[0]
        if after is not None and t <= after:
            t = after + 0.01
            clock[0] = t + 0.005
        return (
            dict(
                ok=True,
                gameHwnd=77,
                cropFallback=False,
                captureStart=t,
                frameId=frame_seq[0],
            ),
            fake_frame,
        )

    class FakeFrames:
        def __init__(self, fg, counter, *, native=False):
            self.closed = False

        def start(self):
            source_starts[0] += 1
            events.append("frames_start")

        def read(self, timeout=0.3, after=None):
            fn = state.read_frame_fn or default_read_frame
            return fn(after)

        def close(self):
            self.closed = True
            events.append("frames_close")

    overlay_hb = tmp_path / "overlay_hb.json"
    overlay_hb.touch()
    status_file = tmp_path / "status.json"
    status_file.touch()
    stream_file = tmp_path / "stream.json"
    stream_file.touch()
    worker_file = tmp_path / "worker.json"
    worker_file.touch()

    os.utime(overlay_hb, (wall[0], wall[0]))
    os.utime(status_file, (wall[0], wall[0]))
    os.utime(stream_file, (wall[0], wall[0]))

    current_worker_pid = [0]
    current_overlay_pid = [0]
    written_files = {status_file: {}, stream_file: {}}

    class FakeProc:
        def __init__(self, pid, kind):
            self.pid = pid
            self.kind = kind
            self._exited = None

        def poll(self):
            if self._exited is not None:
                return self._exited
            return state.worker_poll_fn() if self.kind == "worker" else state.overlay_poll_fn()

        def wait(self, timeout=None):
            self._exited = 0
            return 0

        def terminate(self):
            self._exited = 1

    class FakeSession:
        def __init__(self, q):
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.worker = None
            self.children = []
            self.exit_reason = None

        def watch_escape(self):
            pass

        def start_worker(self, hwnd, pid):
            worker_starts[0] += 1
            events.append("start_worker")
            if state.start_worker_fn is not None:
                ok = state.start_worker_fn(worker_starts[0])
                if not ok:
                    return False
            wpid = 9000 + worker_starts[0]
            proc = FakeProc(wpid, "worker")
            self.worker = proc
            current_worker_pid[0] = wpid
            active_workers.append(proc)
            live = sum(1 for p in active_workers if p.poll() is None)
            max_live_workers[0] = max(max_live_workers[0], live)
            return True

        def spawn(self, cmd):
            overlay_spawns[0] += 1
            events.append("spawn_overlay")
            opid = 8000 + overlay_spawns[0]
            proc = FakeProc(opid, "overlay")
            current_overlay_pid[0] = opid
            return proc

        def stop(self, reason=""):
            self.exit_reason = reason
            self.cancelled.set()
            self.stop_event.set()
            if self.worker is not None:
                self.worker._exited = 0
            events.append(f"session_stop:{reason}")

        def close_children(self):
            for c in self.children:
                c._exited = 0
            self.children.clear()
            events.append("close_children")

    def fake_write_json(path, data):
        if state.write_json_fn is not None:
            res = state.write_json_fn(path, data)
            if res is False:
                return False
        payload = dict(data)
        if path == status_file:
            payload["updatedAt"] = wall[0]
        written_files[path] = payload
        path.touch()
        os.utime(path, (wall[0], wall[0]))
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action == "shutdown":
            for p in active_workers:
                if p.pid == current_worker_pid[0]:
                    p._exited = 0
            return {"ok": True}
        if state.call_worker_fn is not None:
            custom = state.call_worker_fn(action, params)
            if custom is not None:
                if action != "status" and custom.get("ok") is True:
                    dispatched.append((action, params))
                return custom
        if action != "status":
            dispatched.append((action, params))
        res = {
            "ok": True,
            "pid": current_worker_pid[0],
            "emergencyStopped": state.emergency_stopped,
            "userInputSeq": state.user_seq[0],
            "userMouseTouchSeq": state.user_seq[1],
        }
        if action == "vision_hold" and isinstance(params, dict):
            res.update(direction=params["direction"], attack=params["attack"], seq=params["seq"])
        return res

    bot_mock = SimpleNamespace(
        STOP_FLAG=tmp_path / "reflex_stop.flag",
        OVERLAY_STOP_FLAG=tmp_path / "debug_overlay_stop.flag",
        STREAM_STOP_FLAG=tmp_path / "continuous_stream_stop.flag",
        PAUSE_FLAG=tmp_path / "reflex_pause.flag",
        STATUS_FILE=status_file,
        STREAM_STATUS_FILE=stream_file,
        WORKER_FILE=worker_file,
        OVERLAY_HEARTBEAT_FILE=overlay_hb,
        call_worker=Mock(side_effect=fake_call_worker),
        write_json_safe=Mock(side_effect=fake_write_json),
        build_interaction_zones_bgr=Mock(
            side_effect=lambda frame: SimpleNamespace(
                forbidden=state.forbidden_mask_fn(frame),
                waypoint_mask=np.zeros((576, 960), np.uint8),
            )
        ),
        ground_label_at=Mock(side_effect=lambda frame, pt: state.ground_label_fn(frame, pt)),
        waypoint_destination=Mock(return_value=False),
        estimate_hp_mp_ratio_bgr=Mock(return_value=(1.0, 1.0)),
        flat_drop_plates=Mock(return_value=()),
        _banner_visible=Mock(return_value=False),
        count_tab_overlay_wall_pixels_bgr=Mock(return_value=0),
    )

    def fake_read(path):
        if path == worker_file:
            if current_worker_pid[0] and any(
                p.pid == current_worker_pid[0] and p.poll() is None for p in active_workers
            ):
                return {"pid": current_worker_pid[0]}
            return {}
        if path == overlay_hb:
            if state.overlay_healthy_fn():
                return {"pid": current_overlay_pid[0] or os.getpid(), "running": True, "ts": wall[0]}
            return {}
        if path in written_files:
            return dict(written_files[path])
        return {}

    focus_restore = Mock(return_value=True)
    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        current_zone_name="Clearfell",
        game_target=Mock(return_value=(77, 123)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
        FocusRecovery=SimpleNamespace(restore=focus_restore),
    )

    feedback_inst = Mock()
    feedback_inst.epoch = 0

    def make_feedback(*args, **kwargs):
        feedback_inits[0] += 1
        return feedback_inst

    live_trainer_inst = Mock()

    def make_live_trainer(*args, **kwargs):
        live_trainer_inits[0] += 1
        return live_trainer_inst

    real_actions = vision_actions.VisionActions()
    release_spy = Mock(wraps=real_actions.release)
    real_actions.release = release_spy

    mock_actions = Mock()
    mock_actions.release = Mock(return_value=True)
    mock_actions.holding = False
    mock_actions.last_hold_was_keep = False
    mock_actions.last_drop_reason = ""

    def mock_step(prediction, *, shot, frame, bindings, allow, worker, **kwargs):
        if allow() is not True:
            return False
        worker("press_key", {"keys": "Q", "holdMs": 45})
        return True

    mock_actions.step.side_effect = mock_step
    mock_actions.step_sustained.side_effect = mock_step
    actions_obj = real_actions if use_real_actions else mock_actions

    class FakePredictor:
        def __init__(self, d):
            predictor_inits[0] += 1

        def reset(self):
            predictor_resets[0] += 1
            events.append("predictor_reset")

        def predict(self, frame):
            if state.predict_fn is not None:
                return state.predict_fn(frame)
            return {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.92}

        def encode(self, frame):
            if state.predict_fn is not None:
                state.predict_fn(frame)
            return [0.05] * 96

        def close(self):
            events.append("predictor_close")

    bridge = SimpleNamespace(
        Predictor=FakePredictor,
        model_ready=Mock(side_effect=lambda d: state.model_ready_fn(d)),
        practice_ready=Mock(side_effect=lambda d: state.practice_ready_fn(d)),
    )

    def advance_wait(delay=0.0):
        clock[0] += max(clock_step, min(delay or 0.0, clock_step))
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", advance_wait)

    def fake_down(vk):
        return vk in state.down_keys

    def fake_guard(*, defer_ctrl=False):
        if any(fake_down(k) for k in (27, 13, 191, 18, 91, 92)):
            raise session.demo._End("menu_or_edit")
        if fake_down(17) and not defer_ctrl:
            raise session.demo._End("menu_or_edit")
        return False

    from test_vision_liveness_session import _FakeWin32Probe

    monkeypatch.setattr(session, "_resolve_client_log_path", lambda **kwargs: tmp_path / "mock.log")
    monkeypatch.setattr(session, "_default_liveness_probe", lambda: _FakeWin32Probe())
    monkeypatch.setattr(session, "_process_create_time", lambda pid: 1.0)
    monkeypatch.setattr(session.demo, "_verify", Mock())
    windll_mock = Mock()
    windll_mock.kernel32.GetTickCount.return_value = 10000
    windll_mock.user32.GetLastInputInfo.return_value = 0
    monkeypatch.setattr(session.ctypes, "windll", windll_mock)
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: wall[0])
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.demo, "_guard", fake_guard)
    monkeypatch.setattr(session.demo, "_down", fake_down)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: state.fg_game)
    monkeypatch.setattr(session.demo, "_target", lambda t: t if state.target_ok else None)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: state.client_rect)
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (fake_frame, None))
    monkeypatch.setattr(session.demo, "client_view", lambda shot, img, rect: img)
    monkeypatch.setattr(session.demo, "_check_screen", lambda bot, frame: state.check_screen_fn(bot, frame))
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)
    import ui_header_detector
    from play_runtime import vision_score_scene
    monkeypatch.setattr(
        ui_header_detector,
        "detect_ui_headers",
        lambda *a, **kw: SimpleNamespace(visible_panels=set(), chat_open=False, pause_menu_open=False),
    )
    monkeypatch.setattr(ui_header_detector, "flat_drop_plates", lambda *a, **kw: ())
    monkeypatch.setattr(vision_score_scene.Reader, "read_text", lambda *a, **kw: [])
    monkeypatch.setattr(session, "_score_frame_safety", lambda *a, **kw: "")
    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", Mock(side_effect=lambda f, s: state.identify_fn(f, s)))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary"), "Buff_Skill": ("버프", "buff")})),
    )

    for name, module in (
        ("controller", controller_mock),
        ("vision_io_core", bot_mock),
        (
            "vision_actions",
            SimpleNamespace(
                VisionActions=Mock(return_value=actions_obj),
                _point=vision_actions._point,
                _plan=vision_actions._plan,
            ),
        ),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=make_feedback,
                executed=Mock(return_value=["skill_5"]),
            ),
        ),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=lambda s: state.panel_veto_fn(s)))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=make_live_trainer)),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    return SimpleNamespace(
        root=root,
        folder=folder,
        candidate=candidate,
        metrics=metrics,
        config=config,
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        events=events,
        clock=clock,
        wall=wall,
        state=state,
        activate=focus_restore,
        focus_restore=focus_restore,
        bot=bot_mock,
        controller=controller_mock,
        actions=actions_obj,
        release_spy=release_spy if use_real_actions else mock_actions.release,
        max_live_workers=max_live_workers,
        worker_starts=worker_starts,
        overlay_spawns=overlay_spawns,
        source_starts=source_starts,
        feedback_inits=feedback_inits,
        live_trainer_inits=live_trainer_inits,
        predictor_inits=predictor_inits,
        predictor_resets=predictor_resets,
        status_path=root / "vision_session_status.json",
    )


def test_healthy_tolerates_tiny_windows_mtime_ahead_skew(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    path.touch()
    mtime = path.stat().st_mtime
    monkeypatch.setattr(session.time, "time", lambda: mtime - 0.015)
    read = Mock(return_value=dict(pid=7, running=True, updatedAt=mtime - 0.015))
    assert session._healthy(read, path, 7, "updatedAt") is True

    monkeypatch.setattr(session.time, "time", lambda: mtime - 0.5)
    assert session._healthy(read, path, 7, "updatedAt") is False


def test_transient_status_write_lock_recovers_without_generic_guard(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    stream_attempts = [0]

    def flaky_write(path, data):
        if path == h.bot.STREAM_STATUS_FILE:
            stream_attempts[0] += 1
            if stream_attempts[0] <= 2:
                return False
        return True

    h.state.write_json_fn = flaky_write

    def stop_after_first(action, params):
        if action != "status":
            h.cancel.set()
        return None

    h.state.call_worker_fn = stop_after_first

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["total"] == 1
    assert diag["reason_code"] == "cancelled"
    assert diag.get("last_reason_code") != "guard"


def test_actual_guard_path_vetoes_bad_aim_and_cooldown_not_fatal(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False, use_real_actions=True)
    calls = [0]

    def veto_first_aim(bot, frame, point):
        calls[0] += 1
        if calls[0] == 1:
            return False, "equipped_danger_zone_blocked"
        return True, ""

    monkeypatch.setattr(session, "_score_aim_safe", veto_first_aim)
    frame_tick = [0]

    def moving_read(after):
        frame_tick[0] += 1
        t = h.clock[0]
        if after is not None and t <= after:
            t = after + 0.25
            h.clock[0] = t + 0.05
        f = np.zeros((576, 960, 3), dtype=np.uint8)
        f[130:430, 320:700] = (30 + (frame_tick[0] * 37) % 180, 90, 120)
        return dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=t, frameId=frame_tick[0]), f

    h.state.read_frame_fn = moving_read
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))

    def predict_stop(frame):
        if len(h.dispatched) >= 2 and calls[0] >= 1:
            h.cancel.set()
        return {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}

    h.state.predict_fn = predict_stop

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert len(h.dispatched) >= 2
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "cancelled"
    assert diag["inputs"]["total"] >= 1
    assert diag["inputs"]["drops"].get("equipped_danger_zone_blocked", 0) >= 1
    assert "guard" not in diag["vetoes"]


def test_worker_cooldown_response_is_not_fatal_and_does_not_latch_lost(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    lost = threading.Event()
    for reply in (
        {"ok": False, "error": "COOLDOWN"},
        {"ok": False, "cooldown": True},
        {"ok": True, "skipped": "cooldown"},
    ):
        call = Mock(return_value=reply)
        res = session._dispatch(call, lost, "press_key", {"keys": "Q", "holdMs": 45})
        assert res == reply
        assert not lost.is_set()


def test_minimized_start_restores_poe2_with_mouse_grace(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    h.state.fg_game = None
    h.state.target_ok = False
    polls = [0]

    def target_transition(target):
        polls[0] += 1
        if polls[0] == 2:
            h.state.down_keys.add(1)
        if polls[0] >= 3:
            h.state.down_keys.discard(1)
            return target
        return None

    monkeypatch.setattr(session.demo, "_target", target_transition)
    h.state.call_worker_fn = lambda act, p: (h.cancel.set() or None) if act != "status" else None

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.focus_restore.call_count == 1
    assert h.focus_restore.call_args.args[2].value == 77
    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["total"] == 1
    assert diag["reason_code"] == "cancelled"


def test_focus_loss_recovers_without_stealing_focus_and_no_duplicates(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    h.state.fg_game = None
    phase = ["playing"]
    lost_polls = [0]
    inputs_seen = [0]

    def target_fn(target):
        if phase[0] == "lost":
            lost_polls[0] += 1
            if lost_polls[0] >= 4:
                phase[0] = "recovered"
                return target
            return None
        return target

    monkeypatch.setattr(session.demo, "_target", target_fn)

    def on_worker(action, params):
        if action != "status":
            inputs_seen[0] += 1
            if inputs_seen[0] == 1:
                phase[0] = "lost"
            elif inputs_seen[0] >= 2:
                h.cancel.set()
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.activate.call_count >= 1
    assert len(h.dispatched) == 2
    assert h.worker_starts[0] == 1
    assert h.feedback_inits[0] == 1
    assert h.predictor_inits[0] in (0, 1)
    assert h.release_spy.call_count >= 2
    assert any("대기 중" in s or "복구 중" in s for s in h.statuses)
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["retries"] >= 1
    assert diag["recoveries"].get("focus_lost", 0) >= 1
    assert diag["inputs"]["total"] == 2
    assert diag["reason_code"] == "cancelled"


@pytest.mark.parametrize("fault", ["stale_capture", "capture_native_fatal", "hands_busy", "menu_key", "worker_error", "overlay_error"])
def test_transient_faults_release_and_recover_without_duplicates(tmp_path, monkeypatch, fault):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    triggered = [0]
    dispatches = [0]

    if fault in ("stale_capture", "capture_native_fatal"):
        orig_seq = [0]

        def flaky_read(after):
            orig_seq[0] += 1
            if orig_seq[0] == 1:
                triggered[0] += 1
                if fault == "capture_native_fatal":
                    return dict(ok=False, error="DISPATCHER_FAIL", nativeFatal=True), None
                return dict(ok=False, error="NO_FRESH_FRAME", nativeFatal=False), None
            t = h.clock[0]
            if after is not None and t <= after:
                t = after + 0.01
                h.clock[0] = t + 0.005
            return dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=t, frameId=orig_seq[0]), np.zeros((576, 960, 3), np.uint8)

        h.state.read_frame_fn = flaky_read
    elif fault == "panel_veto":
        def open_then_close_panel(screen):
            triggered[0] += 1
            return triggered[0] == 1

        h.state.panel_veto_fn = open_then_close_panel
    elif fault == "loading_screen":
        def loading_then_hud(bot, frame):
            triggered[0] += 1
            if triggered[0] <= 2:
                raise session.demo._End("unsafe_screen", "HUD 미감지")

        h.state.check_screen_fn = loading_then_hud
    elif fault == "hands_busy":
        status_calls = [0]

        def on_worker_seq(action, params):
            if action == "status":
                status_calls[0] += 1
                if status_calls[0] == 2:
                    triggered[0] = 1
                    h.state.user_seq[0] += 1
            if action != "status":
                dispatches[0] += 1
                h.cancel.set()
            return None

        h.state.call_worker_fn = on_worker_seq
    elif fault == "menu_key":
        from play_runtime import vision_score_run
        orig_offer = vision_score_run.ScoreRun.offer
        menu_ticks = [0]

        def menu_offer(self, *a, **kw):
            menu_ticks[0] += 1
            if menu_ticks[0] == 1:
                triggered[0] += 1
                raise session.demo._End("menu_or_edit")
            return orig_offer(self, *a, **kw)

        monkeypatch.setattr(vision_score_run.ScoreRun, "offer", menu_offer)
    elif fault == "worker_error":
        def fail_first_start(attempt):
            triggered[0] += 1
            return attempt >= 2

        h.state.start_worker_fn = fail_first_start
    elif fault == "overlay_error":
        ov_checks = [0]

        def flaky_overlay():
            ov_checks[0] += 1
            if ov_checks[0] == 1:
                triggered[0] += 1
                h.clock[0] += 6.0
                return False
            return True

        h.state.overlay_healthy_fn = flaky_overlay
        h.state.overlay_poll_fn = lambda: 1 if ov_checks[0] == 1 else None

    if fault != "hands_busy":
        def stop_on_dispatch(action, params):
            if action != "status":
                dispatches[0] += 1
                h.cancel.set()
            return None

        h.state.call_worker_fn = stop_on_dispatch

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert triggered[0] >= 1
    assert len(h.dispatched) == 1
    assert h.max_live_workers[0] <= 1
    assert h.feedback_inits[0] == 1
    assert h.predictor_inits[0] in (0, 1)
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["retries"] >= 1
    assert diag["inputs"]["total"] == 1
    assert diag["reason_code"] == "cancelled"
    assert diag.get("last_reason_code") != "guard"


@pytest.mark.parametrize("sticky_case", ["manual_cancel", "esc_during_recovery", "external_emergency_stop"])
def test_sticky_stops_never_auto_resume(tmp_path, monkeypatch, sticky_case):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    h.state.target_ok = False
    waits = [0]
    orig_wait = h.cancel.wait

    def trigger_stop(delay=0.0):
        waits[0] += 1
        if waits[0] >= 2:
            if sticky_case == "manual_cancel":
                h.cancel.set()
            elif sticky_case == "esc_during_recovery":
                h.state.down_keys.add(27)
            elif sticky_case == "external_emergency_stop":
                h.bot.STOP_FLAG.write_text("EMERGENCY_STOPPED", encoding="utf-8")
        return orig_wait(delay)

    if sticky_case == "external_emergency_stop":
        h.state.target_ok = False

    monkeypatch.setattr(h.cancel, "wait", trigger_stop)

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    if sticky_case == "manual_cancel":
        assert diag["reason_code"] == "cancelled"
    elif sticky_case == "esc_during_recovery":
        assert diag["reason_code"] == "escape"
    else:
        assert diag["reason_code"] in ("emergency_stop", "stop_flag_changed", "nonempty_stop_flag")
        assert h.bot.STOP_FLAG.read_text(encoding="utf-8") == "EMERGENCY_STOPPED"


@pytest.mark.parametrize("fatal_case", ["model_changed_during_recovery", "bindings_changed_during_recovery"])
def test_fatal_model_or_config_change_fails_closed_without_hot_loop(tmp_path, monkeypatch, fatal_case):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM
    h = _build_env(tmp_path, monkeypatch, practice=False)
    score_dir = h.root / "score_rl"
    pol = ScorePolicy(score_dir, STATE_DIM, ACTION_DIM, seed=1)
    pol.update(np.zeros(STATE_DIM, np.float32), np.eye(ACTION_DIM, dtype=np.float32)[0], 0.5,
               np.zeros(STATE_DIM, np.float32), np.eye(ACTION_DIM, dtype=np.float32)[:2])
    pol.save()
    h.state.target_ok = False
    mutated = [False]
    orig_wait = h.cancel.wait

    def mutate_once(delay=0.0):
        if not mutated[0]:
            mutated[0] = True
            if fatal_case == "model_changed_during_recovery":
                (score_dir / "score_policy_v1.npz").write_bytes(b"tampered-model-bytes")
            elif fatal_case == "bindings_changed_during_recovery":
                h.config.write_text(_WASD_CONFIG.replace("move_up=87", "move_up=69"), encoding="utf-8")
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", mutate_once)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["retries"] <= 2
    if fatal_case == "model_changed_during_recovery":
        assert diag["reason_code"] == "model_changed"
        assert "모델" in result
    else:
        assert diag["reason_code"] == "bindings_changed"
        assert "키 설정" in result


def test_learning_page_passes_expected_hash_for_regular_play_and_shows_waiting_recovering(tmp_path):
    from PySide6.QtWidgets import QApplication
    from play_runtime.learning_page import LearningPage
    from play_runtime import vision_bridge as real_bridge
    from play_runtime import vision_session as real_session

    app = QApplication.instance() or QApplication(["recovery-ui", "-platform", "offscreen"])
    folder, candidate, metrics = _make_model_dir(tmp_path, promoted=True)
    root = tmp_path / "training"
    root.mkdir()

    captured = {}

    def fake_run(r, cancel, emit, *, preview=False, practice=False, expected_files=None):
        captured["expected_files"] = expected_files
        captured["practice"] = practice
        captured["preview"] = preview
        emit("가이드 AI 대기 중 (게임 창 포커스 복귀 대기, 재시도 1회, Esc로 정지)")
        cancel.wait(2)
        return "가이드 AI를 중지했습니다."

    with patch.dict(sys.modules, {
        "play_runtime.vision_bridge": real_bridge,
        "play_runtime.vision_session": SimpleNamespace(run=fake_run),
    }):
        with patch.object(real_bridge, "available", return_value=True):
            page = LearningPage(Mock(return_value=False), root)
            try:
                page._sync()
                assert page.vision_play.isEnabled()
                with patch.object(page, "_confirm_vision_play", return_value=True):
                    page.vision_play.click()
                    deadline = session.time.monotonic() + 2.0
                    while "expected_files" not in captured and session.time.monotonic() < deadline:
                        app.processEvents()
                    app.processEvents()
                    assert captured["expected_files"] == real_session._score_file_snapshot(root)
                    assert captured["practice"] is True
                    assert captured["preview"] is False
                    assert "대기 중" in page.vision_status.text()
                    assert page._vision_state_pill.text() == "대기 중"
                    page._progress("가이드 AI 복구 중 (화면 수신 지연, 0.4초 후 재시도 2회, Esc로 정지)")
                    assert page._vision_state_pill.text() == "복구 중"
                    page._progress("가이드 AI  ['move_up']  [0.5, 0.4]  92%")
                    assert page._vision_state_pill.text() in ("플레이 중", "연습 중")
                    page.vision_play.click()
                    assert not page._cancel.is_set()
                    page._cancel_vision(reason="escape")
                    if page._worker:
                        page._worker.join(2)
                    app.processEvents()
                    assert not page.is_playing()
            finally:
                page.shutdown()
                page.deleteLater()


def test_write_json_retry_preserves_explicit_code_and_detail_filename(tmp_path, monkeypatch):
    cancel = threading.Event()
    monkeypatch.setattr(cancel, "wait", lambda delay=0.0: False)
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    bot_mock = SimpleNamespace(write_json_safe=Mock(return_value=False))

    for filename, code in (
        ("continuous_stream_status.json", "stream_status_write_failed"),
        ("reflex_bot_status.json", "status_write_failed"),
    ):
        with pytest.raises(session._Stop) as exc_info:
            session._write_json_retry(
                bot_mock,
                tmp_path / filename,
                {"running": True},
                cancel,
                code=code,
                message="상태 파일 갱신에 실패해 복구합니다.",
                category="worker",
            )
        assert exc_info.value.code == code
        assert exc_info.value.detail == filename
