import hashlib
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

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


def _build_env(tmp_path, monkeypatch, *, practice=False, preview=False):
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
    worker_targets = []
    wait_calls = []
    active_workers = []

    state = SimpleNamespace(
        fg_game=(77, 123, 1.0),
        game_target=(77, 123),
        game_target_fn=None,
        target_fn=None,
        down_keys=set(),
        check_screen_fn=lambda bot, frame: None,
        panel_veto_fn=lambda screen: False,
        read_frame_fn=None,
        predict_fn=None,
        call_worker_fn=None,
        overlay_healthy_fn=lambda: True,
        overlay_spawn_hook=None,
        user_seq=[0, 0],
        emergency_stopped=False,
        model_ready_fn=lambda d: not practice,
        practice_ready_fn=lambda d: practice,
        client_rect=(0, 0, 960, 576),
        proc_create_times={123: 1.0},
    )

    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    frame_seq = [0]

    def default_read_frame(after):
        frame_seq[0] += 1
        t = clock[0]
        if after is not None and t <= after:
            t = after + 0.25
            clock[0] = t + 0.005
        cur_target = state.game_target_fn() if state.game_target_fn else state.game_target
        hwnd = cur_target[0] if cur_target else 77
        return (
            dict(
                ok=True,
                gameHwnd=hwnd,
                cropFallback=False,
                captureStart=t,
                frameId=frame_seq[0],
            ),
            fake_frame,
        )

    class FakeFrames:
        def __init__(self, fg, counter, *, native=False):
            self.fg = fg
            self.closed = False

        def start(self):
            pass

        def read(self, timeout=0.3, after=None):
            fn = state.read_frame_fn or default_read_frame
            return fn(after)

        def close(self):
            self.closed = True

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
    current_worker_hwnd = [0]
    current_overlay_pid = [0]
    written_files = {status_file: {}, stream_file: {}}

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid
            self._exited = None

        def poll(self):
            return self._exited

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
            worker_targets.append((hwnd, pid))
            wpid = 9000 + len(worker_targets)
            proc = FakeProc(wpid)
            self.worker = proc
            current_worker_pid[0] = wpid
            current_worker_hwnd[0] = hwnd
            active_workers.append(proc)
            return True

        def spawn(self, cmd):
            if state.overlay_spawn_hook is not None:
                state.overlay_spawn_hook()
            opid = 8000 + len(worker_targets)
            proc = FakeProc(opid)
            current_overlay_pid[0] = opid
            return proc

        def stop(self, reason=""):
            self.exit_reason = reason
            self.cancelled.set()
            self.stop_event.set()
            if self.worker is not None:
                self.worker._exited = 0

        def close_children(self):
            for c in self.children:
                c._exited = 0
            self.children.clear()

    overlay_hook_fired = [False]

    def fake_write_json(path, data):
        if path == overlay_hb and not overlay_hook_fired[0] and state.overlay_spawn_hook is not None:
            overlay_hook_fired[0] = True
            state.overlay_spawn_hook()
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
            custom = state.call_worker_fn(action, params, current_worker_hwnd[0])
            if custom is not None:
                if action != "status" and custom.get("ok") is True:
                    dispatched.append((current_worker_hwnd[0], action, params))
                return custom
        if action != "status":
            dispatched.append((current_worker_hwnd[0], action, params))
        return {
            "ok": True,
            "pid": current_worker_pid[0],
            "emergencyStopped": state.emergency_stopped,
            "userInputSeq": state.user_seq[0],
            "userMouseTouchSeq": state.user_seq[1],
        }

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
            return_value=SimpleNamespace(
                forbidden=np.zeros((576, 960), np.uint8),
                waypoint_mask=np.zeros((576, 960), np.uint8),
            )
        ),
        ground_label_at=Mock(return_value=False),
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

    def fake_game_target():
        if state.game_target_fn is not None:
            return state.game_target_fn()
        return state.game_target

    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        current_zone_name="Clearfell",
        game_target=Mock(side_effect=fake_game_target),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
        FocusRecovery=SimpleNamespace(restore=Mock(return_value=True)),
    )

    class FakeProcess:
        def __init__(self, pid):
            import psutil
            if pid not in state.proc_create_times:
                raise psutil.NoSuchProcess(pid)
            self._ct = state.proc_create_times[pid]

        def create_time(self):
            return self._ct

    monkeypatch.setattr("psutil.Process", FakeProcess)

    actions_obj = Mock()
    actions_obj.release = Mock(return_value=True)
    actions_obj.holding = False
    actions_obj.last_hold_was_keep = False
    actions_obj.last_drop_reason = ""

    def mock_step(prediction, *, shot, frame, bindings, allow, worker, **kwargs):
        if allow() is not True:
            return False
        worker("press_key", {"keys": "Q", "holdMs": 45})
        return True

    actions_obj.step.side_effect = mock_step
    actions_obj.step_sustained.side_effect = mock_step

    class FakePredictor:
        def __init__(self, d):
            pass

        def reset(self):
            pass

        def predict(self, frame):
            if state.predict_fn is not None:
                return state.predict_fn(frame)
            return {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.92}

        def encode(self, frame):
            if state.predict_fn is not None:
                state.predict_fn(frame)
            return [0.05] * 96

        def close(self):
            pass

    bridge = SimpleNamespace(
        Predictor=FakePredictor,
        model_ready=Mock(side_effect=lambda d: state.model_ready_fn(d)),
        practice_ready=Mock(side_effect=lambda d: state.practice_ready_fn(d)),
    )

    def fake_wait(delay=0.0):
        wait_calls.append(float(delay or 0.0))
        clock[0] += max(0.05, float(delay or 0.0))
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fake_wait)

    def fake_down(vk):
        return vk in state.down_keys

    def fake_guard(*, defer_ctrl=False):
        if any(fake_down(k) for k in (27, 13, 191, 18, 91, 92)):
            raise session.demo._End("menu_or_edit")
        if fake_down(17) and not defer_ctrl:
            raise session.demo._End("menu_or_edit")
        return False

    def fake_target(target):
        if state.target_fn is not None:
            return state.target_fn(target)
        return target

    activate_mock = controller_mock.FocusRecovery.restore
    monkeypatch.setattr(session.demo, "_verify", fake_target)
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: wall[0])
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.demo, "_guard", fake_guard)
    monkeypatch.setattr(session.demo, "_down", fake_down)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: state.fg_game)
    monkeypatch.setattr(session.demo, "_target", fake_target)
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
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})),
    )

    feedback_inst = Mock()
    feedback_inst.epoch = 0
    live_trainer_inst = Mock()

    for name, module in (
        ("controller", controller_mock),
        ("vision_io_core", bot_mock),
        (
            "vision_actions",
            SimpleNamespace(
                VisionActions=Mock(return_value=actions_obj),
                _point=vision_actions._point,
                _plan=vision_actions._plan,
                is_walk_only=vision_actions.is_walk_only,
                drop_reason=vision_actions.drop_reason,
            ),
        ),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=Mock(return_value=feedback_inst),
                executed=Mock(return_value=["skill_5"]),
            ),
        ),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=lambda s: state.panel_veto_fn(s)))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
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
        worker_targets=worker_targets,
        wait_calls=wait_calls,
        clock=clock,
        state=state,
        activate=activate_mock,
        bot=bot_mock,
        controller=controller_mock,
        actions=actions_obj,
        status_path=root / "vision_session_status.json",
    )


def test_temporary_game_unavailable_waits_and_recovers_without_cancelling(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    h.state.fg_game = None
    phase = ["playing"]
    unavailable_polls = [0]
    frame_seq = [0]
    recovery_reads = [0]
    dispatch_phases = []
    unsafe_dispatches = [0]
    initial_frame = np.zeros((576, 960, 3), dtype=np.uint8)

    def make_moving_frame(seq):
        frame = np.zeros((576, 960, 3), dtype=np.uint8)
        # Distinct moving world region outside VisionLiveness HUD/overlay masks.
        val_b = 40 + ((seq * 37) % 180)
        val_g = 60 + ((seq * 53) % 170)
        val_r = 80 + ((seq * 71) % 160)
        frame[130:430, 320:700, 0] = val_b
        frame[130:430, 320:700, 1] = val_g
        frame[130:430, 320:700, 2] = val_r
        band_x = 320 + ((seq * 47) % 260)
        band_y = 140 + ((seq * 29) % 180)
        frame[band_y : band_y + 96, band_x : band_x + 120] = (
            (val_b + 90) % 255,
            (val_g + 90) % 255,
            (val_r + 90) % 255,
        )
        return frame

    def read_frame_with_recovery_motion(after):
        frame_seq[0] += 1
        if phase[0] == "back":
            recovery_reads[0] += 1
            if recovery_reads[0] > 32:
                raise AssertionError("recovery capture loop exceeded deterministic bound")
            base = max(h.clock[0], after if after is not None else h.clock[0])
            # Match realistic ~180ms intervals so strict liveness OS polls (>=150ms),
            # recovery span (>=350ms over 3+ distinct moving frames), and action
            # freshness (<400ms) all advance deterministically.
            t = base + 0.18
            h.clock[0] = t + 0.005
            frame = make_moving_frame(recovery_reads[0])
        else:
            t = h.clock[0]
            if after is not None and t <= after:
                t = after + 0.01
                h.clock[0] = t + 0.005
            frame = initial_frame
        return (
            dict(
                ok=True,
                gameHwnd=77,
                cropFallback=False,
                captureStart=t,
                frameId=frame_seq[0],
            ),
            frame,
        )

    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))
    h.state.read_frame_fn = read_frame_with_recovery_motion

    orig_wait = h.cancel.wait

    def bounded_wait(delay=0.0):
        if len(h.wait_calls) >= 250:
            raise AssertionError("wait loop exceeded deterministic bound during unavailable recovery")
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", bounded_wait)

    def target_lookup():
        if phase[0] == "unavailable":
            unavailable_polls[0] += 1
            if unavailable_polls[0] >= 5:
                phase[0] = "back"
                return (77, 123)
            return None
        return (77, 123)

    h.state.game_target_fn = target_lookup

    def on_worker(action, params, hwnd):
        if action != "status":
            if phase[0] == "unavailable" or hwnd != 77:
                unsafe_dispatches[0] += 1
            dispatch_phases.append(phase[0])
            if len(h.dispatched) == 0:
                phase[0] = "unavailable"
            else:
                h.cancel._vision_cancel_reason = "escape"
                h.cancel.set()
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.activate.call_count == 1
    assert unavailable_polls[0] == 5
    assert unsafe_dispatches[0] == 0
    assert dispatch_phases == ["playing", "back"]
    assert len(h.dispatched) == 2
    assert len(h.worker_targets) == 2
    assert all(hwnd == 77 for hwnd, _, _ in h.dispatched)
    assert len(h.wait_calls) >= 2
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("game_unavailable", 0) >= 1
    assert diag["recoveries"].get("frozen_screen", 0) == 0
    assert diag["recoveries"].get("game_hung", 0) == 0
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"


def test_window_replacement_same_process_identity_rebinds_and_recovers(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    h.state.fg_game = None
    replaced = [False]

    def target_lookup():
        return (88, 123) if replaced[0] else (77, 123)

    h.state.game_target_fn = target_lookup

    def on_worker(action, params, hwnd):
        if action != "status":
            if not replaced[0]:
                replaced[0] = True
            else:
                h.cancel._vision_cancel_reason = "escape"
                h.cancel.set()
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.activate.call_count == 1
    assert h.worker_targets == [(77, 123), (88, 123)]
    assert [hwnd for hwnd, _, _ in h.dispatched] == [77, 88]
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("window_replaced", 0) >= 1
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"


@pytest.mark.parametrize("mismatch_kind", ["different_pid", "different_create_time"])
def test_target_mismatch_never_forwards_input_and_fails_closed(tmp_path, monkeypatch, mismatch_kind):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    swapped = [False]

    def target_lookup():
        if not swapped[0]:
            return (77, 123)
        if mismatch_kind == "different_pid":
            h.state.proc_create_times[456] = 1.0
            return (88, 456)
        h.state.proc_create_times[123] = 999.0
        return (88, 123)

    h.state.game_target_fn = target_lookup

    def on_worker(action, params, hwnd):
        if action != "status":
            swapped[0] = True
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.worker_targets == [(77, 123)]
    assert [hwnd for hwnd, _, _ in h.dispatched] == [77]
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["reason_code"] == "target_changed"


def test_model_tamper_during_game_unavailable_revalidates_and_fails_closed(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM
    h = _build_env(tmp_path, monkeypatch, practice=False)
    score_dir = h.root / "score_rl"
    pol = ScorePolicy(score_dir, STATE_DIM, ACTION_DIM, seed=1)
    pol.update(np.zeros(STATE_DIM, np.float32), np.eye(ACTION_DIM, dtype=np.float32)[0], 0.5,
               np.zeros(STATE_DIM, np.float32), np.eye(ACTION_DIM, dtype=np.float32)[:2])
    pol.save()
    monkeypatch.setattr(ScorePolicy, "choose", lambda self, s, a, *adj: next(i for i in range(len(a)) if a[i, 2] > 0.5))
    unavailable = [False]
    tampered = [False]

    def target_lookup():
        return None if unavailable[0] else (77, 123)

    h.state.game_target_fn = target_lookup
    orig_wait = h.cancel.wait

    def tamper_during_wait(delay=0.0):
        if unavailable[0] and not tampered[0]:
            tampered[0] = True
            (score_dir / "score_policy_v1.npz").write_bytes(b"unapproved-tampered-bytes")
            unavailable[0] = False
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", tamper_during_wait)

    def on_worker(action, params, hwnd):
        if action != "status":
            unavailable[0] = True
        return None

    h.state.call_worker_fn = on_worker

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert "모델" in result
    assert len(h.dispatched) >= 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["reason_code"] == "model_changed"


def test_modifier_or_menu_key_held_at_startup_waits_and_recovers(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    h.state.down_keys.add(18)
    wait_ticks = [0]
    orig_wait = h.cancel.wait

    def release_alt_on_wait(delay=0.0):
        wait_ticks[0] += 1
        if wait_ticks[0] >= 2:
            h.state.down_keys.discard(18)
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", release_alt_on_wait)
    h.state.call_worker_fn = lambda a, p, hw: (
        (setattr(h.cancel, "_vision_cancel_reason", "escape") or h.cancel.set() or None)
        if a != "status" else None
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["retries"] >= 1
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"


def test_focus_loss_during_overlay_startup_recovers_without_attribute_error(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    drop_once = [True]
    lost_ticks = [0]

    def overlay_hook():
        if drop_once[0]:
            drop_once[0] = False
            lost_ticks[0] = 3

    h.state.overlay_spawn_hook = overlay_hook

    def target_check(target):
        if lost_ticks[0] > 0:
            lost_ticks[0] -= 1
            return None
        return target

    h.state.target_fn = target_check
    h.state.call_worker_fn = lambda a, p, hw: (
        (setattr(h.cancel, "_vision_cancel_reason", "escape") or h.cancel.set() or None)
        if a != "status" else None
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "escape"
    assert diag["recoveries"].get("focus_lost", 0) >= 1


def test_preview_transient_focus_loss_and_alt_tab_recover_without_cancelling(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False, preview=True)
    polls = [0]

    def fg_seq():
        polls[0] += 1
        if polls[0] <= 2:
            return None
        return (77, 123, 1.0)

    monkeypatch.setattr(session.demo, "_foreground_game", fg_seq)
    h.state.down_keys.add(18)

    preds = [0]

    def predict_two(frame):
        preds[0] += 1
        if preds[0] == 1:
            h.state.down_keys.add(18)
        elif preds[0] >= 2:
            h.cancel._vision_cancel_reason = "escape"
            h.cancel.set()
        return {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.9}

    h.state.predict_fn = predict_two
    orig_wait = h.cancel.wait

    def release_alt(delay=0.0):
        h.state.down_keys.discard(18)
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", release_alt)

    session.run(h.root, h.cancel, h.statuses.append, preview=True, practice=False)

    assert h.activate.call_count == 0
    assert h.dispatched == []
    assert preds[0] >= 2
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["mode"] == "preview"
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"


@pytest.mark.parametrize(
    "attr_value,expected_code,expected_cancel_reason,expect_guard_failure",
    [
        ("escape", "escape", "escape", True),
        ("manual_stop", "manual_stop", "manual_stop", False),
        ("app_close", "app_close", "app_close", False),
        (None, "cancelled", "unknown", False),
        ("AIzaSecretTokenShouldNeverLeak", "cancelled", "unknown", False),
    ],
)
def test_cancel_event_reason_distinction_and_sanitization(
    tmp_path,
    monkeypatch,
    attr_value,
    expected_code,
    expected_cancel_reason,
    expect_guard_failure,
):
    h = _build_env(tmp_path, monkeypatch, practice=True)

    def stop_on_first(action, params, hwnd):
        if action != "status":
            if attr_value is not None:
                h.cancel._vision_cancel_reason = attr_value
            h.cancel.set()
        return None

    h.state.call_worker_fn = stop_on_first

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    raw = h.status_path.read_text(encoding="utf-8")
    assert "AIza" not in raw
    assert "SecretToken" not in raw
    diag = json.loads(raw)
    assert diag["running"] is False
    assert diag["reason_code"] == expected_code
    assert diag["cancel_reason"] == expected_cancel_reason
    if expect_guard_failure:
        assert diag["failures"]["guard"] >= 1
    else:
        assert diag["failures"]["guard"] == 0


def test_per_key_confidence_and_empty_prediction_stats_bounded_and_sanitized(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False, preview=True)
    predictions = [
        {
            "keys": [],
            "cursor": [0.5, 0.4],
            "confidence": 0.0,
            "key_confidences": {
                "move_up": 0.62,
                "skill_5": 0.41,
                "AIzaSecretKey": 0.99,
                "Bearer token": 0.95,
                "password": 0.91,
                "dodge": float("nan"),
            },
        },
        {
            "keys": [],
            "cursor": [0.5, 0.4],
            "confidence": 0.58,
            "key_confidences": {"move_up": 0.58, "skill_5": 0.35},
        },
        {
            "keys": ["move_up", "skill_5"],
            "cursor": [0.5, 0.4],
            "confidence": 0.84,
            "key_confidences": {"move_up": 0.92, "skill_5": 0.84},
        },
        {
            "keys": ["skill_5"],
            "cursor": [0.5, 0.4],
            "confidence": 0.90,
        },
    ]
    idx = [0]

    def predict_seq(frame):
        i = idx[0]
        idx[0] += 1
        if idx[0] >= len(predictions):
            h.cancel._vision_cancel_reason = "manual_stop"
            h.cancel.set()
        return predictions[min(i, len(predictions) - 1)]

    h.state.predict_fn = predict_seq

    session.run(h.root, h.cancel, h.statuses.append, preview=True, practice=False)

    raw = h.status_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < 4096
    for forbidden in ("AIza", "Bearer", "token", "data:image", "base64", "password", "WASD_ACTION_KEYS"):
        assert forbidden not in raw

    diag = json.loads(raw)
    assert diag["reason_code"] == "manual_stop"
    assert diag["cancel_reason"] == "manual_stop"
    stats = diag["inputs"]["prediction_stats"]
    assert stats["empty"] == 2
    assert stats["non_empty"] == 2
    assert stats["empty_rate"] == pytest.approx(0.5, abs=1e-3)
    assert stats["empty_max_conf"] == pytest.approx(0.62, abs=1e-3)
    assert stats["max_conf"] == pytest.approx(0.92, abs=1e-3)
    assert stats["per_key"]["move_up"]["n"] == 3
    assert stats["per_key"]["move_up"]["max"] == pytest.approx(0.92, abs=1e-3)
    assert stats["per_key"]["skill_5"]["n"] == 4
    assert stats["per_key"]["skill_5"]["max"] == pytest.approx(0.90, abs=1e-3)
    assert "dodge" not in stats["per_key"]


def test_combined_non_esc_transient_events_never_cancel_and_never_steal_focus_or_hot_loop(
    tmp_path, monkeypatch
):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    h.state.fg_game = None
    step = [0]
    invalid_screen = [False]
    unfocused = [False]
    unavailable = [False]
    replaced = [False]
    dispatches_on_invalid = [0]
    unsafe_drops = [0]
    frame_seq = [0]

    def target_lookup():
        if unavailable[0]:
            return None
        return (88, 123) if replaced[0] else (77, 123)

    h.state.game_target_fn = target_lookup

    def target_fg(t):
        return None if unfocused[0] else t

    h.state.target_fn = target_fg

    def score_safety_check(*args, **kwargs):
        if invalid_screen[0]:
            import inspect
            caller = inspect.currentframe().f_back.f_code.co_name
            if caller == "allow":
                unsafe_drops[0] += 1
                if unsafe_drops[0] >= 2:
                    invalid_screen[0] = False
                return "일시정지 메뉴"
        return ""

    monkeypatch.setattr(session, "_score_frame_safety", score_safety_check)

    def moving_read(after):
        frame_seq[0] += 1
        t = h.clock[0]
        if after is not None and t <= after:
            t = after + 0.01
            h.clock[0] = t + 0.005
        f = np.zeros((576, 960, 3), dtype=np.uint8)
        f[130:430, 320:700] = (40 + ((frame_seq[0] * 37) % 180), 80, 120)
        return dict(ok=True, gameHwnd=88 if replaced[0] else 77, cropFallback=False, captureStart=t, frameId=frame_seq[0]), f

    h.state.read_frame_fn = moving_read
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))

    orig_wait = h.cancel.wait
    wait_rounds = [0]

    def clear_faults_after_backoff(delay=0.0):
        wait_rounds[0] += 1
        if wait_rounds[0] >= 4:
            invalid_screen[0] = False
            unfocused[0] = False
            unavailable[0] = False
            h.state.down_keys.clear()
            wait_rounds[0] = 0
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", clear_faults_after_backoff)

    def on_worker(action, params, hwnd):
        if action != "status":
            if unfocused[0] or unavailable[0]:
                dispatches_on_invalid[0] += 1
            step[0] += 1
            if step[0] == 1:
                unfocused[0] = True
            elif step[0] == 2:
                h.state.down_keys.add(1)
            elif step[0] == 3:
                h.state.down_keys.add(18)
            elif step[0] == 4:
                unavailable[0] = True
            elif step[0] == 5:
                replaced[0] = True
            elif step[0] >= 6:
                h.cancel._vision_cancel_reason = "escape"
                h.cancel.set()
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert dispatches_on_invalid[0] == 0
    assert h.activate.call_count >= 1
    assert len(h.dispatched) == 6
    assert h.dispatched[-1][0] == 88
    assert len(h.wait_calls) >= 9
    assert all(0.0 < d <= 0.05 for d in h.wait_calls)
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"
    assert diag["retries"] >= 4
    assert diag["recoveries"].get("focus_lost", 0) >= 1
    assert diag["recoveries"].get("game_unavailable", 0) >= 1
    assert diag["recoveries"].get("window_replaced", 0) >= 1


def test_capture_hwnd_mismatch_drops_frame_without_forwarding_input(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    reads = [0]
    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)

    def read_with_mismatch(after):
        reads[0] += 1
        t = h.clock[0]
        if after is not None and t <= after:
            t = after + 0.01
            h.clock[0] = t + 0.005
        hwnd = 999 if reads[0] == 1 else 77
        return dict(ok=True, gameHwnd=hwnd, cropFallback=False, captureStart=t, frameId=reads[0]), fake_frame

    h.state.read_frame_fn = read_with_mismatch
    h.state.call_worker_fn = lambda a, p, hw: (
        (setattr(h.cancel, "_vision_cancel_reason", "escape") or h.cancel.set() or None)
        if a != "status" else None
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert len(h.dispatched) == 1
    assert h.dispatched[0][0] == 77
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("capture_hwnd_mismatch", 0) >= 1
    assert diag["reason_code"] == "escape"


def test_demo_verify_target_changed_on_same_hwnd_pid_fails_closed(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=False)
    fail_verify = [False]

    def target_fg(t):
        if fail_verify[0]:
            raise session.demo._End("target_changed")
        return t

    h.state.target_fn = target_fg

    def on_worker(action, params, hwnd):
        if action != "status":
            fail_verify[0] = True
        return None

    h.state.call_worker_fn = on_worker

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["reason_code"] == "target_changed"


def test_v11483_physical_esc_latch_handles_1ms_tap_and_stops_during_focus_lost_waiting(tmp_path, monkeypatch):
    latch = session.demo.PhysicalEscLatch(hook=False)
    latch.handle_ll_key(0, 0x0100, 0x1B, 0x10)
    assert not latch.triggered
    latch.handle_ll_key(0, 0x0100, 0x1B, 0x00)
    assert latch.triggered

    h = _build_env(tmp_path, monkeypatch, practice=True)
    ticks = [0]
    h.state.target_fn = lambda t: None

    def trigger_on_wait(delay=0.0):
        ticks[0] += 1
        if ticks[0] >= 2 and session.demo._ACTIVE_ESC_LATCH is not None:
            session.demo._ACTIVE_ESC_LATCH.handle_ll_key(0, 0x0100, 0x1B, 0)
        return False

    monkeypatch.setattr(h.cancel, "wait", trigger_on_wait)

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"
    assert diag["failures"]["guard"] >= 1
    assert ticks[0] <= 4


def test_v11483_six_button_esc_menu_requires_physical_esc_to_stop(tmp_path, monkeypatch):
    h = _build_env(tmp_path, monkeypatch, practice=True)
    esc_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    for idx in range(6):
        top = 132 + idx * 30
        esc_frame[top:top + 20, 412:548] = 85
        esc_frame[top + 2:top + 18, 414:546] = 28
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (esc_frame, None))
    phys = {"on": False, "reads": 0}
    monkeypatch.setattr(session.demo, "physical_esc_triggered", lambda: phys["on"])

    def read_esc_then_stop(after):
        phys["reads"] += 1
        t = h.clock[0]
        if after is not None and t <= after:
            t = after + 0.25
            h.clock[0] = t + 0.05
        if phys["reads"] >= 3 or len(h.dispatched) >= 1:
            phys["on"] = True
        return dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=t, frameId=phys["reads"]), esc_frame

    h.state.read_frame_fn = read_esc_then_stop

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["reason_code"] == "escape"
    assert diag["cancel_reason"] == "escape"
    assert diag["failures"]["guard"] >= 1


def test_v11483_esc_review_fixes_no_self_consume_no_blocking_hook_and_shape_guard():
    import ctypes
    assert session.demo._esc_pause_menu(None) is False
    assert session.demo._esc_pause_menu(np.zeros((10, 10, 3), dtype=np.uint8)) is False

    calls = []
    latch = session.demo.PhysicalEscLatch(hook=False, on_trigger=lambda: calls.append("triggered"))
    latch.handle_ll_key(0, 0x0100, 0x1B, 0x00)
    assert latch.triggered
    assert calls == []
    assert latch.trigger() is False
    assert calls == ["triggered"]
    assert latch.trigger() is False
    assert calls == ["triggered"]

    reads = [0x0001, 0x0000, 0x0000]
    orig_get = ctypes.windll.user32.GetAsyncKeyState
    try:
        ctypes.windll.user32.GetAsyncKeyState = lambda vk: reads.pop(0) if reads else 0
        assert session.demo.physical_esc_triggered() is True
    finally:
        ctypes.windll.user32.GetAsyncKeyState = orig_get



