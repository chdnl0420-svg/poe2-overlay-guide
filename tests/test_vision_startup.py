from contextlib import ExitStack
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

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

_MOUSE_CONFIG = (
    "[GENERAL]\n"
    "user_input_mode=mouse\n"
    "last_selected_KBM_input_mode=mouse\n"
    "[ACTION_KEYS]\n"
    "use_bound_skill1=1\n"
    "use_bound_skill3=2\n"
    "use_dodge_roll=32\n"
)


def _setup_harness(
    tmp_path,
    monkeypatch,
    *,
    config_text=_WASD_CONFIG,
    foreground_seq=None,
    target_seq=None,
    down_fn=None,
    start_worker_ok=True,
    overlay_healthy=True,
    overlay_poll=None,
    dispatch_action=True,
    practice=True,
    preview=False,
    max_frames=1,
    clock_step=0.05,
    extra_setup=None,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(b"candidate-bytes")
    metrics.write_text("{}", encoding="utf-8")
    root = tmp_path / "training"
    root.mkdir(exist_ok=True)

    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(config_text, encoding="utf-8")

    clock = [100.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    events = []

    fg_iter = iter(foreground_seq if foreground_seq is not None else [None])
    fg_last = [None]

    def fake_foreground_game():
        try:
            fg_last[0] = next(fg_iter)
        except StopIteration:
            pass
        return fg_last[0]

    tgt_iter = iter(target_seq if target_seq is not None else [(77, 123, 1.0)])
    tgt_last = [(77, 123, 1.0)]

    def fake_target(target):
        try:
            val = next(tgt_iter)
            tgt_last[0] = val
        except StopIteration:
            pass
        return tgt_last[0]

    def fake_down(vk):
        if down_fn is not None:
            return bool(down_fn(vk))
        return False

    def fake_guard(*, defer_ctrl=False):
        if any(fake_down(k) for k in (27, 13, 191, 18, 91, 92)):
            raise session.demo._End("menu_or_edit")
        if fake_down(17) and not defer_ctrl:
            raise session.demo._End("menu_or_edit")
        return False

    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)

    class FakeFrames:
        def __init__(self, fg, counter, *, native=False):
            self.calls = 0

        def start(self):
            events.append("frames_start")

        def read(self, timeout=0.3, after=None):
            self.calls += 1
            t = clock[0]
            if after is not None and t <= after:
                t = after + 0.01
                clock[0] = t + 0.01
            return dict(
                ok=True,
                gameHwnd=77,
                cropFallback=False,
                captureStart=t,
                frameId=self.calls,
            ), fake_frame

        def close(self):
            events.append("frames_close")

    worker_proc = Mock()
    worker_proc.pid = 999
    worker_proc.poll.return_value = None
    overlay_proc = Mock()
    overlay_proc.pid = 998
    overlay_proc.poll.return_value = overlay_poll

    start_worker_mock = Mock(return_value=start_worker_ok)
    spawn_mock = Mock(return_value=overlay_proc)

    class FakeSession:
        def __init__(self, q):
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.worker = worker_proc
            self.children = []

        def watch_escape(self):
            pass

        def start_worker(self, hwnd, pid):
            events.append("start_worker")
            return start_worker_mock(hwnd, pid)

        def spawn(self, cmd):
            events.append("spawn_overlay")
            return spawn_mock(cmd)

        def stop(self, reason=""):
            self.cancelled.set()
            self.stop_event.set()
            events.append("session_stop")

        def close_children(self):
            events.append("close_children")

    overlay_hb = tmp_path / "overlay_hb.json"
    overlay_hb.touch()
    status_file = tmp_path / "status.json"
    status_file.touch()
    stream_file = tmp_path / "stream.json"
    stream_file.touch()
    worker_file = tmp_path / "worker.json"
    worker_file.touch()

    now = max(p.stat().st_mtime for p in (overlay_hb, status_file, stream_file)) + 0.01

    def call_worker(action, params=None, timeout=None):
        if action != "status" and action != "shutdown":
            dispatched.append((action, params))
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": 0,
        }

    call_worker_mock = Mock(side_effect=call_worker)
    bot_mock = SimpleNamespace(
        STOP_FLAG=tmp_path / "reflex_stop.flag",
        OVERLAY_STOP_FLAG=tmp_path / "debug_overlay_stop.flag",
        STREAM_STOP_FLAG=tmp_path / "continuous_stream_stop.flag",
        PAUSE_FLAG=tmp_path / "reflex_pause.flag",
        STATUS_FILE=status_file,
        STREAM_STATUS_FILE=stream_file,
        WORKER_FILE=worker_file,
        OVERLAY_HEARTBEAT_FILE=overlay_hb,
        call_worker=call_worker_mock,
        load_veto=Mock(return_value=Mock(return_value=False)),
        write_json_safe=Mock(return_value=True),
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

    frame_counter = [0]

    def fake_read(path):
        if path == worker_file:
            return {"pid": 999} if start_worker_mock.called else {}
        if path == overlay_hb:
            if overlay_healthy:
                return {"pid": 998 if preview else os.getpid(), "running": True, "ts": now}
            return {}
        if path in (status_file, stream_file):
            return {
                "pid": os.getpid(),
                "running": True,
                "ts": now,
                "updatedAt": now,
                "frameId": max(1, frame_counter[0]),
                "mode": "vision",
            }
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
    live_trainer_inst = Mock()
    actions_inst = Mock()

    def step_action(prediction, *, shot, frame, bindings, allow, worker, **kwargs):
        if not dispatch_action:
            return False
        assert allow() is True
        worker("press_key", {"keys": "Q", "holdMs": 45})
        if frame_counter[0] >= max_frames:
            cancel.set()
        return True

    actions_inst.step.side_effect = step_action
    actions_inst.step_sustained.side_effect = step_action
    actions_inst.holding = False
    actions_inst.last_hold_was_keep = False
    actions_inst.last_drop_reason = ""

    predictor = Mock()

    def fake_predict(frame):
        frame_counter[0] += 1
        if not dispatch_action and frame_counter[0] >= max_frames:
            cancel.set()
        return {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.9}

    predictor.predict.side_effect = fake_predict
    predictor.encode.side_effect = lambda frame: (fake_predict(frame) and False) or [0.05] * 96
    predictor.reset.side_effect = lambda: events.append("predictor_reset")

    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=not practice),
        practice_ready=Mock(return_value=practice),
    )

    def advance_wait(delay=0.0):
        clock[0] += clock_step
        return cancel.is_set()

    cancel_wait_orig = cancel.wait
    monkeypatch.setattr(cancel, "wait", advance_wait)

    from test_vision_liveness_session import _FakeWin32Probe

    monkeypatch.setattr(session, "_resolve_client_log_path", lambda **kwargs: tmp_path / "mock.log")
    monkeypatch.setattr(session, "_default_liveness_probe", lambda: _FakeWin32Probe())
    monkeypatch.setattr(session, "_process_create_time", lambda pid: 1.0)
    monkeypatch.setattr(session.demo, "_verify", Mock())
    monkeypatch.setattr(session.ctypes, "windll", Mock())
    monkeypatch.setattr(session, "_desktop_idle_seconds", lambda: 0.)
    focus_restore.side_effect = lambda *_: events.append("activate") or True

    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(session.demo, "_guard", fake_guard)
    monkeypatch.setattr(session.demo, "_down", fake_down)
    monkeypatch.setattr(session.demo, "_foreground_game", fake_foreground_game)
    monkeypatch.setattr(session.demo, "_target", fake_target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (fake_frame, None))
    monkeypatch.setattr(session.demo, "client_view", lambda shot, img, rect: img)
    monkeypatch.setattr(session.demo, "_check_screen", Mock())
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)
    import ui_header_detector
    from play_runtime import vision_score_policy, vision_score_run, vision_score_scene
    orig_offer = vision_score_run.ScoreRun.offer

    def _wrapped_offer(self, frame, *a, **kw):
        predictor.encode(frame)
        return orig_offer(self, frame, *a, **kw)

    monkeypatch.setattr(vision_score_run.ScoreRun, "offer", _wrapped_offer)
    monkeypatch.setattr(
        vision_score_policy.ScorePolicy,
        "choose",
        lambda self, s, a, *adj: (
            setattr(self, "chosen_probability", 1.0)
            or next((i for i in range(len(a)) if a[i, 1] > 0.5 and a[i, 12] < 0.5 and a[i, 6:10].sum() == 0), 0)
        ),
    )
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

    for name, module in (
        ("controller", controller_mock),
        ("vision_io_core", bot_mock),
        (
            "vision_actions",
            SimpleNamespace(
                VisionActions=Mock(return_value=actions_inst),
                _point=Mock(return_value={"x": 480, "y": 230}),
                _plan=Mock(return_value=True),
            ),
        ),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=Mock(return_value=feedback_inst),
                executed=Mock(return_value=["skill_5"]),
            ),
        ),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=Mock(return_value=False)))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    if extra_setup is not None:
        extra_setup(bot_mock, controller_mock, root)

    return SimpleNamespace(
        root=root,
        cancel=cancel,
        cancel_wait_orig=cancel_wait_orig,
        statuses=statuses,
        dispatched=dispatched,
        events=events,
        clock=clock,
        activate=focus_restore,
        start_worker=start_worker_mock,
        spawn=spawn_mock,
        call_worker=call_worker_mock,
        focus_restore=focus_restore,
        bot=bot_mock,
        controller=controller_mock,
        status_path=root / "vision_session_status.json",
    )


@pytest.mark.parametrize("practice", [True, False])
def test_app_focus_activates_once_and_waits_for_foreground_and_mouse_release(tmp_path, monkeypatch, practice):
    polls = [0]

    def target_fn(target):
        polls[0] += 1
        return target if polls[0] >= 3 else None

    def down_fn(vk):
        if vk == 1:
            return 0 < polls[0] < 5
        return False

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        down_fn=down_fn,
        practice=practice,
    )
    monkeypatch.setattr(session.demo, "_target", target_fn)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=practice)

    assert "중지" in result
    assert h.activate.call_count == 1
    assert h.events.index("activate") < h.events.index("start_worker")
    assert len(h.dispatched) == 1
    assert h.status_path.is_file()
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["mode"] == ("practice" if practice else "regular")
    assert diag["inputs"]["total"] == 1
    assert diag["inputs"]["actions"].get("press_key") == 1
    assert diag["failures"] == {"focus": 0, "bindings": 0, "worker": 0, "overlay": 0, "guard": 0}
    stage_names = [item["stage"] for item in diag["stages"]]
    for expected in ("preflight", "bindings", "flags", "model", "focus", "worker", "overlay", "running"):
        assert expected in stage_names


def test_denied_start_waits_without_input(tmp_path, monkeypatch):
    h = _setup_harness(tmp_path, monkeypatch, target_seq=[None])
    h.focus_restore.side_effect = None
    h.focus_restore.return_value = False
    waits = [0]
    orig_wait = h.cancel.wait

    def cancel_after_waiting(delay=0.0):
        waits[0] += 1
        if waits[0] >= 3:
            h.cancel.set()
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", cancel_after_waiting)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert "중지" in result
    assert any("대기 중" in s for s in h.statuses)
    h.focus_restore.assert_called_once()
    h.start_worker.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["last_reason_code"] in ("focus_waiting_unrelated", "focus_lost")
    assert diag["failures"]["focus"] >= 1
    assert diag["inputs"]["total"] == 0


def test_real_activate_restores_once_when_app_owns_foreground_and_stops_on_no_game(tmp_path, monkeypatch):
    polls = [0]

    def target_fn(target):
        polls[0] += 1
        return target if polls[0] >= 2 else None

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        down_fn=lambda vk: vk == 1 and 0 < polls[0] < 3,
        practice=True,
    )
    monkeypatch.setattr(session.demo, "_target", target_fn)

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    h.focus_restore.assert_called_once()
    assert h.focus_restore.call_args.args[2].value == 77
    assert len(h.dispatched) == 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["total"] == 1
    assert diag["failures"] == {"focus": 0, "bindings": 0, "worker": 0, "overlay": 0, "guard": 0}

    h.controller.game_target.return_value = None
    h.cancel.clear()
    h.dispatched.clear()
    h.focus_restore.reset_mock()
    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)
    assert "POE2" in result
    h.focus_restore.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "no_game"
    assert diag["failures"]["focus"] >= 1
    assert diag["inputs"]["total"] == 0


def test_foreground_grace_timeout_after_10s_fails_closed(tmp_path, monkeypatch):
    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        target_seq=[None],
        clock_step=1.0,
        practice=True,
    )
    orig_wait = h.cancel.wait

    def cancel_after_grace(delay=0.0):
        res = orig_wait(delay)
        if h.clock[0] >= 112.0:
            h.cancel.set()
        return res

    monkeypatch.setattr(h.cancel, "wait", cancel_after_grace)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert "중지" in result
    assert h.activate.call_count == 1
    assert h.clock[0] >= 110.0
    h.start_worker.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["last_reason_code"] in ("focus_failed", "focus_waiting_unrelated", "focus_lost")
    assert diag["failures"]["focus"] >= 1
    assert diag["inputs"]["total"] == 0


def test_mouse_held_past_10s_grace_fails_closed(tmp_path, monkeypatch):
    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        target_seq=[(77, 123, 1.0)],
        down_fn=lambda vk: vk == 1,
        clock_step=1.0,
        practice=True,
    )
    orig_wait = h.cancel.wait

    def cancel_after_grace(delay=0.0):
        res = orig_wait(delay)
        if h.clock[0] >= 112.0:
            h.cancel.set()
        return res

    monkeypatch.setattr(h.cancel, "wait", cancel_after_grace)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert "중지" in result
    assert h.activate.call_count == 0
    assert h.clock[0] >= 110.0
    h.start_worker.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["last_reason_code"] in ("mouse_held", "hands_off")
    assert diag["failures"]["guard"] >= 1
    assert diag["inputs"]["total"] == 0


@pytest.mark.parametrize("case", ["cancel_early", "esc_before_activate", "esc_during_grace", "cancel_during_grace"])
def test_esc_and_cancel_abort_always_with_zero_inputs(tmp_path, monkeypatch, case):
    ticks = [0]

    def down_fn(vk):
        if case == "esc_before_activate" and vk == 27:
            return True
        if case == "esc_during_grace" and vk == 27:
            return ticks[0] >= 2
        return False

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        target_seq=[None],
        down_fn=down_fn,
        practice=True,
    )

    if case == "cancel_early":
        h.cancel.set()

    orig_wait = h.cancel.wait

    def counting_wait(delay=0.0):
        ticks[0] += 1
        if case == "cancel_during_grace" and ticks[0] >= 2:
            h.cancel.set()
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", counting_wait)

    result = session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert "중지" in result
    if case in ("cancel_early", "esc_before_activate"):
        assert h.activate.call_count == 0
    else:
        assert h.activate.call_count == 1
    h.start_worker.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["inputs"]["total"] == 0
    if "esc" in case:
        assert diag["reason_code"] == "escape"
        assert diag["failures"]["guard"] >= 1
    else:
        assert diag["reason_code"] == "cancelled"


def test_never_refocuses_after_play_underway(tmp_path, monkeypatch):
    reads = [0]

    def target_fn(target):
        reads[0] += 1
        return target if reads[0] <= 12 else None

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        max_frames=5,
        practice=False,
    )
    monkeypatch.setattr(session.demo, "_target", target_fn)
    waits = [0]
    orig_wait = h.cancel.wait

    def cancel_after_waiting(delay=0.0):
        waits[0] += 1
        if reads[0] > 12 and waits[0] >= 4:
            h.cancel.set()
        return orig_wait(delay)

    monkeypatch.setattr(h.cancel, "wait", cancel_after_waiting)

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=False)

    assert h.activate.call_count >= 1
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["failures"]["focus"] >= 1


def test_empty_stop_flags_from_completed_session_are_consumed(tmp_path, monkeypatch):
    def setup_empty_flags(bot_mock, controller_mock, root):
        bot_mock.STOP_FLAG.touch()
        bot_mock.OVERLAY_STOP_FLAG.touch()
        bot_mock.STREAM_STOP_FLAG.touch()

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        target_seq=[(77, 123, 1.0)],
        extra_setup=setup_empty_flags,
        practice=True,
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert not h.bot.STOP_FLAG.exists()
    assert not h.bot.OVERLAY_STOP_FLAG.exists()
    assert not h.bot.STREAM_STOP_FLAG.exists()
    assert len(h.dispatched) == 1


@pytest.mark.parametrize(
    "case,expected_category",
    [
        ("nonempty_stop_flag", "guard"),
        ("panel_hold", "guard"),
        ("pause_flag", "guard"),
        ("resume_play", "guard"),
        ("resume_recording", "guard"),
        ("mouse_bindings", "bindings"),
        ("worker_fail", "worker"),
        ("overlay_fail", "overlay"),
    ],
)
def test_preflight_and_stale_flag_failures_fail_closed_with_korean_diagnostics(
    tmp_path, monkeypatch, case, expected_category
):
    def setup_case(bot_mock, controller_mock, root):
        if case == "nonempty_stop_flag":
            bot_mock.STOP_FLAG.write_text("EMERGENCY_STOPPED", encoding="utf-8")
        elif case == "panel_hold":
            (controller_mock.ROOT / "panel_hold.flag").touch()
        elif case == "pause_flag":
            bot_mock.PAUSE_FLAG.touch()
        elif case == "resume_play":
            (controller_mock.ROOT / "resume_play.flag").touch()
        elif case == "resume_recording":
            (root / "resume_recording.json").write_text("{}", encoding="utf-8")

    h = _setup_harness(
        tmp_path,
        monkeypatch,
        config_text=_MOUSE_CONFIG if case == "mouse_bindings" else _WASD_CONFIG,
        foreground_seq=[None],
        target_seq=[(77, 123, 1.0)],
        start_worker_ok=(case != "worker_fail"),
        overlay_healthy=(case != "overlay_fail"),
        overlay_poll=(1 if case == "overlay_fail" else None),
        clock_step=(2.0 if case == "overlay_fail" else 0.05),
        extra_setup=setup_case,
        practice=True,
    )

    if case in ("worker_fail", "overlay_fail"):
        waits = [0]
        orig_wait = h.cancel.wait

        def cancel_after_retry(delay=0.0):
            waits[0] += 1
            if waits[0] >= (6 if case == "overlay_fail" else 3):
                h.cancel.set()
            return orig_wait(delay)

        monkeypatch.setattr(h.cancel, "wait", cancel_after_retry)

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    assert h.dispatched == []
    if case not in ("worker_fail", "overlay_fail"):
        assert h.activate.call_count == 0
        h.start_worker.assert_not_called()
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["running"] is False
    assert diag["failures"][expected_category] >= 1
    assert diag["inputs"]["total"] == 0
    assert diag["reason"]


def test_preview_does_not_call_activate_and_sends_no_inputs(tmp_path, monkeypatch):
    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None, (77, 123, 1.0)],
        target_seq=[(77, 123, 1.0)],
        dispatch_action=False,
        preview=True,
        practice=False,
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=True, practice=False)

    assert h.activate.call_count == 0
    h.start_worker.assert_not_called()
    assert h.dispatched == []
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["mode"] == "preview"
    assert diag["inputs"]["total"] == 0


def test_diagnostic_log_is_small_korean_and_contains_no_secrets_or_images(tmp_path, monkeypatch):
    h = _setup_harness(
        tmp_path,
        monkeypatch,
        foreground_seq=[None],
        target_seq=[(77, 123, 1.0)],
        practice=True,
    )

    session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)

    raw = h.status_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < 4096
    diag = json.loads(raw)
    assert any("\uac00" <= ch <= "\ud7a3" for ch in diag["reason"])
    for forbidden in ("AIza", "Bearer ", "token", "data:image", "base64", "password", "WASD_ACTION_KEYS"):
        assert forbidden not in raw
    assert set(diag["failures"]) == {"focus", "bindings", "worker", "overlay", "guard"}
    assert "total" in diag["inputs"] and "frames" in diag["inputs"]
