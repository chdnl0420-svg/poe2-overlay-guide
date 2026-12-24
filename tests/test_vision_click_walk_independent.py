from contextlib import ExitStack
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

_BINDINGS = {
    87: "move_up",
    65: "move_left",
    83: "move_down",
    68: "move_right",
    1: "mouse_left",
    2: "mouse_right",
    32: "dodge",
    81: "skill_5",
}

_HISTORY_TOP_KEYS = {
    "schema_version",
    "session_id",
    "origin",
    "mode",
    "app_version",
    "model_id",
    "running",
    "interrupted",
    "state",
    "stage",
    "stages",
    "started_at",
    "updated_at",
    "ended_at",
    "duration_ms",
    "reason_code",
    "last_reason_code",
    "cancel_reason",
    "failure_category",
    "failures",
    "retries",
    "summary",
    "recoveries",
    "recovery_events",
    "drops",
    "confidence",
    "action_events",
    "action_events_dropped",
    "action_timing",
}


def _solid_frame(value=24):
    return np.full((576, 960, 3), value, dtype=np.uint8)


def _moving_frame(step):
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    val = (30 + (step * 47)) % 220 + 20
    frame[60:400, 460:900] = (val, (val + 60) % 255, (val + 120) % 255)
    return frame


def _make_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    frame_fn=None,
    read_override=None,
    forbidden_mask=None,
    ground_label=False,
    waypoint_dest=False,
    panel_veto_fn=None,
    check_screen_fn=None,
    target_fn=None,
    down_keys_fn=None,
    worker_status_fn=None,
    worker_poll_fn=None,
    clock_step=0.04,
    max_recovery_waits=3,
    opportunity_tracker=None,
    cancel_on_pred=None,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v224-candidate-model"
    candidate.write_bytes(content)
    metrics.write_text(
        json.dumps(
            dict(
                promoted=False,
                sha256=hashlib.sha256(content).hexdigest(),
                train_sessions=["s1"],
                validation_sessions=["s2"],
                validation_frames=120,
                active_frames=50,
                mouse_frames=10,
                attacks=8,
                dodges=2,
                active_accuracy=0.55,
                baseline=0.4,
                attack_precision=0.5,
                attack_recall=0.4,
                dodge_recall=0.2,
                cursor_error=0.25,
                center_error=0.3,
            )
        ),
        encoding="utf-8",
    )
    files = (candidate, metrics)
    baseline = session.demo._flags(files)

    root = tmp_path / "training"
    root.mkdir(parents=True, exist_ok=True)
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    clock = [100.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    recovery_waits = [0]
    source_starts = [0]
    source_closes = [0]
    predictor_resets = [0]
    default_frame = _solid_frame(24)

    def fast_wait(delay=0.0):
        step = max(float(delay or 0.0), 0.05)
        clock[0] += step
        if delay and delay >= 0.04:
            recovery_waits[0] += 1
            if recovery_waits[0] >= max_recovery_waits:
                cancel.set()
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fast_wait)

    class FakeFrames:
        def __init__(self, fg, counter):
            pass

        def start(self):
            source_starts[0] += 1

        def read(self, timeout=0.3, after=None):
            if read_override is not None:
                custom = read_override(timeout, after, frame_seq, pred_seq, clock, cancel)
                if custom is not None:
                    return custom
            if timeout >= 0.2 and pred_seq[0] >= len(pred_list):
                cancel._vision_cancel_reason = "manual_stop"
                cancel.set()
                raise session._Stop(
                    "연습 AI를 중지했습니다.",
                    code="manual_stop",
                    category="",
                    cancel_reason="manual_stop",
                )
            frame_seq[0] += 1
            t = clock[0]
            if after is not None and t <= after:
                t = after + 0.005
                clock[0] = t + 0.005
            cur = frame_fn(frame_seq[0], pred_seq[0], timeout) if frame_fn is not None else default_frame
            return (
                dict(
                    ok=True,
                    gameHwnd=77,
                    cropFallback=False,
                    captureStart=t,
                    frameId=frame_seq[0],
                ),
                cur,
            )

        def close(self):
            source_closes[0] += 1

    worker_proc = Mock()
    worker_proc.pid = 999
    worker_proc.poll.side_effect = lambda: worker_poll_fn(pred_seq[0]) if worker_poll_fn else None
    overlay_proc = Mock()
    overlay_proc.pid = 998
    overlay_proc.poll.return_value = None

    class FakeSession:
        def __init__(self, q):
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.worker = worker_proc
            self.children = []
            self.exit_reason = None

        def watch_escape(self):
            pass

        def start_worker(self, hwnd, pid):
            return True

        def spawn(self, cmd):
            return overlay_proc

        def stop(self, reason=""):
            self.exit_reason = reason
            self.cancelled.set()
            self.stop_event.set()

        def close_children(self):
            pass

    overlay_hb = tmp_path / "overlay_hb.json"
    overlay_hb.touch()
    status_file = tmp_path / "reflex_bot_status.json"
    status_file.touch()
    stream_file = tmp_path / "continuous_stream_status.json"
    stream_file.touch()
    worker_file = tmp_path / "worker.json"
    worker_file.touch()
    now = max(p.stat().st_mtime for p in (overlay_hb, status_file, stream_file)) + 0.01
    written_frame_id = [1]
    cursor_pos = [480, 230]

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action == "status" and worker_status_fn is not None:
            return worker_status_fn(pred_seq[0])
        if action == "mouse_curve" and isinstance(params, dict):
            cursor_pos[0], cursor_pos[1] = params["x"], params["y"]
        if action not in ("status", "shutdown"):
            dispatched.append((action, params))
        if action == "vision_hold":
            return {"ok": True, **params}
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": 0,
        }

    mask_array = (
        forbidden_mask
        if forbidden_mask is not None
        else np.zeros((576, 960), dtype=np.uint8)
    )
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
                forbidden=mask_array,
                waypoint_mask=np.zeros((576, 960), dtype=np.uint8),
            )
        ),
        ground_label_at=Mock(return_value=ground_label),
        waypoint_destination=Mock(return_value=waypoint_dest),
    )

    def fake_read(path):
        if path == worker_file:
            return {"pid": 999}
        if path == overlay_hb:
            return {"pid": 998, "running": True, "ts": now}
        if path in (status_file, stream_file):
            return {
                "pid": os.getpid(),
                "running": True,
                "ts": now,
                "updatedAt": now,
                "frameId": written_frame_id[0],
                "mode": "vision",
            }
        return {}

    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        game_target=Mock(return_value=(77, 123)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
    )

    def fake_predict(frame):
        idx = pred_seq[0]
        pred_seq[0] += 1
        clock[0] += clock_step
        if cancel_on_pred is not None and pred_seq[0] == cancel_on_pred:
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
        raw = pred_list[min(idx, len(pred_list) - 1)]
        return raw(idx, clock) if callable(raw) else raw

    predictor = Mock()
    predictor.predict.side_effect = fake_predict
    predictor.reset.side_effect = lambda: predictor_resets.__setitem__(0, predictor_resets[0] + 1)

    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=False),
        practice_ready=Mock(return_value=True),
    )

    panel_veto = Mock(side_effect=lambda f: panel_veto_fn(f, pred_seq[0]) if panel_veto_fn else False)
    check_screen = Mock(side_effect=lambda b, f: check_screen_fn(b, f, pred_seq[0]) if check_screen_fn else None)
    feedback_inst = Mock()
    feedback_inst.enabled = True
    feedback_inst.legacy = False
    feedback_inst.done = threading.Event()
    feedback_inst._opp_used = 0
    feedback_inst.opportunity_budget = 10
    feedback_inst.epoch = 0
    live_trainer_inst = Mock()

    def fake_executed(action, params, bindings):
        if action == "walk_pulse":
            return ["move_" + d for d in params["direction"].split("+")]
        if action == "press_key":
            key = params["keys"]
            return [bindings[32 if key == "Space" else ord(key)]]
        if action == "click":
            return ["mouse_left" if params["button"] == "left" else "mouse_right"]
        return []

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session, "_cursor_position", lambda: (cursor_pos[0], cursor_pos[1]))
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: down_keys_fn(vk, pred_seq[0]) if down_keys_fn else False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", lambda t: target_fn(t, pred_seq[0]) if target_fn else t)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, None))
    monkeypatch.setattr(session.demo, "_check_screen", check_screen)
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    if opportunity_tracker is not None:
        monkeypatch.setattr(session, "_build_opportunity_tracker", lambda pv: opportunity_tracker)

    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})),
    )

    for name, module in (
        ("controller", controller_mock),
        ("poe2_local_reflex_bot", bot_mock),
        ("vision_actions", vision_actions),
        ("vision_feedback", SimpleNamespace(Feedback=Mock(return_value=feedback_inst), executed=fake_executed)),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=panel_veto))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    return SimpleNamespace(
        root=root,
        history_dir=root / "vision_session_history",
        status_path=root / "vision_session_status.json",
        files=files,
        baseline=baseline,
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        bridge=bridge,
        bot=bot_mock,
        panel_veto=panel_veto,
        check_screen=check_screen,
        predictor=predictor,
        predictor_resets=predictor_resets,
        source_starts=source_starts,
        source_closes=source_closes,
        feedback=feedback_inst,
        clock=clock,
    )


def test_extract_safe_walk_prediction_enforces_selection_binding_safety_and_threshold():
    frame = _solid_frame(24)
    shot = {"client": (0, 0, 960, 576)}

    kept = vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left", "move_up", "move_left"], "cursor": [0.95, 0.95], "confidence": 0.92},
        shot,
        frame,
        _BINDINGS,
    )
    assert kept is not None
    assert kept["keys"] == ["move_up", "move_left"]
    assert kept["confidence"] == 0.92

    kept_conflict = vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left", "mouse_right", "move_down"], "cursor": [0.5, 0.4], "confidence": 0.85},
        shot,
        frame,
        _BINDINGS,
    )
    assert kept_conflict is not None
    assert kept_conflict["keys"] == ["move_down"]

    assert vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        shot,
        frame,
        _BINDINGS,
    ) is None

    assert vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left", "move_up", "move_down"], "cursor": [0.5, 0.4], "confidence": 0.95},
        shot,
        frame,
        _BINDINGS,
    ) is None

    assert vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.69},
        shot,
        frame,
        _BINDINGS,
    ) is None

    missing_up = {k: v for k, v in _BINDINGS.items() if v != "move_up"}
    assert vision_actions.extract_safe_walk_prediction(
        {"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        shot,
        frame,
        missing_up,
    ) is None

    for bad_key in ("inventory", "logout", "chat", "Ctrl", "mouse_x1", "unknown"):
        assert vision_actions.extract_safe_walk_prediction(
            {"keys": ["mouse_left", "move_up", bad_key], "cursor": [0.5, 0.4], "confidence": 0.95},
            shot,
            frame,
            {**_BINDINGS, 70: bad_key},
        ) is None


def test_unsafe_mixed_left_dispatches_safe_wasd_once_and_bypasses_aim_only(tmp_path, monkeypatch):
    forbidden = np.full((576, 960), 255, dtype=np.uint8)
    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left", "move_up", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        forbidden_mask=forbidden,
        ground_label=True,
        waypoint_dest=True,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert [a for a, _ in env.dispatched] == ["vision_hold", "vision_release"]
    owner = env.dispatched[0][1]["owner"]
    assert env.dispatched[0][1] == {"direction": "up+left", "attack": "", "leaseMs": 350, "owner": owner, "seq": 1}
    assert env.dispatched[1][1] == {"owner": owner, "seq": 2}
    env.bot.build_interaction_zones_bgr.assert_not_called()
    env.bot.ground_label_at.assert_not_called()
    env.bot.waypoint_destination.assert_not_called()
    assert env.panel_veto.call_count >= 1
    assert env.check_screen.call_count >= 2

    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    gates = diag["inputs"]["gate_reasons"]
    assert gates.get("unsafe_mixed_left", 0) >= 1
    assert gates.get("wasd_separated", 0) >= 1


def test_mixed_right_keeps_wasd_on_unconfirmed_and_cooldown_without_double_move(tmp_path, monkeypatch):
    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_right", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.93},
            {"keys": ["mouse_right", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.93},
            {"keys": ["mouse_right", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.93},
        ],
        clock_step=0.03,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == [
        ("walk_pulse", {"direction": "left", "holdMs": 110}),
        ("mouse_curve", {"x": 480, "y": 230, "duration": 55}),
        ("click", {"x": 480, "y": 230, "button": "right", "holdMs": 40, "aimed": True}),
        ("walk_pulse", {"direction": "left", "holdMs": 110}),
        ("walk_pulse", {"direction": "left", "holdMs": 110}),
    ]
    assert sum(1 for a, _ in env.dispatched if a == "walk_pulse") == 3
    assert sum(1 for a, _ in env.dispatched if a == "click") == 1

    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    gates = diag["inputs"]["gate_reasons"]
    assert gates.get("click_unconfirmed_first", 0) == 1
    assert gates.get("click_cooldown", 0) == 1
    assert gates.get("wasd_separated", 0) == 2


def test_pure_mouse_left_never_invents_directions(tmp_path, monkeypatch):
    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert all(a != "walk_pulse" for a, _ in env.dispatched)
    assert sum(1 for a, _ in env.dispatched if a == "click") == 1
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["gate_reasons"].get("click_unconfirmed_first", 0) == 1
    assert diag["inputs"]["gate_reasons"].get("click_left_held", 0) == 2


@pytest.mark.parametrize(
    "guard_kind",
    ["focus", "death_menu", "panel", "user_input", "worker_dead", "escape", "cancel"],
)
def test_separated_wasd_never_bypasses_non_aim_guards_and_stops_sticky(tmp_path, monkeypatch, guard_kind):
    user_bumped = [False]

    def status_fn(pseq):
        if guard_kind == "user_input" and pseq >= 1:
            user_bumped[0] = True
            return {"ok": True, "pid": 999, "emergencyStopped": False, "userInputSeq": 1, "userMouseTouchSeq": 0}
        return {"ok": True, "pid": 999, "emergencyStopped": False, "userInputSeq": 0, "userMouseTouchSeq": 0}

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        target_fn=(lambda t, p: None if p >= 1 else t) if guard_kind == "focus" else None,
        check_screen_fn=(
            (lambda b, f, p: (_ for _ in ()).throw(session.demo._End("unsafe_screen", "사망 화면")) if p >= 1 else None)
            if guard_kind == "death_menu"
            else None
        ),
        panel_veto_fn=(lambda f, p: True) if guard_kind == "panel" else None,
        worker_status_fn=status_fn if guard_kind == "user_input" else None,
        worker_poll_fn=(lambda p: 1 if p >= 1 else None) if guard_kind == "worker_dead" else None,
        down_keys_fn=(lambda vk, p: vk == 27 and p >= 1) if guard_kind == "escape" else None,
        cancel_on_pred=1 if guard_kind == "cancel" else None,
        max_recovery_waits=1,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    if guard_kind == "escape":
        assert diag["reason_code"] == "escape"
        assert diag["retries"] == 0
    elif guard_kind == "cancel":
        assert diag["reason_code"] == "manual_stop"
        assert diag["retries"] == 0


def test_credible_no_click_release_breaks_left_latch_when_scene_moves_and_blocks_static_repeat(tmp_path, monkeypatch):
    static_preds = [
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
    ]

    env_static = _make_env(
        tmp_path / "static",
        monkeypatch,
        predictions=static_preds,
        frame_fn=lambda fseq, pseq, timeout: _solid_frame(30),
        clock_step=0.25,
    )
    session.run(env_static.root, env_static.cancel, env_static.statuses.append, preview=False, practice=True)

    assert sum(1 for a, _ in env_static.dispatched if a == "click") == 1
    diag_static = json.loads(env_static.status_path.read_text(encoding="utf-8"))
    gates_static = diag_static["inputs"]["gate_reasons"]
    assert gates_static.get("left_latch_released", 0) >= 1
    assert gates_static.get("click_static_repeat", 0) >= 2

    env_moving = _make_env(
        tmp_path / "moving",
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        ],
        frame_fn=lambda fseq, pseq, timeout: _moving_frame(0 if pseq < 4 else 1),
        clock_step=0.25,
    )
    session.run(env_moving.root, env_moving.cancel, env_moving.statuses.append, preview=False, practice=True)

    assert sum(1 for a, _ in env_moving.dispatched if a == "click") == 2
    diag_moving = json.loads(env_moving.status_path.read_text(encoding="utf-8"))
    assert diag_moving["inputs"]["gate_reasons"].get("left_latch_released", 0) == 1
    assert diag_moving["inputs"]["progress"]["motion_frames"] >= 1


def test_stale_prediction_and_reset_loop_never_break_left_latch_or_allow_static_spam(tmp_path, monkeypatch):
    def stale_idle(idx, clock):
        clock[0] += 0.55
        return {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0}

    prolonged_once = [0]

    def read_with_reset_loop(timeout, after, frame_seq, pred_seq, clock, cancel):
        if timeout >= 0.2 and after is not None and pred_seq[0] == 4 and prolonged_once[0] < 4:
            prolonged_once[0] += 1
            clock[0] += 0.45
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        return None

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            stale_idle,
            stale_idle,
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        ],
        read_override=read_with_reset_loop,
        frame_fn=lambda fseq, pseq, timeout: _solid_frame(40),
        clock_step=0.05,
        max_recovery_waits=10,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert sum(1 for a, _ in env.dispatched if a == "click") == 1
    assert env.predictor_resets[0] >= 2
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["vetoes"].get("prediction_stale", 0) == 2
    assert diag["recoveries"].get("capture_no_frame", 0) >= 1
    assert diag["inputs"]["gate_reasons"].get("left_latch_released", 0) == 0


def test_safe_short_capture_no_frame_gap_preserves_predictor_and_idle_opportunity_without_stale_inference(tmp_path, monkeypatch):
    class FakeOpportunityTracker:
        def __init__(self):
            self._min_sample_interval = 0.05
            self._max_sample_gap = 3.5
            self._episode_emitted = False
            self._move_start = None
            self.observed = []
            self.resets = 0
            self.resets_at_observe = []

        def reset(self):
            self.resets += 1
            self._move_start = None

        def observe(self, frame, t, *, bot, feedback, eligible):
            self.resets_at_observe.append(self.resets)
            self.observed.append(t)
            self._move_start = self._move_start or t
            return None

    tracker = FakeOpportunityTracker()
    gap_reads = [0]

    def read_with_short_gaps(timeout, after, frame_seq, pred_seq, clock, cancel):
        if timeout >= 0.2 and after is not None and pred_seq[0] == 2 and gap_reads[0] < 2:
            gap_reads[0] += 1
            clock[0] += 0.08
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        return None

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        ],
        read_override=read_with_short_gaps,
        opportunity_tracker=tracker,
        clock_step=0.06,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert gap_reads[0] == 2
    assert env.predictor_resets[0] == 1
    assert env.source_starts[0] == 1
    assert env.predictor.predict.call_count == 4
    assert tracker.resets_at_observe == [0] * len(tracker.observed)
    assert len(tracker.observed) >= 3
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["retries"] == 0
    assert diag["inputs"]["gate_reasons"].get("capture_no_frame_gap", 0) == 2
    assert diag["inputs"]["progress"]["short_frame_gaps"] == 2


def test_allow_short_no_frame_gap_vetoes_action_without_resetting_predictor_and_prolonged_gap_recovers(tmp_path, monkeypatch):
    allow_gap_done = [False]
    prolonged_gaps = [0]

    def read_allow_then_prolonged(timeout, after, frame_seq, pred_seq, clock, cancel):
        if timeout < 0.2 and not allow_gap_done[0]:
            allow_gap_done[0] = True
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        if timeout >= 0.2 and after is not None and pred_seq[0] >= 2 and prolonged_gaps[0] < 4:
            prolonged_gaps[0] += 1
            clock[0] += 0.45
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        return None

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        read_override=read_allow_then_prolonged,
        clock_step=0.04,
        max_recovery_waits=10,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert allow_gap_done[0] is True
    assert [a for a, _ in env.dispatched] == ["vision_hold", "vision_release"] * 2
    assert env.predictor_resets[0] >= 2
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["gate_reasons"].get("allow_no_frame_gap", 0) == 1
    assert diag["recoveries"].get("capture_no_frame", 0) >= 1


def test_diagnostics_bounded_status_and_history_preserve_schema_and_progress(tmp_path, monkeypatch):
    preds = []
    for i in range(40):
        if i % 4 == 0:
            preds.append({"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.94})
        elif i % 4 == 1:
            preds.append({"keys": ["move_right"], "cursor": [0.5, 0.4], "confidence": 0.91})
        elif i % 4 == 2:
            preds.append({"keys": ["mouse_right", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.92})
        else:
            preds.append({"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0})

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=preds,
        frame_fn=lambda fseq, pseq, timeout: _moving_frame(pseq // 3),
        clock_step=0.05,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    status_raw = env.status_path.read_text(encoding="utf-8")
    assert len(status_raw.encode("utf-8")) < 4096
    status_data = json.loads(status_raw)
    inputs = status_data["inputs"]
    assert isinstance(inputs["gate_reasons"], dict)
    assert len(inputs["gate_reasons"]) <= 16
    assert isinstance(inputs["recent_actions"], list)
    assert 1 <= len(inputs["recent_actions"]) <= 8
    progress = inputs["progress"]
    assert progress["motion_frames"] >= 1
    assert progress["static_frames"] >= 1
    assert progress["last_move_at_ms"] >= 0
    assert progress["last_motion_at_ms"] >= 0

    history_files = list(env.history_dir.glob("session_*.json"))
    assert len(history_files) == 1
    rec = json.loads(history_files[0].read_text(encoding="utf-8"))
    assert set(rec.keys()) == _HISTORY_TOP_KEYS
    assert isinstance(rec["summary"]["gate_reasons"], dict)
    assert isinstance(rec["summary"]["progress"], dict)
    assert rec["summary"]["progress"]["motion_frames"] >= 1
