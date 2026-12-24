from contextlib import ExitStack
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_actions as real_vision_actions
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


def _make_play_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    vision_actions_module="real",
    write_json_side_effect=None,
    forbidden_mask=None,
    ground_label=False,
    waypoint_dest=False,
    panel_veto_return=False,
    emergency_stopped=False,
    foreground_alive=True,
    clock_step=0.02,
    max_recovery_waits=2,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(b"candidate-bytes")
    metrics.write_text("{}", encoding="utf-8")
    files = (candidate, metrics)
    baseline = session.demo._flags(files)

    root = tmp_path / "training"
    root.mkdir(exist_ok=True)
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    clock = [100.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    fake_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    recovery_waits = [0]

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
            pass

        def read(self, timeout=0.3, after=None):
            if timeout >= 0.2 and pred_seq[0] >= len(pred_list):
                cancel.set()
                raise session._Stop("연습 AI를 중지했습니다.", code="cancelled", category="")
            frame_seq[0] += 1
            t = clock[0]
            if after is not None and t <= after:
                t = after + 0.005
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

        def close(self):
            pass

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

    def fake_write_json(path, data):
        if write_json_side_effect is not None:
            res = write_json_side_effect(path, data)
            if res is False:
                return False
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action not in ("status", "shutdown"):
            dispatched.append((action, params))
        if action == "vision_hold":
            return {"ok": True, **params}
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": emergency_stopped if pred_seq[0] >= 1 else False,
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
        return pred_list[min(idx, len(pred_list) - 1)]

    predictor = Mock()
    predictor.predict.side_effect = fake_predict
    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=False),
        practice_ready=Mock(return_value=True),
    )

    def fake_target(target):
        if not foreground_alive and pred_seq[0] >= 1:
            return None
        return target

    panel_veto = Mock(return_value=panel_veto_return)
    check_screen = Mock()
    feedback_inst = Mock()
    live_trainer_inst = Mock()

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(real_vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", fake_target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (fake_frame, None))
    monkeypatch.setattr(session.demo, "_check_screen", check_screen)
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})),
    )

    va_mod = real_vision_actions if vision_actions_module == "real" else vision_actions_module

    for name, module in (
        ("controller", controller_mock),
        ("poe2_local_reflex_bot", bot_mock),
        ("vision_actions", va_mod),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=Mock(return_value=feedback_inst),
                executed=Mock(return_value=["move_up"]),
            ),
        ),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=panel_veto))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    return SimpleNamespace(
        root=root,
        files=files,
        baseline=baseline,
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        bridge=bridge,
        bot=bot_mock,
        panel_veto=panel_veto,
        check_screen=check_screen,
        status_path=root / "vision_session_status.json",
    )


def _run_play(env, *, expect_cancel=True):
    with ExitStack() as stack:
        try:
            session._play(
                stack,
                env.root,
                env.cancel,
                env.statuses.append,
                False,
                env.bridge,
                env.files,
                env.baseline,
                practice=True,
            )
        except session._Stop as exc:
            if not (expect_cancel and exc.code == "cancelled"):
                raise


def test_stream_status_write_failure_explicit_code_detail_and_zero_inputs(tmp_path, monkeypatch):
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        write_json_side_effect=lambda path, data: False if path.name == "continuous_stream_status.json" else True,
        max_recovery_waits=1,
    )

    _run_play(env)

    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["last_reason_code"] == "stream_status_write_failed"
    assert diag["detail"] == "continuous_stream_status.json"
    assert diag["recoveries"].get("stream_status_write_failed", 0) >= 1
    assert diag["inputs"]["frames"] == 1
    assert diag["inputs"]["predictions"] == 0
    assert diag["inputs"]["total"] == 0
    assert any("\uac00" <= ch <= "\ud7a3" for ch in diag["last_reason"])


def test_status_write_failure_explicit_code_detail_and_zero_inputs(tmp_path, monkeypatch):
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        write_json_side_effect=lambda path, data: False if path.name == "reflex_bot_status.json" else True,
        max_recovery_waits=1,
    )

    _run_play(env)

    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["last_reason_code"] == "status_write_failed"
    assert diag["detail"] == "reflex_bot_status.json"
    assert diag["recoveries"].get("status_write_failed", 0) >= 1
    assert diag["inputs"]["frames"] == 1
    assert diag["inputs"]["predictions"] == 1
    assert diag["inputs"]["total"] == 0
    assert any("\uac00" <= ch <= "\ud7a3" for ch in diag["last_reason"])


def test_pure_wasd_without_mouse_curve_skips_clear_aim_but_keeps_all_guards(tmp_path, monkeypatch):
    forbidden = np.full((576, 960), 255, dtype=np.uint8)
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up", "move_left"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        forbidden_mask=forbidden,
        ground_label=True,
        waypoint_dest=True,
    )

    _run_play(env)

    assert [action for action, _ in env.dispatched] == ["vision_hold", "vision_release"]
    env.bot.build_interaction_zones_bgr.assert_not_called()
    env.bot.ground_label_at.assert_not_called()
    env.bot.waypoint_destination.assert_not_called()
    assert env.panel_veto.call_count >= 1
    assert env.check_screen.call_count >= 2


@pytest.mark.parametrize("guard_kind", ["panel", "emergency", "foreground"])
def test_pure_wasd_never_skips_panel_emergency_or_foreground_guards(tmp_path, monkeypatch, guard_kind):
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        panel_veto_return=(guard_kind == "panel"),
        emergency_stopped=(guard_kind == "emergency"),
        foreground_alive=(guard_kind != "foreground"),
        max_recovery_waits=1,
    )

    if guard_kind == "emergency":
        with pytest.raises(session._Stop) as exc_info:
            _run_play(env, expect_cancel=False)
        assert exc_info.value.code == "emergency_stop"
    else:
        _run_play(env)
        diag = json.loads(env.status_path.read_text(encoding="utf-8"))
        expected = "panel_veto" if guard_kind == "panel" else "focus_lost"
        assert diag["recoveries"].get(expected, 0) >= 1

    assert env.dispatched == []


def test_pure_wasd_with_mouse_curve_still_enforces_clear_aim(tmp_path, monkeypatch):
    forbidden = np.full((576, 960), 255, dtype=np.uint8)
    actions_inst = Mock()

    def step_with_mouse_curve(prediction, *, shot, frame, bindings, allow, worker):
        if allow() is not True:
            return False
        if worker("mouse_curve", {"x": 480, "y": 230, "duration": 55}).get("ok") is not True:
            return False
        return worker("walk_pulse", {"direction": "up", "holdMs": 110}).get("ok") is True

    actions_inst.step.side_effect = step_with_mouse_curve
    va_mod = SimpleNamespace(
        VisionActions=Mock(return_value=actions_inst),
        _point=Mock(return_value={"x": 480, "y": 230}),
        _plan=Mock(return_value=[("walk_pulse", {"direction": "up", "holdMs": 110}, None, 0)]),
        is_walk_only=Mock(return_value=True),
        drop_reason=Mock(return_value=""),
    )
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        vision_actions_module=va_mod,
        forbidden_mask=forbidden,
    )

    _run_play(env)

    assert env.bot.build_interaction_zones_bgr.call_count >= 1
    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["vetoes"].get("aim_forbidden_zone", 0) >= 1


def test_non_walk_action_still_runs_clear_aim_in_allow(tmp_path, monkeypatch):
    forbidden = np.full((576, 960), 255, dtype=np.uint8)
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up", "skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        forbidden_mask=forbidden,
    )

    _run_play(env)

    assert env.bot.build_interaction_zones_bgr.call_count >= 1
    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["vetoes"].get("aim_forbidden_zone", 0) >= 1


def test_mocks_missing_is_walk_only_and_drop_reason_remain_compatible(tmp_path, monkeypatch):
    actions_inst = Mock()

    def step_walk(prediction, *, shot, frame, bindings, allow, worker):
        assert allow() is True
        worker("walk_pulse", {"direction": "up", "holdMs": 110})
        return True

    actions_inst.step.side_effect = step_walk
    point_mock = Mock(side_effect=[None, {"x": 480, "y": 230}, {"x": 480, "y": 230}, {"x": 480, "y": 230}])
    plan_mock = Mock(side_effect=[None, [("walk_pulse", {"direction": "up", "holdMs": 110}, None, 0)]])
    legacy_va = SimpleNamespace(
        VisionActions=Mock(return_value=actions_inst),
        _point=point_mock,
        _plan=plan_mock,
    )
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        vision_actions_module=legacy_va,
    )

    _run_play(env)

    assert [action for action, _ in env.dispatched] == ["walk_pulse"]
    assert env.bot.build_interaction_zones_bgr.call_count == 1
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["drops"]["invalid_point"] == 1
    assert diag["inputs"]["drops"]["empty_keys"] == 1
    assert diag["inputs"]["drops"]["invalid_plan"] == 1
    assert diag["inputs"]["total"] == 1


def test_drop_reason_click_gate_and_cooldown_tracked_in_session_diag(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "_cursor_position", lambda: (480, 230))
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.4},
            {"keys": ["skill_5"], "cursor": [0.85, 0.4], "confidence": 0.95},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        clock_step=0.02,
    )

    _run_play(env)

    assert [action for action, _ in env.dispatched] == ["mouse_curve", "click"]
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    drops = diag["inputs"]["drops"]
    assert drops["low_confidence"] == 1
    assert drops["cursor_bounds"] == 1
    assert drops["empty_keys"] == 1
    assert drops["click_gate"] == 1
    assert drops["cooldown"] == 1
    assert diag["inputs"]["predictions"] == 6
    assert diag["inputs"]["total"] == 2
    assert set(diag["failures"]) == {"focus", "bindings", "worker", "overlay", "guard"}
    assert "actions" in diag["inputs"] and "frames" in diag["inputs"]


def test_point_and_plan_preserved_with_drop_reason(tmp_path, monkeypatch):
    actions_inst = Mock()
    point_mock = Mock(side_effect=[None, {"x": 480, "y": 230}, {"x": 480, "y": 230}])
    plan_mock = Mock(side_effect=[None, [("walk_pulse", {"direction": "up", "holdMs": 110}, None, 0)]])
    drop_mock = Mock(side_effect=["", "", "cursor_masked"])
    va_mod = SimpleNamespace(
        VisionActions=Mock(return_value=actions_inst),
        _point=point_mock,
        _plan=plan_mock,
        is_walk_only=Mock(return_value=True),
        drop_reason=drop_mock,
    )
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        vision_actions_module=va_mod,
    )

    _run_play(env)

    assert point_mock.call_count == 3
    assert plan_mock.call_count == 2
    actions_inst.step.assert_not_called()
    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["drops"] == {
        "invalid_point": 1,
        "invalid_plan": 1,
        "cursor_masked": 1,
    }


def test_drop_reason_counts_are_bounded_and_sanitized_in_diag_json(tmp_path, monkeypatch):
    reasons = [f"reason_{i}" for i in range(25)] + [
        "AIzaSySecretKey1234567890",
        "Bearer secret_token_value",
        "data:image/png;base64,AAAA",
        "password=topsecret",
        "WASD_ACTION_KEYS=87",
        "x" * 120,
    ]
    drop_iter = iter(reasons)
    actions_inst = Mock()
    va_mod = SimpleNamespace(
        VisionActions=Mock(return_value=actions_inst),
        _point=Mock(return_value={"x": 480, "y": 230}),
        _plan=Mock(return_value=True),
        is_walk_only=Mock(return_value=False),
        drop_reason=Mock(side_effect=lambda *args: next(drop_iter)),
    )
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}] * len(reasons),
        vision_actions_module=va_mod,
        clock_step=0.01,
    )

    _run_play(env)

    raw = env.status_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < 4096
    for forbidden in ("AIza", "Bearer ", "token", "data:image", "base64", "password", "WASD_ACTION_KEYS"):
        assert forbidden not in raw
    diag = json.loads(raw)
    drops = diag["inputs"]["drops"]
    assert len(drops) <= 16
    assert sum(drops.values()) == len(reasons)
    assert drops.get("other", 0) >= 1
    assert all(len(key) <= 32 for key in drops)


def test_worker_cooldown_response_records_single_cooldown_drop_without_fatal_stop(tmp_path, monkeypatch):
    env = _make_play_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )
    walk_calls = [0]

    def worker_with_first_cooldown(action, params=None, timeout=None):
        if action == "vision_release":
            env.dispatched.append((action, params))
        if action == "vision_hold":
            walk_calls[0] += 1
            if walk_calls[0] == 1:
                return {"ok": False, "error": "COOLDOWN"}
            env.dispatched.append((action, params))
            return {"ok": True, **params}
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": 0,
        }

    env.bot.call_worker.side_effect = worker_with_first_cooldown

    _run_play(env)

    assert [action for action, _ in env.dispatched] == ["vision_release", "vision_hold", "vision_release"]
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["drops"].get("cooldown") == 1
    assert diag["inputs"]["total"] == 1
    assert diag["reason_code"] == "cancelled"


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

