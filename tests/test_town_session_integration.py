from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_actions
from play_runtime import vision_session as session
from play_runtime import vision_town_control as vtc
from play_runtime import vision_town_goal as vtg

_REAL_BUILD_LIVENESS = session._build_liveness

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

_RAW_STATUS_PATTERNS = (
    re.compile(r"\b(?:mouse_left|mouse_right|move_up|move_down|move_left|move_right|town_move|waypoint_open|waypoint_select)\b"),
    re.compile(r"\[\s*(?:'|\")"),
    re.compile(r"\[\s*\d+\.\d+\s*,"),
    re.compile(r"\b\d{1,3}%"),
)


def _textured_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(576, 960, 3), dtype=np.uint8)


def _solid_frame(value: int = 28) -> np.ndarray:
    return np.full((576, 960, 3), value, dtype=np.uint8)


def _log_line(ts: float, message: str, *, pid: int = 4321) -> str:
    stamp = datetime.fromtimestamp(ts).strftime("%Y/%m/%d %H:%M:%S")
    return f"{stamp} 12345678 abc [INFO KakaoClient {pid}] : {message}"


def _assert_clean_korean_statuses(statuses, *, forbidden=()):
    assert statuses
    for msg in statuses:
        for pat in _RAW_STATUS_PATTERNS:
            assert pat.search(msg) is None, msg
        for bad in forbidden:
            assert bad not in msg, msg


def _create_verified_town_artifact(
    artifact_dir: Path,
    *,
    passed: bool = True,
    tamper_model: bool = False,
) -> tuple[Path, str, str]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.pt"
    model_bytes = b"independent-town-model-v228"
    model_path.write_bytes(model_bytes)
    sha = hashlib.sha256(model_bytes).hexdigest()
    if tamper_model:
        model_path.write_bytes(b"tampered-town-model-bytes")
    exam_id = hashlib.sha256(b"independent-town-heldout-exam-v228").hexdigest()
    payload = {
        "version": 1,
        "status": "passed" if passed else "failed",
        "passed": passed,
        "exam_id": exam_id,
        "model_path": "model.pt",
        "model_sha256": sha,
        "splits": {
            "disjoint_by_complete_sessions": True,
            "disjoint_frame_hashes_verified": True,
        },
        "heldout": {
            "independent": True,
            "disjoint": True,
            "passed": passed,
            "n": 80,
            "accuracy": 0.94,
        },
    }
    (artifact_dir / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return artifact_dir, sha, exam_id


class _FakeHeaders:
    def __init__(self, panels=None):
        self.visible_panels = set(panels or ())


def _make_town_env(
    tmp_path: Path,
    monkeypatch,
    *,
    max_main_frames: int = 18,
    log_lines: list[str] | None = None,
    goal_payload: dict | None = None,
    artifact_kwargs: dict | None = None,
    gate_config: vtc.TownControlConfig | None = None,
    infer_fn=None,
    waypoint_name_fn=None,
    waypoint_map_fn=None,
    checkpoint_map_fn=None,
    detect_headers_fn=None,
    ocr_reader_fn=None,
    prohibited_ui_fn=None,
    check_screen_fn=None,
    panel_veto_fn=None,
    frame_fn=None,
    field_predictions=None,
    down_keys_fn=None,
    target_fg_fn=None,
    on_frame_fn=None,
    clock_step: float = 0.04,
    wall_start: float = 1_700_000_100.0,
    process_create_time: float = 1_700_000_000.0,
    target_pid: int = 4321,
    max_recovery_waits: int = 2,
    practice: bool = True,
    actions_instance=None,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v228-field-candidate"
    candidate.write_bytes(content)
    metrics.write_text(
        json.dumps(
            dict(
                promoted=not practice,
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

    root = tmp_path / "training"
    root.mkdir(parents=True, exist_ok=True)
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    log_file = tmp_path / "KakaoClient.txt"
    initial_lines = (
        log_lines
        if log_lines is not None
        else [_log_line(wall_start - 5.0, "지구라트 야영지에 진입했습니다.", pid=target_pid)]
    )
    log_file.write_text("\n".join(initial_lines) + "\n", encoding="utf-8")
    (tmp_path / "user_state.json").write_text(
        json.dumps({"log_path": str(log_file)}, ensure_ascii=False),
        encoding="utf-8",
    )

    if goal_payload is not None:
        vtg.publish_goal(root, goal_payload)

    artifact_dir, town_sha, town_exam_id = _create_verified_town_artifact(
        tmp_path / "town_artifact",
        **(artifact_kwargs or {}),
    )

    clock = [100.0]
    wall = [float(wall_start)]
    cancel = threading.Event()
    statuses: list[str] = []
    dispatched: list[tuple[str, dict]] = []
    frame_seq = [0]
    main_reads = [0]
    pred_seq = [0]
    recovery_waits = [0]
    activate_calls = [0]
    validate_calls: list[dict] = []
    ack_calls: list[dict] = []

    def advance_clocks(delta: float):
        clock[0] += delta
        wall[0] += delta

    def fast_wait(delay: float = 0.0):
        step = max(float(delay or 0.0), 0.05)
        advance_clocks(step)
        if delay and delay >= 0.04:
            recovery_waits[0] += 1
            if recovery_waits[0] >= max_recovery_waits:
                cancel._vision_cancel_reason = "manual_stop"
                cancel.set()
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fast_wait)

    def _default_infer(adir, frame_bgr, current_zone, target_zone, *, kind):
        if kind == "town_move":
            return {
                "kind": "town_move",
                "zone": current_zone,
                "target": target_zone,
                "actions": ["move_up", "move_right"],
                "cursor": None,
                "confidence": 0.91,
                "model_sha256": town_sha,
                "exam_id": town_exam_id,
            }
        if kind == "waypoint_open":
            return {
                "kind": "waypoint_open",
                "zone": current_zone,
                "target": target_zone,
                "actions": ["mouse_left"],
                "cursor": [700 / 960.0, 250 / 576.0],
                "confidence": 0.93,
                "model_sha256": town_sha,
                "exam_id": town_exam_id,
            }
        return {
            "kind": "waypoint_select",
            "zone": current_zone,
            "target": target_zone,
            "actions": ["mouse_left"],
            "cursor": [320 / 960.0, 260 / 576.0],
            "confidence": 0.95,
            "model_sha256": town_sha,
            "exam_id": town_exam_id,
        }

    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=artifact_dir,
        log_path=log_file,
        config=gate_config,
        infer_fn=infer_fn or _default_infer,
        read_goal_fn=vtg.read_goal,
        waypoint_name_fn=waypoint_name_fn or (lambda f: None),
        waypoint_map_fn=waypoint_map_fn or (lambda f: False),
        checkpoint_map_fn=checkpoint_map_fn or (lambda f: False),
        detect_headers_fn=detect_headers_fn or (lambda f: _FakeHeaders()),
        ocr_reader_fn=ocr_reader_fn or (lambda p: []),
        prohibited_ui_fn=prohibited_ui_fn or (lambda f: ()),
    )

    real_validate = gate.validate
    real_ack = gate.acknowledge

    def tracked_validate(decision, **kwargs):
        res = real_validate(decision, **kwargs)
        validate_calls.append(
            {
                "kind": getattr(decision, "kind", ""),
                "frame_id": kwargs.get("frame_id"),
                "allow": res.allow,
                "reason": res.reason,
                "decision_id": getattr(decision, "decision_id", ""),
            }
        )
        return res

    def tracked_ack(decision, **kwargs):
        res = real_ack(decision, **kwargs)
        ack_calls.append(
            {
                "kind": getattr(decision, "kind", ""),
                "dispatched": kwargs.get("dispatched"),
                "error": kwargs.get("error", ""),
                "state": str(res.state),
                "reason": res.reason,
            }
        )
        return res

    gate.validate = tracked_validate
    gate.acknowledge = tracked_ack

    class FakeFrames:
        def __init__(self, fg, counter):
            pass

        def start(self):
            pass

        def read(self, timeout=0.3, after=None):
            is_main = timeout >= 0.2
            if is_main:
                if main_reads[0] >= max_main_frames:
                    cancel._vision_cancel_reason = "manual_stop"
                    cancel.set()
                    raise session._Stop(
                        "연습 AI를 중지했습니다.",
                        code="manual_stop",
                        category="",
                        cancel_reason="manual_stop",
                    )
                main_reads[0] += 1
            frame_seq[0] += 1
            if on_frame_fn is not None:
                on_frame_fn(frame_seq[0], main_reads[0], is_main, clock, wall, log_file, cancel)
            advance_clocks(clock_step if is_main else 0.02)
            t = clock[0]
            if after is not None and t <= after:
                delta = (after - t) + 0.005
                advance_clocks(delta)
                t = clock[0]
            advance_clocks(0.005)
            cur = (
                frame_fn(frame_seq[0], main_reads[0], is_main)
                if frame_fn is not None
                else _textured_frame(100 + frame_seq[0])
            )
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
    written_frame_id = [1]
    cursor_pos = [480, 230]

    def _refresh_hb_mtimes():
        for p in (overlay_hb, status_file, stream_file):
            os.utime(p, (wall[0] - 0.05, wall[0] - 0.05))

    _refresh_hb_mtimes()

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        _refresh_hb_mtimes()
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action == "mouse_curve" and isinstance(params, dict):
            cursor_pos[0], cursor_pos[1] = params["x"], params["y"]
        if action not in ("status", "shutdown"):
            dispatched.append((action, dict(params or {})))
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": 0,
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
                forbidden=np.zeros((576, 960), dtype=np.uint8),
                waypoint_mask=np.zeros((576, 960), dtype=np.uint8),
            )
        ),
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
    )

    def fake_read(path):
        _refresh_hb_mtimes()
        if path == worker_file:
            return {"pid": 999}
        if path == overlay_hb:
            return {"pid": 998, "running": True, "ts": wall[0]}
        if path in (status_file, stream_file):
            return {
                "pid": os.getpid(),
                "running": True,
                "ts": wall[0],
                "updatedAt": wall[0],
                "frameId": written_frame_id[0],
                "mode": "vision",
            }
        return {}

    controller_mock = SimpleNamespace(
        ROOT=tmp_path / "play",
        read=fake_read,
        game_target=Mock(return_value=(77, target_pid)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
    )

    pred_list = list(field_predictions or [{"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}])

    def fake_predict(frame):
        idx = pred_seq[0]
        pred_seq[0] += 1
        raw = pred_list[min(idx, len(pred_list) - 1)]
        return raw(idx, clock, wall) if callable(raw) else raw

    predictor = Mock()
    predictor.predict.side_effect = fake_predict
    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=not practice),
        practice_ready=Mock(return_value=practice),
    )

    panel_veto = Mock(side_effect=lambda f: panel_veto_fn(f, frame_seq[0]) if panel_veto_fn else False)
    check_screen = Mock(side_effect=lambda b, f: check_screen_fn(b, f, frame_seq[0]) if check_screen_fn else None)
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
    monkeypatch.setattr(session.time, "time", lambda: wall[0])
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session, "_cursor_position", lambda: (cursor_pos[0], cursor_pos[1]))
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session, "_process_create_time", lambda p: process_create_time)
    monkeypatch.setattr(session, "_build_town_gate", lambda **kw: gate)
    monkeypatch.setattr(session, "_activate_game", lambda c: (activate_calls.__setitem__(0, activate_calls[0] + 1), (77, target_pid, process_create_time))[1])
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: down_keys_fn(vk, frame_seq[0], main_reads[0]) if down_keys_fn else False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, target_pid, process_create_time))
    monkeypatch.setattr(
        session.demo,
        "_target",
        lambda t: (t if (target_fg_fn(frame_seq[0], main_reads[0]) if target_fg_fn else True) else None),
    )
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, None))
    monkeypatch.setattr(session.demo, "_check_screen", check_screen)
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    from play_runtime.vision_liveness import LivenessConfig, Win32ProbeResult

    def fake_win32_probe(hwnd, pid, pct=None):
        if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
            return Win32ProbeResult(False, False, None, "invalid_target")
        return Win32ProbeResult(True, True, False, "")

    def wrapped_build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
        return _REAL_BUILD_LIVENESS(
            root=root,
            controller=controller,
            config=config or LivenessConfig(frozen_screen_sec=3600.0, no_frame_timeout_sec=3600.0),
            log_path=tmp_path / "__missing_liveness_log__.txt",
            win32_probe=win32_probe or fake_win32_probe,
        )

    monkeypatch.setattr(session, "_build_liveness", wrapped_build_liveness)
    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})),
    )

    actions_mod = vision_actions
    if actions_instance is not None:
        actions_mod = SimpleNamespace(
            VisionActions=Mock(return_value=actions_instance),
            _point=vision_actions._point,
            _plan=vision_actions._plan,
            is_walk_only=vision_actions.is_walk_only,
            drop_reason=vision_actions.drop_reason,
            extract_safe_walk_prediction=vision_actions.extract_safe_walk_prediction,
            attach_town_permit=vision_actions.attach_town_permit,
            clear_town_permit=vision_actions.clear_town_permit,
        )

    for name, module in (
        ("controller", controller_mock),
        ("poe2_local_reflex_bot", bot_mock),
        ("vision_actions", actions_mod),
        ("vision_feedback", SimpleNamespace(Feedback=Mock(return_value=feedback_inst), executed=fake_executed)),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=panel_veto))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
    ):
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", module)
        monkeypatch.setattr(play_runtime, name, module, raising=False)

    return SimpleNamespace(
        root=root,
        log_file=log_file,
        status_path=root / "vision_session_status.json",
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        gate=gate,
        validate_calls=validate_calls,
        ack_calls=ack_calls,
        activate_calls=activate_calls,
        clock=clock,
        wall=wall,
        town_sha=town_sha,
        town_exam_id=town_exam_id,
    )


def test_full_town_sequence_move_open_select_transition_and_resume_field(tmp_path, monkeypatch):
    wall_start = 1_700_000_100.0
    world = {
        "wp_point": None,
        "wp_map": False,
        "headers": set(),
        "ocr": [],
        "loading": False,
        "transitioned": False,
    }

    def check_screen(bot, frame, fseq):
        if world["loading"]:
            raise session.demo._End("unsafe_screen", "HUD 미감지")
        if world["wp_map"]:
            raise session.demo._End("unsafe_screen", "메뉴 또는 패널")

    def on_frame(fseq, mreads, is_main, clock, wall, log_file, cancel):
        if not is_main:
            return
        # Stage transitions driven by actual dispatched commands (not arbitrary frame guesses)
        if any(a == "walk_pulse" for a, _ in env.dispatched) and not world["wp_map"] and not world["transitioned"]:
            world["wp_point"] = (700, 250)
        clicks = [p for a, p in env.dispatched if a == "click" and p.get("button") == "left"]
        if len(clicks) == 1 and not world["wp_map"] and not world["transitioned"]:
            world["wp_point"] = None
            world["wp_map"] = True
            world["headers"] = {"waypoint"}
            world["ocr"] = [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}]
            clock[0] += 0.8
            wall[0] += 0.8
        elif len(clicks) == 2 and not world["transitioned"]:
            if not world["loading"]:
                world["wp_map"] = False
                world["headers"] = set()
                world["ocr"] = []
                world["loading"] = True
            else:
                world["loading"] = False
                world["transitioned"] = True
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(_log_line(wall[0] + 0.01, "밀림 유적에 진입했습니다.") + "\n")
                clock[0] += 0.6
                wall[0] += 0.6

    env = _make_town_env(
        tmp_path,
        monkeypatch,
        max_main_frames=14,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        gate_config=vtc.TownControlConfig(click_lockout_sec=0.5, select_lockout_sec=3.0),
        waypoint_name_fn=lambda f: world["wp_point"],
        waypoint_map_fn=lambda f: world["wp_map"],
        detect_headers_fn=lambda f: _FakeHeaders(world["headers"]),
        ocr_reader_fn=lambda p: list(world["ocr"]),
        check_screen_fn=check_screen,
        # panel_veto returns True ONLY on the waypoint map panel; must still stay strict elsewhere
        panel_veto_fn=lambda f, fseq: world["wp_map"],
        on_frame_fn=on_frame,
        field_predictions=[{"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    # 1. Learned WASD town_move executed
    assert ("walk_pulse", {"direction": "up+right", "holdMs": 110}) in env.dispatched
    # 2. waypoint_open executed at (700, 250) and waypoint_select at (320, 260)
    left_clicks = [p for a, p in env.dispatched if a == "click" and p.get("button") == "left"]
    assert len(left_clicks) == 2
    assert (left_clicks[0]["x"], left_clicks[0]["y"]) == (700, 250)
    assert (left_clicks[1]["x"], left_clicks[1]["y"]) == (320, 260)
    # 3. Validate ran before mouse_curve AND again on a strictly newer frame after mouse_curve before click!
    open_vals = [v for v in env.validate_calls if v["kind"] == "waypoint_open"]
    select_vals = [v for v in env.validate_calls if v["kind"] == "waypoint_select"]
    assert len(open_vals) == 2 and open_vals[1]["frame_id"] > open_vals[0]["frame_id"]
    assert len(select_vals) == 2 and select_vals[1]["frame_id"] > select_vals[0]["frame_id"]
    assert all(v["allow"] for v in open_vals + select_vals)
    # 4. gate.acknowledge recorded all 3 dispatched outcomes
    assert [(a["kind"], a["dispatched"]) for a in env.ack_calls] == [
        ("town_move", True),
        ("waypoint_open", True),
        ("waypoint_select", True),
    ]
    # 5. After confirmed zone log transition, normal field play resumed (skill_5 -> Q)
    assert any(a == "press_key" and p.get("keys") == "Q" for a, p in env.dispatched)
    # 6. Clean concise Korean statuses
    _assert_clean_korean_statuses(env.statuses, forbidden=(str(tmp_path), "KakaoClient.txt"))
    assert any("밀림 유적" in s and "진입 확인" in s for s in env.statuses)


def test_post_movement_validation_rejection_blocks_click_and_acknowledges_abort(tmp_path, monkeypatch):
    wall_start = 1_700_000_100.0
    world = {"wp_point": (700, 250), "extra_ui": ()}

    def on_frame(fseq, mreads, is_main, clock, wall, log_file, cancel):
        # Right after mouse_curve executes (before click allow()), simulate vendor/inventory popup appearing!
        if not is_main and any(a == "mouse_curve" for a, _ in env.dispatched):
            world["extra_ui"] = ("vendor",)

    env = _make_town_env(
        tmp_path,
        monkeypatch,
        max_main_frames=3,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        waypoint_name_fn=lambda f: world["wp_point"],
        prohibited_ui_fn=lambda f: world["extra_ui"],
        on_frame_fn=on_frame,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    # mouse_curve ran after validate #1, then validate #2 rejected due to vendor UI -> ZERO clicks!
    assert any(a == "mouse_curve" for a, _ in env.dispatched)
    assert not any(a == "click" for a, _ in env.dispatched)
    open_vals = [v for v in env.validate_calls if v["kind"] == "waypoint_open"]
    assert len(open_vals) == 2
    assert open_vals[0]["allow"] is True
    assert open_vals[1]["allow"] is False
    assert open_vals[1]["reason"] == "prohibited_ui_open"
    assert env.ack_calls and env.ack_calls[0]["dispatched"] is False
    assert env.gate.state != vtc.TownState.AWAITING_WAYPOINT_MAP
    _assert_clean_korean_statuses(env.statuses)


def test_wrong_destination_holds_idle_without_clicking_or_field_fallback(tmp_path, monkeypatch):
    wall_start = 1_700_000_100.0
    world = {
        "wp_map": True,
        "headers": {"waypoint"},
        "ocr": [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}],
        "wrong_logged": False,
    }

    def on_frame(fseq, mreads, is_main, clock, wall, log_file, cancel):
        if not is_main:
            return
        if any(a == "click" for a, _ in env.dispatched) and not world["wrong_logged"]:
            world["wrong_logged"] = True
            world["wp_map"] = False
            world["headers"] = set()
            world["ocr"] = []
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(_log_line(wall[0] + 0.01, "독액 지하실에 진입했습니다.") + "\n")
            clock[0] += 0.6
            wall[0] += 0.6

    env = _make_town_env(
        tmp_path,
        monkeypatch,
        max_main_frames=8,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        waypoint_map_fn=lambda f: world["wp_map"],
        detect_headers_fn=lambda f: _FakeHeaders(world["headers"]),
        ocr_reader_fn=lambda p: list(world["ocr"]),
        on_frame_fn=on_frame,
        field_predictions=[{"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.99}],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    # Exactly 1 waypoint_select click occurred, then wrong destination logged -> ZERO field skills or further clicks!
    assert sum(1 for a, _ in env.dispatched if a == "click") == 1
    assert not any(a == "press_key" for a, _ in env.dispatched)
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["gate_reasons"].get("town_unexpected_zone", 0) >= 1
    assert any("예상 외 구역" in s and "독액 지하실" in s for s in env.statuses)
    _assert_clean_korean_statuses(env.statuses)


@pytest.mark.parametrize(
    "case_name,goal_override,artifact_kwargs,expected_fragment",
    [
        ("missing_goal", None, {}, "목적지 없음"),
        (
            "stale_goal_deleted_by_reader",
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "target": "밀림 유적",
                "quest_target": "실버피스트",
                "observed_at": 1_699_999_900.0,
            },
            {},
            "목적지 없음",
        ),
        (
            "stale_goal_rejected_by_gate",
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "target": "밀림 유적",
                "quest_target": "실버피스트",
                "observed_at": 1_700_000_065.0,
            },
            {},
            "목표 미확정",
        ),
        (
            "tampered_model_sha",
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "target": "밀림 유적",
                "quest_target": "실버피스트",
                "observed_at": 1_700_000_099.0,
            },
            {"tamper_model": True},
            "모델 미준비",
        ),
        (
            "failed_heldout_eval",
            {
                "version": 1,
                "zone": "지구라트 야영지",
                "target": "밀림 유적",
                "quest_target": "실버피스트",
                "observed_at": 1_700_000_099.0,
            },
            {"passed": False},
            "모델 미준비",
        ),
    ],
)
def test_unready_goal_or_model_keeps_idle_without_clicking(
    tmp_path,
    monkeypatch,
    case_name,
    goal_override,
    artifact_kwargs,
    expected_fragment,
):
    wall_start = 1_700_000_100.0
    infer_calls = []

    env = _make_town_env(
        tmp_path / case_name,
        monkeypatch,
        max_main_frames=4,
        wall_start=wall_start,
        goal_payload=None,
        artifact_kwargs=artifact_kwargs,
        infer_fn=lambda *a, **kw: infer_calls.append(True) or None,
        field_predictions=[{"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99}],
    )
    if goal_override is not None:
        (env.root / vtg.TOWN_GOAL_FILENAME).write_text(
            json.dumps(goal_override, ensure_ascii=False),
            encoding="utf-8",
        )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    assert infer_calls == []
    assert any(expected_fragment in s and "대기" in s for s in env.statuses)
    _assert_clean_korean_statuses(env.statuses)


@pytest.mark.parametrize(
    "threat_name,wp_map,headers,extra_ui,check_detail",
    [
        ("inventory_panel", False, {"inventory"}, (), "메뉴 또는 패널"),
        ("vendor_overlap_waypoint", True, {"waypoint", "vendor"}, (), "메뉴 또는 패널"),
        ("trade_overlap_waypoint", True, {"waypoint"}, ("trade",), "메뉴 또는 패널"),
        ("equipment_overlap_waypoint", True, {"waypoint"}, ("equipment",), "메뉴 또는 패널"),
        ("settings_logout_menu", False, {"settings"}, ("logout",), "메뉴 또는 패널"),
        ("checkpoint_map", True, {"waypoint"}, ("checkpoint",), "메뉴 또는 패널"),
        ("chat_over_waypoint", True, {"waypoint"}, (), "채팅 입력창"),
    ],
)
def test_prohibited_ui_and_chat_threats_stay_blocked_without_clicking(
    tmp_path,
    monkeypatch,
    threat_name,
    wp_map,
    headers,
    extra_ui,
    check_detail,
):
    wall_start = 1_700_000_100.0
    env = _make_town_env(
        tmp_path / threat_name,
        monkeypatch,
        max_main_frames=4,
        max_recovery_waits=2,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        waypoint_map_fn=lambda f: wp_map,
        detect_headers_fn=lambda f: _FakeHeaders(headers),
        prohibited_ui_fn=lambda f: extra_ui,
        ocr_reader_fn=lambda p: [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}],
        check_screen_fn=lambda b, f, fseq: (_ for _ in ()).throw(session.demo._End("unsafe_screen", check_detail)),
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("unsafe_screen", 0) >= 1


def test_esc_sticky_and_user_stop_immediately_halt_town_control(tmp_path, monkeypatch):
    wall_start = 1_700_000_100.0
    env = _make_town_env(
        tmp_path / "esc",
        monkeypatch,
        max_main_frames=6,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        down_keys_fn=lambda vk, fseq, mreads: vk == 27 and mreads >= 2,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    assert env.gate.is_stopped is True
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "escape"
    assert diag["retries"] == 0


def test_town_permit_unforgeable_and_normal_click_cooldown_enforced(tmp_path, monkeypatch):
    frame = _textured_frame(7)
    shot = {
        "ok": True,
        "cropFallback": False,
        "gameHwnd": 77,
        "frameId": 5,
        "client": (0, 0, 960, 576),
    }
    pred = {"keys": ["mouse_left"], "cursor": [700 / 960.0, 250 / 576.0], "confidence": 0.95}

    # Without a real permit, (700, 250) is blocked by normal field bounds
    assert vision_actions._point(pred, shot, frame) is None

    # Forged permit dict/object must be rejected
    shot["_vision_town_click_permit"] = SimpleNamespace(
        frame_id=5,
        client=(0, 0, 960, 576),
        cursor=(700 / 960.0, 250 / 576.0),
        point=(700, 250),
        decision_id="forged",
        kind="waypoint_open",
        game_hwnd=77,
        _token=object(),
    )
    assert vision_actions._point(pred, shot, frame) is None
    vision_actions.clear_town_permit(shot)

    # Normal VisionActions click cooldown must block town click when on cooldown and acknowledge abort
    wall_start = 1_700_000_100.0
    preset_actions = vision_actions.VisionActions()
    preset_actions._ready["click"] = 1000.0  # click on cooldown
    env = _make_town_env(
        tmp_path / "cd",
        monkeypatch,
        max_main_frames=3,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        waypoint_name_fn=lambda f: (700, 250),
        actions_instance=preset_actions,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    assert env.ack_calls and env.ack_calls[0]["dispatched"] is False
    assert env.ack_calls[0]["error"] == "cooldown"


def test_focus_loss_recovery_no_focus_theft_and_field_227_left_guard_preserved(tmp_path, monkeypatch):
    wall_start = 1_700_000_100.0
    focus_dropped = [False]

    def target_fg(fseq, mreads):
        if mreads == 2 and not focus_dropped[0]:
            focus_dropped[0] = True
            return False
        return True

    env_focus = _make_town_env(
        tmp_path / "focus",
        monkeypatch,
        max_main_frames=5,
        max_recovery_waits=5,
        wall_start=wall_start,
        goal_payload={
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "실버피스트",
            "observed_at": wall_start - 1.0,
        },
        target_fg_fn=target_fg,
    )

    session.run(env_focus.root, env_focus.cancel, env_focus.statuses.append, preview=False, practice=True)

    # Recovered passively without stealing focus, then executed town_move cleanly
    assert env_focus.activate_calls[0] == 0
    diag = json.loads(env_focus.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("focus_lost", 0) >= 1
    assert ("walk_pulse", {"direction": "up+right", "holdMs": 110}) in env_focus.dispatched

    # Combat zone preserves 227 no-progress left-click guard (blocks redundant static repeats)
    env_field = _make_town_env(
        tmp_path / "field",
        monkeypatch,
        max_main_frames=6,
        wall_start=wall_start,
        log_lines=[_log_line(wall_start - 5.0, "밀림 유적에 진입했습니다.")],
        frame_fn=lambda fseq, mreads, is_main: _solid_frame(28),
        field_predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": ["mouse_left"], "cursor": [0.52, 0.42], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.52, 0.42], "confidence": 0.98},
        ],
        clock_step=0.25,
    )
    session.run(env_field.root, env_field.cancel, env_field.statuses.append, preview=False, practice=True)
    assert sum(1 for a, p in env_field.dispatched if a == "click" and p.get("button") == "left") == 1


def test_ui_and_activity_models_never_referenced_for_control():
    for path in (Path(session.__file__), Path(vision_actions.__file__)):
        text = path.read_text(encoding="utf-8")
        for forbidden in ("vision_ui_exam", "vision_activity_exam", "vision_activity_recorder"):
            assert forbidden not in text
