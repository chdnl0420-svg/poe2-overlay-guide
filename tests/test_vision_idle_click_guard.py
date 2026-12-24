import hashlib
import json
import os
import re
import sys
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_actions
from play_runtime import vision_session as session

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

_RAW_NUMBER_PATTERNS = (
    re.compile(r"\b(?:mouse_left|mouse_right|move_up|move_down|move_left|move_right|skill_\d+|dodge)\b"),
    re.compile(r"\[\s*(?:'|\")"),
    re.compile(r"\[\s*\d+\.\d+\s*,"),
    re.compile(r"\b\d{1,3}%"),
)


def _solid_frame(value=28):
    return np.full((576, 960, 3), value, dtype=np.uint8)


def _shrine_flame_frame(step, base=28):
    frame = np.full((576, 960, 3), base, dtype=np.uint8)
    bright = 220 if (step % 2 == 0) else 40
    frame[120:200, 520:600] = (bright, (bright + 80) % 255, 255 - bright)
    return frame


def _ambient_shimmer_frame(step, base=28):
    delta = 4 if (step % 2 == 0) else -4
    return np.full((576, 960, 3), base + delta, dtype=np.uint8)


def _broad_scene_frame(step):
    frame = np.full((576, 960, 3), 28, dtype=np.uint8)
    val = (40 + (step * 61)) % 200 + 25
    frame[50:420, 450:910] = (val, (val + 55) % 255, (val + 110) % 255)
    frame[50:220, 100:420] = ((val + 30) % 255, val, (val + 90) % 255)
    return frame


def _format_log_ts(epoch):
    return datetime.fromtimestamp(epoch).strftime("%Y/%m/%d %H:%M:%S")


def _assert_clean_korean_statuses(statuses, *, forbidden_substrings=()):
    assert statuses
    for msg in statuses:
        for pat in _RAW_NUMBER_PATTERNS:
            assert pat.search(msg) is None, msg
        for bad in forbidden_substrings:
            assert bad not in msg, msg


def _make_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    frame_fn=None,
    read_override=None,
    log_path=None,
    controller_zone=None,
    user_state_data=None,
    forbidden_mask=None,
    panel_veto_fn=None,
    down_keys_fn=None,
    opportunity_tracker=None,
    liveness_override=None,
    clock_step=0.04,
    wall_time=1700000100.0,
    process_create_time=1700000000.0,
    target_pid=4321,
    max_recovery_waits=3,
    cancel_on_pred=None,
    preview=False,
    practice=True,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v227-candidate-model"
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

    state_payload = dict(user_state_data or {})
    if log_path is not None and "log_path" not in state_payload:
        state_payload["log_path"] = str(log_path)
    if state_payload:
        (tmp_path / "user_state.json").write_text(
            json.dumps(state_payload, ensure_ascii=False),
            encoding="utf-8",
        )

    clock = [100.0]
    wall = [float(wall_time)]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    recovery_waits = [0]
    predictor_resets = [0]
    default_frame = _solid_frame(28)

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
    for p in (overlay_hb, status_file, stream_file):
        os.utime(p, (wall[0] - 0.05, wall[0] - 0.05))
    written_frame_id = [1]
    cursor_pos = [480, 230]

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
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
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
    )

    def fake_read(path):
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

    controller_attrs = dict(
        ROOT=tmp_path / "play",
        read=fake_read,
        game_target=Mock(return_value=(77, target_pid)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
    )
    if controller_zone is not None:
        if callable(controller_zone):
            controller_attrs["get_current_zone"] = controller_zone
        else:
            controller_attrs["current_zone"] = controller_zone
    controller_mock = SimpleNamespace(**controller_attrs)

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
        model_ready=Mock(return_value=not practice),
        practice_ready=Mock(return_value=practice),
    )

    panel_veto = Mock(side_effect=lambda f: panel_veto_fn(f, pred_seq[0]) if panel_veto_fn else False)
    check_screen = Mock()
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
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: down_keys_fn(vk, pred_seq[0]) if down_keys_fn else False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, target_pid, process_create_time))
    monkeypatch.setattr(session.demo, "_target", lambda t: t)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, None))
    monkeypatch.setattr(session.demo, "_check_screen", check_screen)
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    if opportunity_tracker is not None:
        monkeypatch.setattr(session, "_build_opportunity_tracker", lambda pv: opportunity_tracker)
    if liveness_override is not None:
        monkeypatch.setattr(session, "_build_liveness", lambda **kw: liveness_override)
    else:
        from play_runtime.vision_liveness import LivenessConfig, Win32ProbeResult

        def fake_win32_probe(hwnd, pid, pct=None):
            if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
                return Win32ProbeResult(False, False, None, "invalid_target")
            return Win32ProbeResult(True, True, False, "")

        def wrapped_build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
            eff_log = log_path if log_path is not None else (tmp_path / "__missing_liveness_log__.txt")
            return _REAL_BUILD_LIVENESS(
                root=root,
                controller=controller,
                config=config or LivenessConfig(frozen_screen_sec=3600.0, no_frame_timeout_sec=3600.0),
                log_path=eff_log,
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
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        bot=bot_mock,
        panel_veto=panel_veto,
        predictor=predictor,
        predictor_resets=predictor_resets,
        feedback=feedback_inst,
        clock=clock,
        wall=wall,
        preview=preview,
        practice=practice,
    )


def test_explicit_hideout_from_verified_log_blocks_blind_left_clicks_and_shows_korean_wait(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    ts = _format_log_ts(1700000050.0)
    log_file.write_text(
        f"{ts} 12345 1a2b [INFO Client 4321] Generating level 1 area \"HideoutShrine\" with seed 987654\n",
        encoding="utf-8",
    )
    preds = [
        {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.96},
        {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.96},
        {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
        {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
        {"keys": ["mouse_left"], "cursor": [0.56, 0.46], "confidence": 0.96},
        {"keys": ["mouse_left"], "cursor": [0.56, 0.46], "confidence": 0.96},
        {"keys": [], "cursor": [0.44, 0.34], "confidence": 0.0},
        {"keys": [], "cursor": [0.44, 0.34], "confidence": 0.0},
        {"keys": ["mouse_left"], "cursor": [0.44, 0.34], "confidence": 0.96},
        {"keys": ["mouse_left"], "cursor": [0.44, 0.34], "confidence": 0.96},
    ]

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=preds,
        frame_fn=lambda fseq, pseq, timeout: _shrine_flame_frame(fseq),
        log_path=log_file,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.dispatched == []
    assert any("은신처" in s and "목적지 없음" in s and "대기" in s for s in env.statuses)
    _assert_clean_korean_statuses(env.statuses, forbidden_substrings=(str(log_file), "KakaoClient.txt", "HideoutShrine"))
    assert len(env.statuses) <= 4
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["predictions"] == len(preds)
    assert diag["inputs"]["total"] == 0
    assert diag["inputs"]["drops"].get("hub_no_objective", 0) >= 1
    assert diag["inputs"]["gate_reasons"].get("hub_idle_wait", 0) >= 1
    raw_diag = env.status_path.read_text(encoding="utf-8")
    assert "KakaoClient" not in raw_diag
    assert str(tmp_path) not in raw_diag


def test_explicit_hideout_preserves_genuine_wasd_skills_right_attack_dodge_and_mixed_walk(tmp_path, monkeypatch):
    preds = [
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        {"keys": ["mouse_left", "move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        {"keys": ["move_left"], "cursor": [0.5, 0.4], "confidence": 0.95},
        {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95},
        {"keys": ["dodge"], "cursor": [0.5, 0.4], "confidence": 0.95},
        {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
        {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
    ]
    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=preds,
        controller_zone="신전 은신처",
        clock_step=0.05,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert not any(a == "click" and p.get("button") == "left" for a, p in env.dispatched)
    assert ("walk_pulse", {"direction": "up", "holdMs": 110}) in env.dispatched
    assert ("walk_pulse", {"direction": "left", "holdMs": 110}) in env.dispatched
    assert any(a == "press_key" and p.get("keys") == "Q" for a, p in env.dispatched)
    assert any(a == "press_key" and p.get("keys") == "Space" for a, p in env.dispatched)
    assert any(a == "click" and p.get("button") == "right" for a, p in env.dispatched)
    _assert_clean_korean_statuses(env.statuses)
    assert any("은신처" in s and "대기" in s for s in env.statuses)
    assert any("이동" in s for s in env.statuses)
    assert any("스킬" in s for s in env.statuses)
    assert any("회피" in s for s in env.statuses)
    assert any("공격" in s for s in env.statuses)


def test_log_filters_chat_wrong_pid_stale_entries_and_avoids_large_log_scan(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    ts_old = _format_log_ts(1699999000.0)
    ts_cur = _format_log_ts(1700000050.0)
    secret_chat = "SECRET_CHAT_WHISPER_DO_NOT_LEAK"
    padding = ("2023/11/14 10:00:00 100 1a [INFO Client 9999] filler line " + ("x" * 180) + "\n") * 12000
    tail_lines = (
        f"{ts_old} 100 1a [INFO Client 4321] Generating level 1 area \"HideoutShrine\" with seed 111\n"
        f"{ts_cur} 101 1a [INFO Client 9999] Generating level 1 area \"HideoutShrine\" with seed 222\n"
        f"{ts_cur} 102 1a [INFO Client 4321] @From Rogue: You have entered Shrine Hideout {secret_chat}\n"
        f"{ts_cur} 103 1a [INFO Client 4321] #GlobalUser: [SCENE] Set Source [HideoutShrine] {secret_chat}\n"
        f"{ts_cur} 104 1a [INFO Client 4321] : 파티원님이 신전 은신처에 진입했습니다. {secret_chat}\n"
        f"{ts_cur} 105 1a [INFO Client 4321] : 오검 마을에 진입했습니다.\n"
    )
    log_file.write_text(padding + tail_lines, encoding="utf-8")
    assert log_file.stat().st_size > 2_000_000

    bytes_read = [0]
    real_open = session.Path.open

    def tracked_open(self, *args, **kwargs):
        fh = real_open(self, *args, **kwargs)
        if self == log_file and args and "r" in args[0]:
            real_read = fh.read

            def counting_read(n=-1):
                data = real_read(n)
                bytes_read[0] += len(data)
                return data

            fh.read = counting_read
        return fh

    monkeypatch.setattr(session.Path, "open", tracked_open)

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.99},
        ],
        log_path=log_file,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert sum(1 for a, p in env.dispatched if a == "click" and p.get("button") == "left") == 1
    assert bytes_read[0] <= 262_144
    _assert_clean_korean_statuses(env.statuses, forbidden_substrings=(secret_chat, str(log_file), "KakaoClient"))
    raw_diag = env.status_path.read_text(encoding="utf-8")
    assert secret_chat not in raw_diag
    assert str(log_file) not in raw_diag


def test_unknown_zone_blocks_redundant_left_across_jitter_empty_resets_and_minor_effects(tmp_path, monkeypatch):
    def stale_empty(idx, clock):
        clock[0] += 0.55
        return {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0}

    gap_count = [0]

    def read_with_recovery(timeout, after, frame_seq, pred_seq, clock, cancel):
        if timeout >= 0.2 and after is not None and pred_seq[0] == 10 and gap_count[0] < 4:
            gap_count[0] += 1
            clock[0] += 0.45
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        return None

    preds = [
        {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
        {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
        {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
        {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
        {"keys": ["mouse_left"], "cursor": [0.56, 0.46], "confidence": 0.97},
        {"keys": ["mouse_left"], "cursor": [0.56, 0.46], "confidence": 0.97},
        {"keys": [], "cursor": [0.42, 0.34], "confidence": 0.0},
        {"keys": [], "cursor": [0.42, 0.34], "confidence": 0.0},
        stale_empty,
        {"keys": ["mouse_left"], "cursor": [0.42, 0.34], "confidence": 0.97},
        {"keys": ["mouse_left"], "cursor": [0.42, 0.34], "confidence": 0.97},
        {"keys": ["mouse_right"], "cursor": [0.72, 0.40], "confidence": 0.95},
        {"keys": ["mouse_left"], "cursor": [0.48, 0.38], "confidence": 0.97},
        {"keys": ["mouse_left"], "cursor": [0.48, 0.38], "confidence": 0.97},
    ]

    def minor_effects_frame(fseq, pseq, timeout):
        if pseq in (4, 5):
            return _shrine_flame_frame(fseq)
        if pseq in (6, 7, 8, 9):
            return _ambient_shimmer_frame(fseq)
        if pseq == 12:
            return _broad_scene_frame(1)
        return _solid_frame(28)

    env = _make_env(
        tmp_path,
        monkeypatch,
        predictions=preds,
        frame_fn=minor_effects_frame,
        read_override=read_with_recovery,
        clock_step=0.10,
        max_recovery_waits=10,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    left_clicks = [p for a, p in env.dispatched if a == "click" and p.get("button") == "left"]
    assert len(left_clicks) == 1
    assert all(a != "walk_pulse" for a, _ in env.dispatched)
    _assert_clean_korean_statuses(env.statuses)


def test_second_left_unlocks_on_sustained_scene_progress_meaningful_actions_or_confirmed_opportunity(tmp_path, monkeypatch):
    env_scene = _make_env(
        tmp_path / "scene",
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
        ],
        frame_fn=lambda fseq, pseq, timeout: _broad_scene_frame(0 if pseq < 4 else 1),
        clock_step=0.25,
    )
    session.run(env_scene.root, env_scene.cancel, env_scene.statuses.append, preview=False, practice=True)
    assert sum(1 for a, p in env_scene.dispatched if a == "click" and p.get("button") == "left") == 2

    env_actions = _make_env(
        tmp_path / "actions",
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": ["move_up"], "cursor": [0.50, 0.40], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.50, 0.40], "confidence": 0.95},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
        ],
        frame_fn=lambda fseq, pseq, timeout: _solid_frame(28),
        clock_step=0.25,
    )
    session.run(env_actions.root, env_actions.cancel, env_actions.statuses.append, preview=False, practice=True)
    assert sum(1 for a, p in env_actions.dispatched if a == "click" and p.get("button") == "left") == 2

    class ConfirmingOpportunityTracker:
        def __init__(self):
            self._min_sample_interval = 0.05
            self._max_sample_gap = 3.5
            self._episode_emitted = False
            self.calls = 0

        def reset(self):
            pass

        def observe(self, frame, t, *, bot, feedback, eligible):
            self.calls += 1
            if self.calls == 2:
                self._episode_emitted = True
                return "idle_move"
            return None

    opp_tracker = ConfirmingOpportunityTracker()
    env_opp = _make_env(
        tmp_path / "opp",
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.50, 0.40], "confidence": 0.98},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": [], "cursor": [0.50, 0.40], "confidence": 0.0},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.54, 0.44], "confidence": 0.98},
        ],
        frame_fn=lambda fseq, pseq, timeout: _solid_frame(28),
        opportunity_tracker=opp_tracker,
        clock_step=0.35,
    )
    session.run(env_opp.root, env_opp.cancel, env_opp.statuses.append, preview=False, practice=True)
    assert opp_tracker.calls == 2
    assert sum(1 for a, p in env_opp.dispatched if a == "click" and p.get("button") == "left") == 2


def test_live_preview_and_ai_status_emit_concise_korean_after_dispatch_and_throttle_redundancy(tmp_path, monkeypatch):
    preview_preds = [{"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 15 + [
        {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}
    ] * 10
    env_prev = _make_env(
        tmp_path / "prev",
        monkeypatch,
        predictions=preview_preds,
        controller_zone="HideoutShrine",
        clock_step=0.04,
        preview=True,
        practice=False,
    )
    session.run(env_prev.root, env_prev.cancel, env_prev.statuses.append, preview=True, practice=False)
    _assert_clean_korean_statuses(env_prev.statuses, forbidden_substrings=("HideoutShrine",))
    assert any("은신처" in s and "대기" in s for s in env_prev.statuses)
    assert any("미리보기" in s and "이동" in s for s in env_prev.statuses)
    assert len(env_prev.statuses) < len(preview_preds)

    forbidden = np.full((576, 960), 255, dtype=np.uint8)
    env_veto = _make_env(
        tmp_path / "veto",
        monkeypatch,
        predictions=[{"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 10,
        forbidden_mask=forbidden,
        clock_step=0.04,
    )
    session.run(env_veto.root, env_veto.cancel, env_veto.statuses.append, preview=False, practice=True)
    assert env_veto.dispatched == []
    _assert_clean_korean_statuses(env_veto.statuses)
    assert not any("스킬 사용" in s for s in env_veto.statuses)
    assert any("보류" in s or "대기" in s for s in env_veto.statuses)
    assert len(env_veto.statuses) <= 3


def test_zone_transition_from_hideout_to_combat_resumes_left_click_and_keeps_esc_and_liveness(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    ts1 = _format_log_ts(1700000050.0)
    ts2 = _format_log_ts(1700000060.0)
    log_file.write_text(
        f"{ts1} 100 1a [INFO Client 4321] Generating level 1 area \"HideoutShrine\" with seed 111\n",
        encoding="utf-8",
    )
    switched = [False]

    def pred_with_zone_switch(idx, clock):
        if idx == 3 and not switched[0]:
            switched[0] = True
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(f"{ts2} 200 1a [INFO Client 4321] Generating level 45 area \"MapGrimhaven\" with seed 222\n")
            clock[0] += 0.6
        return {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98}

    env = _make_env(
        tmp_path / "switch",
        monkeypatch,
        predictions=[pred_with_zone_switch] * 6,
        log_path=log_file,
        clock_step=0.05,
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert sum(1 for a, p in env.dispatched if a == "click" and p.get("button") == "left") == 1
    assert any("은신처" in s and "대기" in s for s in env.statuses)
    assert any("클릭" in s for s in env.statuses)

    env_esc = _make_env(
        tmp_path / "esc",
        monkeypatch,
        predictions=[{"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98}] * 4,
        controller_zone="HideoutShrine",
        down_keys_fn=lambda vk, pseq: vk == 27 and pseq >= 1,
    )
    session.run(env_esc.root, env_esc.cancel, env_esc.statuses.append, preview=False, practice=True)
    assert env_esc.dispatched == []
    diag_esc = json.loads(env_esc.status_path.read_text(encoding="utf-8"))
    assert diag_esc["reason_code"] == "escape"
    assert diag_esc["retries"] == 0


def test_frozen_liveness_and_stale_app_zone_safeguards_preserved(tmp_path, monkeypatch):
    from play_runtime.vision_liveness import LivenessConfig, VisionLiveness, Win32ProbeResult

    frozen_liveness = VisionLiveness(
        config=LivenessConfig(frozen_screen_sec=0.2, no_frame_timeout_sec=5.0),
        log_path=tmp_path / "__missing_frozen_log__.txt",
        mono_clock=lambda: env_frozen.clock[0],
        wall_clock=lambda: env_frozen.wall[0],
        win32_probe=lambda h, p, ct=None: Win32ProbeResult(True, True, False, ""),
    )
    env_frozen = _make_env(
        tmp_path / "frozen",
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 20,
        frame_fn=lambda fseq, pseq, timeout: _solid_frame(28),
        liveness_override=frozen_liveness,
        clock_step=0.12,
        max_recovery_waits=1,
    )
    session.run(env_frozen.root, env_frozen.cancel, env_frozen.statuses.append, preview=False, practice=True)
    diag_frozen = json.loads(env_frozen.status_path.read_text(encoding="utf-8"))
    assert diag_frozen["recoveries"].get("frozen_screen", 0) >= 1

    stale_dir = tmp_path / "stale_state"
    env_stale = _make_env(
        stale_dir,
        monkeypatch,
        predictions=[
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98},
            {"keys": ["mouse_left"], "cursor": [0.5, 0.4], "confidence": 0.98},
        ],
        user_state_data={"current_zone": "HideoutShrine"},
        process_create_time=1700000000.0,
    )
    os.utime(stale_dir / "user_state.json", (1699990000.0, 1699990000.0))
    session.run(env_stale.root, env_stale.cancel, env_stale.statuses.append, preview=False, practice=True)
    assert sum(1 for a, p in env_stale.dispatched if a == "click" and p.get("button") == "left") == 1

