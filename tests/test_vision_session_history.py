from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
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

_ALLOWED_TOP_KEYS = {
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


_WORLD_REGIONS = (
    (72, 128, 312, 704),
    (128, 240, 80, 704),
    (256, 400, 448, 880),
    (400, 432, 448, 744),
)


def _make_world_frame_factory():
    rng = np.random.default_rng(20261223)
    base = rng.integers(24, 210, size=(80, 152, 3), dtype=np.uint8)
    atlas = np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)

    def render(seq):
        frame = np.zeros((576, 960, 3), dtype=np.uint8)
        dx = (seq * 17) % 256
        dy = (seq * 7) % 64
        tint = np.uint8((seq * 29) % 211)
        for y0, y1, x0, x1 in _WORLD_REGIONS:
            frame[y0:y1, x0:x1] = atlas[y0 + dy : y1 + dy, x0 + dx : x1 + dx] + tint
        return frame

    return render


def _make_run_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    clock_step=0.05,
    cancel_reason="manual_stop",
    panel_veto_on_frame=None,
    forbidden_on_frame=None,
    candidate_bytes=b"candidate-model-payload-v221",
    max_frames=None,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(candidate_bytes)
    metrics.write_text("{}", encoding="utf-8")
    candidate_sha = hashlib.sha256(candidate_bytes).hexdigest()

    root = tmp_path / "training"
    root.mkdir(exist_ok=True)
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    clock = [1000.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    render_world_frame = _make_world_frame_factory()
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    frame_limit = max_frames if max_frames is not None else max(400, len(pred_list) * 16)
    frame_limit_hit = [False]
    closed_flags = {"predictor": 0, "frames": 0, "feedback": 0, "live_trainer": 0, "session_stop": 0, "children": 0}

    def fast_wait(delay=0.0):
        clock[0] += max(float(delay or 0.0), 0.02)
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fast_wait)

    class FakeFrames:
        def __init__(self, fg, counter, *, native=False):
            pass

        def start(self):
            pass

        def read(self, timeout=0.3, after=None):
            if timeout >= 0.2 and pred_seq[0] >= len(pred_list):
                cancel._vision_cancel_reason = cancel_reason
                cancel.set()
                raise session._Stop("연습 AI를 중지했습니다.", code=cancel_reason, category="", cancel_reason=cancel_reason)
            if frame_seq[0] >= frame_limit:
                frame_limit_hit[0] = True
                cancel._vision_cancel_reason = "unknown"
                cancel.set()
                raise session._Stop(
                    "합성 프레임 상한 초과로 중지했습니다.",
                    code="cancelled",
                    category="guard",
                    cancel_reason="unknown",
                )
            frame_seq[0] += 1
            t = clock[0]
            if after is not None and t <= after:
                step_dt = 0.26 if (max_frames is None or max_frames > 100) else clock_step
                t = after + step_dt
                clock[0] = t + step_dt
            frame = render_world_frame(frame_seq[0])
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

        def close(self):
            closed_flags["frames"] += 1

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
            self.cancelled.wait(0.05)

        def start_worker(self, hwnd, pid):
            return True

        def spawn(self, cmd):
            return overlay_proc

        def stop(self, reason=""):
            closed_flags["session_stop"] += 1
            self.exit_reason = reason
            self.cancelled.set()
            self.stop_event.set()

        def close_children(self):
            for c in self.children:
                try:
                    c.terminate()
                    c.wait(timeout=1.0)
                except Exception:
                    pass
            closed_flags["children"] += 1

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
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action not in ("status", "shutdown"):
            clock[0] += 0.004
            dispatched.append((action, params))
        result = {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": 0,
        }

        if action == "vision_hold":
            result.update(direction=params["direction"], attack=params["attack"], seq=params["seq"])
        return result

    def fake_zones(frame):
        blocked = bool(forbidden_on_frame and frame_seq[0] in forbidden_on_frame)
        arr = np.full((576, 960), 255 if blocked else 0, dtype=np.uint8)
        return SimpleNamespace(forbidden=arr, waypoint_mask=np.zeros((576, 960), dtype=np.uint8))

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
        build_interaction_zones_bgr=Mock(side_effect=fake_zones),
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
        estimate_hp_mp_ratio_bgr=Mock(return_value=(1.0, 1.0)),
        flat_drop_plates=Mock(return_value=()),
        _banner_visible=Mock(return_value=False),
        count_tab_overlay_wall_pixels_bgr=Mock(return_value=0),
    )

    def fake_read(path):
        if path == worker_file:
            return {"pid": 999}
        if path == overlay_hb:
            return {"pid": os.getpid(), "running": True, "ts": now}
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
        current_zone_name="Clearfell",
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
    predictor.encode.side_effect = lambda frame: (fake_predict(frame) and False) or [0.05] * 96
    predictor.close.side_effect = lambda: closed_flags.__setitem__("predictor", closed_flags["predictor"] + 1)

    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=False),
        practice_ready=Mock(return_value=True),
    )

    def fake_panel_veto(frame):
        if panel_veto_on_frame and pred_seq[0] in panel_veto_on_frame:
            panel_veto_on_frame.discard(pred_seq[0])
            return True
        return False

    feedback_inst = Mock()
    feedback_inst.close.side_effect = lambda: closed_flags.__setitem__("feedback", closed_flags["feedback"] + 1)
    live_trainer_inst = Mock()
    live_trainer_inst.finish.side_effect = lambda: closed_flags.__setitem__("live_trainer", closed_flags["live_trainer"] + 1)

    def fake_executed(action, params, bindings):
        if action == "walk_pulse":
            return ["move_" + d for d in params["direction"].split("+")]
        if action == "press_key":
            key = params["keys"]
            return [bindings[32 if key == "Space" else ord(key)]]
        if action == "click" and params["button"] == "right":
            return ["mouse_right"]
        return []

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(real_vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session, "_cursor_position", lambda: (480, 230))
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", lambda target: target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))
    monkeypatch.setattr(session.demo, "client_view", lambda shot, img, rect: img)
    monkeypatch.setattr(session.demo, "_check_screen", Mock())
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
    def unsafe_safety(*args, **kwargs):
        if panel_veto_on_frame:
            import inspect
            if inspect.currentframe().f_back.f_code.co_name == "allow":
                next_t = min(panel_veto_on_frame)
                if pred_seq[0] >= next_t:
                    panel_veto_on_frame.remove(next_t)
                    return "일시정지 메뉴"
        return ""

    monkeypatch.setattr(session, "_score_frame_safety", unsafe_safety)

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
        ("vision_actions", real_vision_actions),
        ("vision_feedback", SimpleNamespace(Feedback=Mock(return_value=feedback_inst), executed=fake_executed)),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=fake_panel_veto))),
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
        candidate_sha=candidate_sha,
        closed_flags=closed_flags,
        clock=clock,
        frame_count=frame_seq,
        frame_limit=frame_limit,
        frame_limit_hit=frame_limit_hit,
    )


def test_session_creates_bounded_history_record_and_preserves_status(tmp_path, monkeypatch):
    fake_ver = tmp_path / "version.json"
    fake_ver.write_text(json.dumps({"version": "1.1.220", "release_notes": "do not leak"}), encoding="utf-8")
    monkeypatch.setattr(session, "_version_file_path", lambda: fake_ver)

    env = _make_run_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0, "key_confidences": {"move_up": 0.42}},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.91, "key_confidences": {"move_up": 0.91}},
            {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.86, "key_confidences": {"skill_5": 0.86}},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.88, "key_confidences": {"move_up": 0.88}},
            {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.30},
        ],
        panel_veto_on_frame={4},
        clock_step=0.1,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    status_raw = env.status_path.read_text(encoding="utf-8")
    assert len(status_raw.encode("utf-8")) < 8192
    status_data = json.loads(status_raw)
    assert status_data["mode"] == "practice"
    assert status_data["running"] is False
    assert status_data["reason_code"] == "manual_stop"
    assert status_data["inputs"]["frames"] >= 5
    assert status_data["inputs"]["total"] >= 2

    files = sorted(env.history_dir.glob("session_*.json"))
    assert len(files) == 1
    raw = files[0].read_text(encoding="utf-8")
    assert "do not leak" not in raw
    record = json.loads(raw)

    assert set(record.keys()) == _ALLOWED_TOP_KEYS
    assert record["schema_version"] == 1
    assert record["origin"] == "session"
    assert record["mode"] == "practice"
    assert record["app_version"] == "1.1.220"
    assert record["model_id"] == env.candidate_sha[:16]
    assert record["running"] is False
    assert record["interrupted"] is False
    assert record["started_at"] and record["updated_at"] and record["ended_at"]
    assert record["duration_ms"] >= 0
    assert record["reason_code"] == "manual_stop"
    assert record["cancel_reason"] == "manual_stop"
    assert record["stage"] == "running"
    assert record["summary"]["frames"] >= 5
    assert record["summary"]["predictions"] >= 5
    assert record["summary"]["inputs"] >= 1
    assert record["drops"].get("unsafe_screen", 0) >= 1
    assert len(record["action_events"]) >= 1
    for ev in record["action_events"]:
        assert set(ev.keys()) == {"at_ms", "event", "kind", "duration_ms"}
        assert type(ev["at_ms"]) is int and ev["at_ms"] >= 0
        assert isinstance(ev["duration_ms"], (int, float)) and ev["duration_ms"] >= 0
    assert record["action_timing"]


def test_legacy_final_snapshot_archived_once_sanitized_and_idempotent(tmp_path, monkeypatch):
    root = tmp_path / "training"
    root.mkdir()
    status_path = root / "vision_session_status.json"
    history_dir = root / "vision_session_history"
    legacy_payload = {
        "mode": "practice",
        "mode_label": "연습 AI 채팅 텍스트",
        "running": False,
        "state": "failed",
        "stage": "running",
        "stage_label": "비밀 경로 C:\\Users\\Alice\\secret.ini",
        "stages": [
            {"stage": "preflight", "label": "사전 점검", "status": "ok", "at": "2026-12-23T10:00:00+09:00", "detail": "C:\\secret"},
            {"stage": "running", "label": "실행", "status": "failed", "at": "2026-12-23T10:01:00+09:00", "detail": "Bearer sk-123456"},
        ],
        "reason_code": "worker_dead",
        "reason": "raw chat text with password=hunter2",
        "cancel_reason": "",
        "last_reason_code": "worker_dead",
        "last_reason": "AIzaSySecretKey1234567890",
        "detail": "C:\\Users\\NX3GAMES\\candidate.pt",
        "failure_category": "worker",
        "failures": {"focus": 0, "bindings": 0, "worker": 2, "overlay": 0, "guard": 1, "secret_cat": 99},
        "retries": 2,
        "vetoes": {"aim_forbidden_zone": 3, "Bearer token_bad": 5, "C:\\path\\bad": 1},
        "recoveries": {"focus_lost": 1, "87": 4},
        "inputs": {
            "total": 12,
            "frames": 100,
            "predictions": 95,
            "actions": {"walk_pulse": 10, "click": 2, "87": 9, "Q": 3, "secret_action": 1},
            "drops": {"cooldown": 4, "AIzaSySecretKey": 2, "C:\\Users\\me": 1},
            "prediction_stats": {
                "empty": 20,
                "non_empty": 75,
                "empty_rate": 0.2105,
                "mean_conf": 0.84,
                "max_conf": 0.96,
                "empty_max_conf": 0.55,
                "per_key": {
                    "move_up": {"n": 40, "mean": 0.85, "max": 0.96},
                    "AIzaSecret": {"n": 10, "mean": 0.99, "max": 0.99},
                },
            },
        },
        "cursor": [0.512, 0.391],
        "screenshot": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
        "chat": "wtb divines 10c",
        "started_at": "2026-12-23T10:00:00+09:00",
        "updated_at": "2026-12-23T10:01:00+09:00",
        "ended_at": "2026-12-23T10:01:00+09:00",
    }
    status_path.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")

    session._archive_prior_status(status_path, history_dir)
    session._archive_prior_status(status_path, history_dir)
    legacy_files = sorted(history_dir.glob("legacy_*.json"))
    assert len(legacy_files) == 1

    diag1 = session._SessionDiag(root, preview=False, practice=True)
    diag1.finish("manual_stop", "연습 AI를 중지했습니다.", cancel_reason="manual_stop")

    diag2 = session._SessionDiag(root, preview=False, practice=True)
    diag2.finish("manual_stop", "연습 AI를 중지했습니다.", cancel_reason="manual_stop")

    assert len(list(history_dir.glob("legacy_*.json"))) == 1
    assert len(list(history_dir.glob("session_*.json"))) == 2

    raw = legacy_files[0].read_text(encoding="utf-8")
    for forbidden in (
        "AIza",
        "Bearer",
        "sk-123456",
        "password",
        "hunter2",
        "C:\\",
        "candidate.pt",
        "data:image",
        "base64",
        "wtb divines",
        "채팅",
        "secret_cat",
        "secret_action",
        "0.512",
        "0.391",
        '"87"',
        '"Q"',
    ):
        assert forbidden not in raw

    archived = json.loads(raw)
    assert set(archived.keys()) == _ALLOWED_TOP_KEYS
    assert archived["origin"] == "legacy_snapshot"
    assert archived["mode"] == "practice"
    assert archived["running"] is False
    assert archived["interrupted"] is False
    assert archived["state"] == "failed"
    assert archived["reason_code"] == "worker_dead"
    assert archived["failure_category"] == "worker"
    assert archived["failures"] == {"focus": 0, "bindings": 0, "worker": 2, "overlay": 0, "guard": 1}
    assert archived["summary"]["frames"] == 100
    assert archived["summary"]["predictions"] == 95
    assert archived["summary"]["inputs"] == 12
    assert archived["summary"]["actions"] == {"walk_pulse": 10, "click": 2}
    assert archived["summary"]["vetoes"] == {"aim_forbidden_zone": 3}
    assert archived["recoveries"] == {"focus_lost": 1}
    assert archived["drops"]["cooldown"] == 4
    assert archived["drops"]["redacted"] == 3
    assert set(archived["confidence"]["per_key"].keys()) == {"move_up"}
    assert archived["started_at"] == "2026-12-23T10:00:00+09:00"
    assert archived["ended_at"] == "2026-12-23T10:01:00+09:00"
    assert archived["duration_ms"] == 60000


def test_interruption_and_abrupt_restart_preserves_last_useful_state(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "_HISTORY_INPUT_QUIET_SEC", 0.05)
    monkeypatch.setattr(session, "_HISTORY_FLUSH_INTERVAL_SEC", 0.05)
    monkeypatch.setattr(session, "_HISTORY_IDLE_EXIT_SEC", 0.15)

    root = tmp_path / "training"
    root.mkdir()
    history_dir = root / "vision_session_history"

    diag1 = session._SessionDiag(root, preview=False, practice=True)
    sid1 = diag1.session_id
    diag1.stage("running", "플레이 실행")
    diag1.record_frame()
    diag1.record_prediction({"keys": ["move_up"], "confidence": 0.9})
    diag1.record_input("walk_pulse", labels=["move_up"], duration_ms=8.5)
    diag1.record_recovery("focus_lost", "게임 창 포커스 해제", category="focus", waiting=True)

    deadline = time.perf_counter() + 2.0
    hist1_path = history_dir / f"{sid1}.json"
    while time.perf_counter() < deadline:
        if hist1_path.is_file():
            data = json.loads(hist1_path.read_text(encoding="utf-8"))
            if data["summary"]["inputs"] >= 1 and data["recoveries"].get("focus_lost", 0) >= 1:
                break
        time.sleep(0.02)

    assert hist1_path.is_file()
    mid = json.loads(hist1_path.read_text(encoding="utf-8"))
    assert mid["running"] is True
    assert mid["summary"]["inputs"] == 1
    assert len(mid["action_events"]) == 1

    time.sleep(0.25)

    diag2 = session._SessionDiag(root, preview=False, practice=True)
    diag2.finish("manual_stop", "연습 AI를 중지했습니다.", cancel_reason="manual_stop")

    reconciled = json.loads(hist1_path.read_text(encoding="utf-8"))
    assert reconciled["session_id"] == sid1
    assert reconciled["running"] is False
    assert reconciled["interrupted"] is True
    assert reconciled["state"] == "interrupted"
    assert reconciled["summary"]["inputs"] == 1
    assert len(reconciled["action_events"]) == 1
    assert reconciled["recoveries"].get("focus_lost") == 1
    assert len(list(history_dir.glob("session_*.json"))) == 2
    assert len(list(history_dir.glob("legacy_*.json"))) == 0


def test_damaged_files_handled_safely_without_crashing(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    status_path = root / "vision_session_status.json"
    history_dir = root / "vision_session_history"
    history_dir.mkdir()
    (history_dir / "session_20260101T000000Z_000001_abcdef.json").write_bytes(b"\xff\xfe{corrupt")

    for bad_content in (b"{not valid json", b"[1, 2, 3]", b"\x00\x01\x02", b"x" * (300 * 1024)):
        status_path.write_bytes(bad_content)
        diag = session._SessionDiag(root, preview=False, practice=True)
        diag.finish("manual_stop", "중지", cancel_reason="manual_stop")
        rec = json.loads((history_dir / f"{diag.session_id}.json").read_text(encoding="utf-8"))
        assert rec["reason_code"] == "manual_stop"


def test_strict_allowlist_sanitizes_live_session_and_rejects_secrets_paths_coords_keycodes(tmp_path, monkeypatch):
    bad_ver = tmp_path / "version.json"
    bad_ver.write_text(json.dumps({"version": "Bearer sk-secret /etc/passwd"}), encoding="utf-8")
    monkeypatch.setattr(session, "_version_file_path", lambda: bad_ver)

    root = tmp_path / "training"
    root.mkdir()
    diag = session._SessionDiag(root, preview=False, practice=True)
    diag.set_model_id("C:\\Users\\Alice\\candidate.pt")
    diag.stage("running", "플레이 실행", detail="C:\\Users\\Alice\\secret.ini")
    diag.record_prediction(
        {
            "keys": ["move_up", "87", "Q", "AIzaSecret"],
            "cursor": [0.444, 0.777],
            "confidence": 0.88,
            "key_confidences": {
                "move_up": 0.88,
                "Bearer token": 0.99,
                "87": 0.95,
                "C:\\secret": 0.91,
            },
            "screenshot": "data:image/png;base64,SECRETBYTES",
            "chat": "raw game chat line",
        }
    )
    diag.record_input("walk_pulse", labels=["move_up", "87", "Q", "C:\\bad"], duration_ms=11.2)
    diag.record_drop("AIzaSySecretKey123456")
    diag.record_drop("C:\\Users\\Alice\\drop.txt")
    diag.record_drop("wtb mirror 500d")
    diag.record_veto("Bearer sk-veto", "raw text", detail="password=123")
    diag.record_recovery("C:\\Users\\bad", "raw text", category="guard", detail="cookie=abc")
    diag.fail("password=secret_code", "raw failure message", category="guard", detail="C:\\path\\fail")

    hist_path = root / "vision_session_history" / f"{diag.session_id}.json"
    raw = hist_path.read_text(encoding="utf-8")
    for forbidden in (
        "AIza",
        "Bearer",
        "sk-",
        "password",
        "cookie",
        "C:\\",
        "/etc/passwd",
        "SECRETBYTES",
        "data:image",
        "base64",
        "raw game chat",
        "raw failure",
        "wtb mirror",
        "0.444",
        "0.777",
        '"87"',
        '"Q"',
    ):
        assert forbidden not in raw

    rec = json.loads(raw)
    assert set(rec.keys()) == _ALLOWED_TOP_KEYS
    assert rec["app_version"] == ""
    assert rec["model_id"] == ""
    assert [ev["event"] for ev in rec["action_events"]] == ["move_up"]
    assert set(rec["confidence"]["per_key"].keys()) == {"move_up"}
    assert rec["reason_code"] == "redacted"


def test_hot_input_path_non_blocking_rate_limited_bounded_queue_and_flush_after_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "_HISTORY_INPUT_QUIET_SEC", 0.12)
    monkeypatch.setattr(session, "_HISTORY_FLUSH_INTERVAL_SEC", 0.25)
    monkeypatch.setattr(session, "_HISTORY_MAX_DIRTY_SEC", 5.0)
    monkeypatch.setattr(session, "_HISTORY_IDLE_EXIT_SEC", 0.3)

    real_write = session._atomic_write_history
    write_times = []

    def slow_write(history_dir, path, payload):
        time.sleep(0.15)
        write_times.append(time.perf_counter())
        return real_write(history_dir, path, payload)

    monkeypatch.setattr(session, "_atomic_write_history", slow_write)

    root = tmp_path / "training"
    root.mkdir()
    diag = session._SessionDiag(root, preview=False, practice=True)
    diag.stage("running", "플레이 실행")

    burst_start = time.perf_counter()
    for i in range(200):
        diag.record_frame()
        diag.record_prediction({"keys": ["move_up"], "confidence": 0.9})
        diag.record_input("walk_pulse", labels=["move_up"], duration_ms=3.0)
    burst_elapsed = time.perf_counter() - burst_start

    assert burst_elapsed < 0.12
    assert len(diag._writer._queue) <= session._HISTORY_MAX_QUEUE_ITEMS
    assert len(diag._action_events) <= session._HISTORY_MAX_ACTION_EVENTS
    assert diag._action_events_dropped == 200 - session._HISTORY_MAX_ACTION_EVENTS

    hist_path = root / "vision_session_history" / f"{diag.session_id}.json"
    deadline = time.perf_counter() + 2.0
    flushed = None
    while time.perf_counter() < deadline:
        if hist_path.is_file():
            data = json.loads(hist_path.read_text(encoding="utf-8"))
            if data["summary"]["inputs"] == 200:
                flushed = data
                break
        time.sleep(0.02)

    assert flushed is not None
    assert flushed["summary"]["inputs"] == 200
    assert len(write_times) <= 4

    diag.close()
    assert diag._writer._thread is None


def test_retention_caps_file_count_and_total_bytes_preserve_symlinks_and_unrelated_files(tmp_path, monkeypatch):
    root = tmp_path / "training"
    history_dir = root / "vision_session_history"
    history_dir.mkdir(parents=True)

    unrelated_txt = history_dir / "notes.txt"
    unrelated_txt.write_text("keep me", encoding="utf-8")
    unrelated_json = history_dir / "custom_report.json"
    unrelated_json.write_text('{"keep": true}', encoding="utf-8")
    subdir = history_dir / "session_20200101T000000Z_000001_aaaaaa.json"
    subdir.mkdir()
    (subdir / "child.txt").write_text("keep dir", encoding="utf-8")

    external_target = tmp_path / "external_secret.json"
    external_target.write_text('{"external": true}', encoding="utf-8")
    symlink_path = history_dir / "session_20200101T000000Z_000002_bbbbbb.json"
    created_real_symlink = False
    try:
        os.symlink(external_target, symlink_path)
        created_real_symlink = True
    except OSError:
        symlink_path.write_text('{"simulated_symlink": true}', encoding="utf-8")

    owned_paths = []
    for idx in range(1, 9):
        p = history_dir / f"session_20260101T00000{idx}Z_{idx:06d}_abcdef.json"
        p.write_text(json.dumps({"session_id": p.stem, "pad": "a" * 800}), encoding="utf-8")
        ts = 1700000000 + idx * 10
        os.utime(p, (ts, ts))
        owned_paths.append(p)

    if not created_real_symlink:
        real_scandir = os.scandir

        class FakeSymlinkEntry:
            def __init__(self, wrapped):
                self._wrapped = wrapped
                self.name = wrapped.name
                self.path = wrapped.path

            def stat(self, *, follow_symlinks=True):
                st = self._wrapped.stat(follow_symlinks=follow_symlinks)
                if not follow_symlinks and self.name == symlink_path.name:
                    return SimpleNamespace(
                        st_mode=stat.S_IFLNK | 0o777,
                        st_mtime_ns=1,
                        st_size=st.st_size,
                    )
                return st

        class FakeScanDir:
            def __init__(self, path):
                self._ctx = real_scandir(path)

            def __enter__(self):
                entries = self._ctx.__enter__()
                return [FakeSymlinkEntry(e) for e in entries]

            def __exit__(self, *args):
                return self._ctx.__exit__(*args)

        monkeypatch.setattr(session.os, "scandir", FakeScanDir)

    session._prune_history_dir(
        history_dir,
        keep_name=owned_paths[-1].name,
        max_files=4,
        max_total_bytes=2200,
    )

    remaining_owned = [p for p in owned_paths if p.exists()]
    assert owned_paths[-1] in remaining_owned
    assert len(remaining_owned) <= 4
    assert sum(p.stat().st_size for p in remaining_owned) <= 2200
    assert not owned_paths[0].exists()
    assert unrelated_txt.read_text(encoding="utf-8") == "keep me"
    assert unrelated_json.read_text(encoding="utf-8") == '{"keep": true}'
    assert (subdir / "child.txt").read_text(encoding="utf-8") == "keep dir"
    assert symlink_path.exists() or symlink_path.is_symlink()
    assert external_target.read_text(encoding="utf-8") == '{"external": true}'


def test_io_failures_isolated_without_crashing_session(tmp_path, monkeypatch):
    env = _make_run_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.92},
            {"keys": ["move_right"], "cursor": [0.5, 0.4], "confidence": 0.91},
        ],
    )

    monkeypatch.setattr(session, "_atomic_write_history", Mock(side_effect=PermissionError("disk blocked")))
    monkeypatch.setattr(session, "_prune_history_dir", Mock(side_effect=OSError("prune blocked")))

    from play_runtime import vision_expedition
    monkeypatch.setattr(vision_expedition.Exploration, "observe", lambda self, f, dt, *, danger=False: 0.0)

    before_threads = set(threading.enumerate())
    result = session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    after_threads = set(threading.enumerate())

    assert "중지" in result
    assert len(env.dispatched) >= 1
    assert env.status_path.is_file()
    assert after_threads == before_threads


def test_30s_bounded_session_regression_no_thread_or_worker_leaks(tmp_path, monkeypatch):
    fake_ver = tmp_path / "version.json"
    fake_ver.write_text(json.dumps({"version": "1.1.220"}), encoding="utf-8")
    monkeypatch.setattr(session, "_version_file_path", lambda: fake_ver)

    predictions = []
    for i in range(600):
        mod = i % 6
        if mod == 0:
            predictions.append({"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.91, "key_confidences": {"move_up": 0.91}})
        elif mod == 1:
            predictions.append({"keys": ["move_right"], "cursor": [0.5, 0.4], "confidence": 0.89, "key_confidences": {"move_right": 0.89}})
        elif mod == 2:
            predictions.append({"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.85, "key_confidences": {"skill_5": 0.85}})
        elif mod == 3:
            predictions.append({"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0, "key_confidences": {"move_up": 0.45}})
        elif mod == 4:
            predictions.append({"keys": ["dodge"], "cursor": [0.5, 0.4], "confidence": 0.87, "key_confidences": {"dodge": 0.87}})
        else:
            predictions.append({"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.40})

    env = _make_run_env(
        tmp_path,
        monkeypatch,
        predictions=predictions,
        clock_step=0.05,
        panel_veto_on_frame={121, 361},
        max_frames=2400,
    )

    from play_runtime import vision_expedition
    monkeypatch.setattr(vision_expedition.Exploration, "observe", lambda self, f, dt, *, danger=False: 0.0)

    before_threads = set(threading.enumerate())
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    after_threads = set(threading.enumerate())

    assert after_threads == before_threads
    assert not env.frame_limit_hit[0]
    assert env.frame_count[0] <= env.frame_limit
    assert env.closed_flags["predictor"] == 1
    assert env.closed_flags["frames"] >= 1
    assert env.closed_flags["feedback"] == 1
    assert env.closed_flags["session_stop"] >= 1
    assert env.closed_flags["children"] >= 1

    status_raw = env.status_path.read_text(encoding="utf-8")
    assert len(status_raw.encode("utf-8")) < 8192

    files = list(env.history_dir.glob("session_*.json"))
    assert len(files) == 1
    raw = files[0].read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) <= session._HISTORY_MAX_RECORD_BYTES
    rec = json.loads(raw)
    assert rec["reason_code"] == "manual_stop"
    assert rec["recoveries"].get("frozen_screen", 0) == 0
    assert rec["duration_ms"] >= 29000
    assert rec["summary"]["frames"] >= 600
    assert rec["summary"]["predictions"] >= 600
    assert rec["summary"]["inputs"] > 0
    assert len(rec["action_events"]) <= session._HISTORY_MAX_ACTION_EVENTS
    assert rec["action_events_dropped"] > 0
    assert len(rec["drops"]) <= session._HISTORY_MAX_DROP_REASONS
    assert len(rec["recovery_events"]) <= session._HISTORY_MAX_RECOVERY_EVENTS
    assert rec["drops"].get("unsafe_screen", 0) == 2
    assert rec["app_version"] == "1.1.220"
    assert rec["model_id"] == env.candidate_sha[:16]


def test_world_frame_factory_satisfies_strict_liveness_and_frame_bound_stops_deterministically(tmp_path, monkeypatch):
    from play_runtime.vision_liveness import LivenessConfig, LivenessState, VisionLiveness, Win32ProbeResult

    render = _make_world_frame_factory()
    liveness = VisionLiveness(
        hwnd=77,
        pid=123,
        config=LivenessConfig(),
        mono_clock=lambda: 0.0,
        win32_probe=lambda h, p, ct=None: Win32ProbeResult(True, True, False, ""),
    )
    t = 100.0
    for seq in range(1, 121):
        frame = render(seq)
        assert int(frame[:68, :].max()) == 0
        assert int(frame[440:, :].max()) == 0
        assert int(frame[:, :76].max()) == 0
        assert int(frame[:, 884:].max()) == 0
        assert int(frame[:125, :306].max()) == 0
        assert int(frame[:252, 712:].max()) == 0
        assert int(frame[244:, :440].max()) == 0
        assert int(frame[404:, 750:].max()) == 0
        snap = liveness.observe(frame, seq, t, now=t)
        assert snap.allow_play is True
        if seq > 1:
            assert snap.state == LivenessState.HEALTHY
        t += 0.1
    assert snap.counters["transitions_frozen_screen"] == 0

    predictions = [
        {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.91, "key_confidences": {"move_up": 0.91}}
        for _ in range(100)
    ]
    env = _make_run_env(
        tmp_path,
        monkeypatch,
        predictions=predictions,
        clock_step=0.05,
        max_frames=12,
    )

    from play_runtime import vision_expedition
    monkeypatch.setattr(vision_expedition.Exploration, "observe", lambda self, f, dt, *, danger=False: 0.0)

    before_threads = set(threading.enumerate())
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    after_threads = set(threading.enumerate())

    assert after_threads == before_threads
    assert env.frame_limit_hit[0] is True
    assert env.frame_count[0] == 12
    files = list(env.history_dir.glob("session_*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["reason_code"] == "cancelled"


def test_installed_version_handles_missing_and_corrupt_files(tmp_path):
    assert session._read_installed_version(tmp_path / "missing.json") == ""
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{bad", encoding="utf-8")
    assert session._read_installed_version(corrupt) == ""
    wrong_type = tmp_path / "list.json"
    wrong_type.write_text("[1,2]", encoding="utf-8")
    assert session._read_installed_version(wrong_type) == ""
    valid = tmp_path / "version.json"
    valid.write_text(json.dumps({"version": "1.1.220"}), encoding="utf-8")
    assert session._read_installed_version(valid) == "1.1.220"


def test_legacy_interrupted_snapshot_and_symlinked_history_dir_safety(tmp_path, monkeypatch):
    root = tmp_path / "training"
    root.mkdir()
    status_path = root / "vision_session_status.json"
    history_dir = root / "vision_session_history"
    status_path.write_text(
        json.dumps(
            {
                "mode": "practice",
                "running": True,
                "state": "running",
                "stage": "running",
                "inputs": {"total": 7, "frames": 50, "predictions": 45, "actions": {"walk_pulse": 7}, "drops": {}},
                "started_at": "2026-12-23T11:00:00+09:00",
                "updated_at": "2026-12-23T11:00:30+09:00",
                "ended_at": "",
            }
        ),
        encoding="utf-8",
    )

    diag = session._SessionDiag(root, preview=False, practice=True)
    diag.finish("manual_stop", "중지", cancel_reason="manual_stop")

    legacy_files = list(history_dir.glob("legacy_*.json"))
    assert len(legacy_files) == 1
    legacy_rec = json.loads(legacy_files[0].read_text(encoding="utf-8"))
    assert legacy_rec["interrupted"] is True
    assert legacy_rec["running"] is False
    assert legacy_rec["state"] == "interrupted"
    assert legacy_rec["reason_code"] == "abrupt_restart"
    assert legacy_rec["summary"]["inputs"] == 7

    symlink_root = tmp_path / "sym_training"
    symlink_root.mkdir()
    sym_hist = symlink_root / "vision_session_history"
    monkeypatch.setattr(session, "_is_safe_history_dir", lambda d: False if d == sym_hist else True)
    diag2 = session._SessionDiag(symlink_root, preview=False, practice=True)
    diag2.finish("manual_stop", "중지", cancel_reason="manual_stop")
    assert not sym_hist.exists()

