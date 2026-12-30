from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_actions
from play_runtime import vision_session as session
from play_runtime.vision_liveness import (
    DefaultWin32Probe,
    LivenessConfig,
    LivenessState,
    VisionLiveness,
    Win32ProbeResult,
)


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


def _world_frame(seed: int = 0, *, shift: int = 0, hud_noise: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 180, size=(72, 120, 3), dtype=np.uint8)
    if shift:
        base = np.roll(base, shift=shift, axis=1)
    frame = np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)
    if hud_noise:
        hud_rng = np.random.default_rng(hud_noise)
        frame[:68, :] = hud_rng.integers(0, 255, size=(68, 960, 3), dtype=np.uint8)
        frame[440:, :] = hud_rng.integers(0, 255, size=(136, 960, 3), dtype=np.uint8)
        frame[:250, 715:] = hud_rng.integers(0, 255, size=(250, 245, 3), dtype=np.uint8)
        frame[245:, :435] = hud_rng.integers(0, 255, size=(331, 435, 3), dtype=np.uint8)
        frame[:125, :300] = hud_rng.integers(0, 255, size=(125, 300, 3), dtype=np.uint8)
    return frame


def _ambient_shimmer(frame: np.ndarray, step: int) -> np.ndarray:
    out = frame.copy()
    x = 500 + (step % 6) * 12
    y = 200 + (step % 3) * 12
    delta = 24 if (step % 2 == 0) else -24
    patch = out[y : y + 36, x : x + 48].astype(np.int16) + delta
    out[y : y + 36, x : x + 48] = np.clip(patch, 0, 255).astype(np.uint8)
    return out


def _local_epoch(year: int, month: int, day: int, hour: int, minute: int, second: int) -> float:
    return datetime(year, month, day, hour, minute, second).timestamp()


def _log_line(ts_str: str, level: str, client: str, pid: int, body: str) -> str:
    return f"{ts_str} 123456789 9abcdef0 [{level} {client} {pid}] {body}\n"


class _FakeWin32Probe:
    def __init__(self, *, hung: bool = False, hwnd_ok: bool = True, pid_ok: bool = True):
        self.hung = hung
        self.hwnd_ok = hwnd_ok
        self.pid_ok = pid_ok
        self.calls: list[tuple[int, int, float | None]] = []

    def __call__(
        self, hwnd: int, pid: int, process_create_time: float | None = None
    ) -> Win32ProbeResult:
        self.calls.append((hwnd, pid, process_create_time))
        if not self.hwnd_ok:
            return Win32ProbeResult(False, False, None, "window_invalid")
        if not self.pid_ok:
            return Win32ProbeResult(True, False, None, "target_pid_mismatch")
        return Win32ProbeResult(True, True, self.hung, "")


def _make_liveness_env(
    tmp_path: Path,
    monkeypatch,
    *,
    predictions,
    read_fn=None,
    frame_fn=None,
    probe: _FakeWin32Probe | None = None,
    log_path: Path | None = None,
    liveness_config: LivenessConfig | None = None,
    fg_game=None,
    fg_game_set: bool = False,
    target_pid: int = 17904,
    target_hwnd: int = 777,
    process_create_time: float | None = None,
    wall_start: float | None = None,
    clock_step: float = 0.05,
    max_waits: int = 12,
    opportunity_tracker=None,
    down_keys_fn=None,
    worker_status_fn=None,
    preview: bool = False,
    practice: bool = True,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v224-liveness-model"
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
    config_file = tmp_path / "poe2_production_Config.ini"
    config_file.write_text(_WASD_CONFIG, encoding="utf-8")

    wall_init = wall_start if wall_start is not None else _local_epoch(2026, 12, 23, 18, 21, 30)
    created_ts = (
        process_create_time
        if process_create_time is not None
        else _local_epoch(2026, 12, 23, 18, 15, 0)
    )
    clock = [1000.0]
    wall = [wall_init]
    cancel = threading.Event()
    statuses: list[str] = []
    dispatched: list[tuple[str, dict | None]] = []
    wait_delays: list[float] = []
    source_counters: list[object] = []
    source_starts = [0]
    source_closes = [0]
    pred_seq = [0]
    read_seq = [0]
    pred_list = list(predictions)
    liveness_instances: list[VisionLiveness] = []
    feedback_offers: list[tuple] = []

    overlay_hb = tmp_path / "overlay_hb.json"
    status_file = tmp_path / "reflex_bot_status.json"
    stream_file = tmp_path / "continuous_stream_status.json"
    worker_file = tmp_path / "worker.json"
    for p in (overlay_hb, status_file, stream_file, worker_file):
        p.touch()
        os.utime(p, (wall[0], wall[0]))

    def touch_hb():
        for p in (overlay_hb, status_file, stream_file):
            os.utime(p, (wall[0], wall[0]))

    def advance_clock(dt: float):
        clock[0] += dt
        wall[0] += dt
        touch_hb()

    waits_count = [0]
    recovery_backoffs: list[float] = []
    orig_backoff = session._backoff_delay

    def tracked_backoff(streak, *, cap=2.0):
        delay = orig_backoff(streak, cap=cap)
        recovery_backoffs.append(delay)
        if len(recovery_backoffs) >= max_waits:
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
        return delay

    monkeypatch.setattr(session, "_backoff_delay", tracked_backoff)

    def fast_wait(delay=0.0):
        d = max(float(delay or 0.0), 0.02)
        advance_clock(d)
        waits_count[0] += 1
        if waits_count[0] >= max(max_waits * 120, 400):
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fast_wait)

    class FakeFrames:
        def __init__(self, fg, counter, *, native=False):
            self._fg = fg
            self._counter = counter
            source_counters.append(counter)

        def start(self):
            source_starts[0] += 1

        def read(self, timeout=0.3, after=None):
            read_seq[0] += 1
            if read_fn is not None:
                res = read_fn(
                    read_seq[0],
                    timeout,
                    after,
                    self._counter,
                    pred_seq,
                    clock,
                    wall,
                    advance_clock,
                    cancel,
                )
                if res is not None:
                    return res
            if timeout >= 0.2 and pred_seq[0] >= len(pred_list):
                cancel._vision_cancel_reason = "manual_stop"
                cancel.set()
                raise session._Stop(
                    "연습 AI를 중지했습니다.",
                    code="manual_stop",
                    category="",
                    cancel_reason="manual_stop",
                )
            fid = self._counter()
            t = clock[0]
            if after is not None and t <= after:
                t = after + 0.005
                advance_clock((t - clock[0]) + 0.005)
            img = (
                frame_fn(fid, read_seq[0], pred_seq[0], timeout)
                if frame_fn is not None
                else _world_frame(seed=fid)
            )
            return (
                dict(
                    ok=True,
                    gameHwnd=target_hwnd,
                    cropFallback=False,
                    captureStart=t,
                    frameId=fid,
                ),
                img,
            )

        def close(self):
            source_closes[0] += 1

    worker_starts = [0]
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
            worker_starts[0] += 1
            return True

        def spawn(self, cmd):
            return overlay_proc

        def stop(self, reason=""):
            self.exit_reason = reason
            self.cancelled.set()
            self.stop_event.set()

        def close_children(self):
            pass

    written_frame_id = [1]
    cursor_pos = [480, 230]

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        touch_hb()
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action == "status" and worker_status_fn is not None:
            return worker_status_fn(pred_seq[0], read_seq[0])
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
        estimate_hp_mp_ratio_bgr=Mock(return_value=(1.0, 1.0)),
        flat_drop_plates=Mock(return_value=()),
        _banner_visible=Mock(return_value=False),
        count_tab_overlay_wall_pixels_bgr=Mock(return_value=0),
    )

    def fake_read(path):
        if path == worker_file:
            return {"pid": 999}
        if path == overlay_hb:
            return {"pid": os.getpid(), "running": True, "ts": wall[0]}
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

    focus_restore = Mock(return_value=True)
    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        current_zone_name="Clearfell",
        game_target=Mock(return_value=(target_hwnd, target_pid)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
        FocusRecovery=SimpleNamespace(restore=focus_restore),
    )

    def fake_predict(frame):
        idx = pred_seq[0]
        pred_seq[0] += 1
        advance_clock(clock_step)
        raw = pred_list[min(idx, len(pred_list) - 1)]
        return raw(idx, clock, wall) if callable(raw) else raw

    def fake_encode(frame):
        pred_seq[0] += 1
        advance_clock(clock_step)
        return [0.05] * 96

    predictor = Mock()
    predictor.predict.side_effect = fake_predict
    predictor.encode = Mock(side_effect=fake_encode)
    predictor.reset = Mock()
    predictor.close = Mock()

    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=not practice),
        practice_ready=Mock(return_value=practice),
    )

    feedback_inst = Mock()
    feedback_inst.enabled = True
    feedback_inst.legacy = False
    feedback_inst.done = threading.Event()
    feedback_inst._opp_used = 0
    feedback_inst.opportunity_budget = 10
    feedback_inst.epoch = 0
    feedback_inst.offer.side_effect = lambda *args, **kwargs: feedback_offers.append(args)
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

    win32_probe = probe if probe is not None else _FakeWin32Probe(hung=False)
    cfg = liveness_config or LivenessConfig(
        frozen_screen_sec=2.0,
        idle_after_sec=0.4,
        no_frame_timeout_sec=1.5,
        os_poll_interval_sec=0.1,
        recovery_os_poll_interval_sec=0.05,
        log_poll_interval_sec=0.05,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.2,
        recovery_os_polls=2,
        deadlock_independent_moving_frames=4,
        deadlock_independent_min_sec=0.6,
        deadlock_independent_os_polls=2,
    )

    orig_build_liveness = getattr(session, "_build_liveness", None)

    def wrapped_build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
        eff_log = log_path if log_path is not None else (
            log_path_override if log_path_override is not None else Path(tmp_path / "missing_KakaoClient.txt")
        )
        eff_probe = win32_probe if win32_probe is not None else probe_ref
        if callable(orig_build_liveness):
            inst = orig_build_liveness(
                root=root,
                controller=controller,
                config=config or cfg,
                log_path=eff_log,
                win32_probe=eff_probe,
            )
        else:
            inst = VisionLiveness(
                config=config or cfg,
                log_path=eff_log,
                mono_clock=lambda: session.time.monotonic(),
                wall_clock=lambda: session.time.time(),
                win32_probe=eff_probe,
            )
        liveness_instances.append(inst)
        return inst

    log_path_override = log_path
    probe_ref = win32_probe

    activate_mock = Mock(return_value=(target_hwnd, target_pid, created_ts))
    client_mock = Mock(return_value=(0, 0, 960, 576))
    default_fg = fg_game if fg_game_set else (target_hwnd, target_pid, created_ts)

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: wall[0])
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    import ui_header_detector
    from play_runtime import vision_score_run, vision_score_scene
    orig_offer = vision_score_run.ScoreRun.offer

    def _wrapped_offer(self, frame, *a, **kw):
        predictor.encode(frame)
        return orig_offer(self, frame, *a, **kw)

    monkeypatch.setattr(vision_score_run.ScoreRun, "offer", _wrapped_offer)
    monkeypatch.setattr(
        ui_header_detector,
        "detect_ui_headers",
        lambda *a, **kw: SimpleNamespace(visible_panels=set(), chat_open=False, pause_menu_open=False),
    )
    monkeypatch.setattr(ui_header_detector, "flat_drop_plates", lambda *a, **kw: ())
    monkeypatch.setattr(vision_score_scene.Reader, "read_text", lambda *a, **kw: [])
    monkeypatch.setattr(session, "_score_frame_safety", lambda *a, **kw: "")
    monkeypatch.setattr(session, "_cursor_position", lambda: (cursor_pos[0], cursor_pos[1]))
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session, "_process_create_time", lambda p: created_ts if p == target_pid else None)
    monkeypatch.setattr(session, "_activate_game", activate_mock)
    monkeypatch.setattr(session, "_build_liveness", wrapped_build_liveness, raising=False)
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(
        session.demo,
        "_down",
        lambda vk: down_keys_fn(vk, read_seq[0], pred_seq[0]) if down_keys_fn else False,
    )
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: default_fg)
    monkeypatch.setattr(session.demo, "_target", lambda t: t)
    monkeypatch.setattr(session.demo, "_client", client_mock)
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))
    monkeypatch.setattr(session.demo, "client_view", lambda shot, img, rect: img)
    monkeypatch.setattr(session.demo, "_check_screen", Mock())
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    monkeypatch.setattr(skill_bar, "CONFIG", config_file)
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})),
    )

    for name, module in (
        ("controller", controller_mock),
        ("vision_io_core", bot_mock),
        ("vision_actions", vision_actions),
        ("vision_feedback", SimpleNamespace(Feedback=Mock(return_value=feedback_inst), executed=fake_executed)),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=Mock(return_value=False)))),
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
        wait_delays=recovery_backoffs,
        source_counters=source_counters,
        source_starts=source_starts,
        source_closes=source_closes,
        worker_starts=worker_starts,
        activate=activate_mock,
        focus_restore=focus_restore,
        client=client_mock,
        predictor=predictor,
        feedback=feedback_inst,
        feedback_offers=feedback_offers,
        liveness_instances=liveness_instances,
        probe=win32_probe,
        clock=clock,
        wall=wall,
        advance_clock=advance_clock,
        preview=preview,
        practice=practice,
    )


def test_resolve_client_log_path_local_state_and_kakao_fallback(tmp_path, monkeypatch):
    appdata = tmp_path / "AppData"
    state_dir = appdata / "Poe2Guide"
    state_dir.mkdir(parents=True)
    custom_log = tmp_path / "custom" / "KakaoClient.txt"
    custom_log.parent.mkdir(parents=True)
    custom_log.write_text("", encoding="utf-8")
    (state_dir / "user_state.json").write_text(
        json.dumps({"log_path": str(custom_log)}), encoding="utf-8"
    )
    monkeypatch.setenv("APPDATA", str(appdata))

    resolved = session._resolve_client_log_path(root=tmp_path / "training")
    assert resolved == custom_log

    (state_dir / "user_state.json").write_text(
        json.dumps({"log_path": str(tmp_path / "nonexistent.txt")}), encoding="utf-8"
    )
    fallback_log = tmp_path / "fallback" / "KakaoClient.txt"
    fallback_log.parent.mkdir(parents=True)
    fallback_log.write_text("", encoding="utf-8")
    from play_runtime import poe2_quest_goal_matcher as matcher

    monkeypatch.setattr(matcher, "find_poe2_log_path", lambda: fallback_log)
    assert session._resolve_client_log_path(root=tmp_path / "training") == fallback_log

    (state_dir / "user_state.json").write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(matcher, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(session, "_CLIENT_LOG_CANDIDATES", (), raising=False)
    assert session._resolve_client_log_path(root=tmp_path / "training") is None


@pytest.mark.parametrize("hung_source", ["os_hung", "deadlock_log"])
def test_preflight_blocks_before_activation_when_game_hung(tmp_path, monkeypatch, hung_source):
    log_file = tmp_path / "KakaoClient.txt"
    if hung_source == "deadlock_log":
        log_file.write_text(
            _log_line(
                "2026/12/23 18:21:24",
                "CRIT",
                "KakaoClient",
                17904,
                "Deadlock detected with timeout 15000ms running graph nodes MsgProc",
            )
            + _log_line(
                "2026/12/23 18:21:25",
                "INFO",
                "KakaoClient",
                17904,
                "@From SecretPlayerName: private chat text",
            ),
            encoding="utf-8",
        )
    else:
        log_file.write_text("", encoding="utf-8")

    probe = _FakeWin32Probe(hung=(hung_source == "os_hung"))
    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        probe=probe,
        log_path=log_file,
        fg_game=None,
        fg_game_set=True,
        max_waits=2,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    env.activate.assert_not_called()
    env.focus_restore.assert_not_called()
    env.client.assert_not_called()
    env.predictor.predict.assert_not_called()
    assert env.dispatched == []
    assert env.feedback_offers == []

    status_raw = env.status_path.read_text(encoding="utf-8")
    assert len(status_raw.encode("utf-8")) < 4096
    assert "SecretPlayerName" not in status_raw
    diag = json.loads(status_raw)
    assert diag["liveness"]["state"] == "game_hung"
    assert diag["liveness"]["safe_for_window_calls"] is False
    assert diag["recoveries"].get("game_hung", 0) >= 1

    history_files = list(env.history_dir.glob("session_*.json"))
    assert len(history_files) == 1
    rec_raw = history_files[0].read_text(encoding="utf-8")
    assert "SecretPlayerName" not in rec_raw
    rec = json.loads(rec_raw)
    assert set(rec.keys()) == _HISTORY_TOP_KEYS
    assert rec["summary"]["liveness"]["state"] == "game_hung"


def test_deadlock_log_mid_session_gates_prediction_dispatch_feedback_and_opportunity(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text("", encoding="utf-8")
    deadlock_written = [False]

    class FakeOppTracker:
        def __init__(self):
            self._min_sample_interval = 0.05
            self._max_sample_gap = 3.5
            self._episode_emitted = False
            self._move_start = None
            self.observed = []
            self.resets = 0

        def reset(self):
            self.resets += 1

        def observe(self, frame, t, *, bot, feedback, eligible):
            self.observed.append(t)
            return None

    tracker = FakeOppTracker()

    def read_then_deadlock(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if timeout >= 0.2 and pred_seq[0] >= 1 and not deadlock_written[0]:
            deadlock_written[0] = True
            advance(0.1)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    _log_line(
                        "2026/12/23 18:21:30",
                        "CRIT",
                        "KakaoClient",
                        17904,
                        "Deadlock detected with timeout 15000ms running graph nodes MsgProc",
                    )
                )
        return None

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        ],
        read_fn=read_then_deadlock,
        log_path=log_file,
        opportunity_tracker=tracker,
        max_waits=2,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert deadlock_written[0] is True
    assert env.predictor.encode.call_count == 1
    assert len(env.dispatched) <= 2
    if any(a == "vision_hold" for a, _ in env.dispatched):
        assert env.dispatched[-1][0] == "vision_release"
    assert env.worker_starts[0] == 1
    assert len(tracker.observed) == 0
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["state"] == "game_hung"
    assert diag["liveness"]["deadlock_log_active"] is True
    assert diag["recoveries"].get("game_hung", 0) >= 1


def test_frozen_screen_gates_prediction_dispatch_and_opportunity_while_normal_idle_allowed(tmp_path, monkeypatch):
    base = _world_frame(seed=33)

    class FakeOppTracker:
        def __init__(self):
            self._min_sample_interval = 0.05
            self._max_sample_gap = 3.5
            self._episode_emitted = False
            self._move_start = None
            self.observed_times = []
            self.resets = 0

        def reset(self):
            self.resets += 1

        def observe(self, frame, t, *, bot, feedback, eligible):
            self.observed_times.append(t)
            return None

    idle_tracker = FakeOppTracker()
    env_idle = _make_liveness_env(
        tmp_path / "idle",
        monkeypatch,
        predictions=[
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0},
        ],
        frame_fn=lambda fid, rseq, pseq, timeout: _ambient_shimmer(base, fid),
        opportunity_tracker=idle_tracker,
        clock_step=0.1,
    )
    session.run(env_idle.root, env_idle.cancel, env_idle.statuses.append, preview=False, practice=True)
    assert env_idle.predictor.encode.call_count == 4
    assert len(idle_tracker.observed_times) == 0
    diag_idle = json.loads(env_idle.status_path.read_text(encoding="utf-8"))
    assert diag_idle["liveness"]["states"].get("healthy_idle", 0) >= 1
    assert diag_idle["recoveries"].get("frozen_screen", 0) == 0

    frozen_tracker = FakeOppTracker()
    frozen_reads = [0]

    def read_frozen(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if timeout < 0.2:
            if after is not None and clock[0] <= after:
                advance((after - clock[0]) + 0.01)
            fid = 1 if frozen_reads[0] >= 1 else counter()
            img = _world_frame(seed=33, hud_noise=200 + fid)
            return (
                dict(
                    ok=True,
                    gameHwnd=777,
                    cropFallback=False,
                    captureStart=clock[0],
                    frameId=fid,
                ),
                img,
            )
        if frozen_reads[0] >= 6:
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
            raise session._Stop("done", code="manual_stop", category="", cancel_reason="manual_stop")
        frozen_reads[0] += 1
        advance(0.6)
        fid = counter() if frozen_reads[0] == 1 else 1
        img = _world_frame(seed=33, hud_noise=100 + fid)
        return (
            dict(
                ok=True,
                gameHwnd=777,
                cropFallback=False,
                captureStart=clock[0],
                frameId=fid,
            ),
            img,
        )

    env_frozen = _make_liveness_env(
        tmp_path / "frozen",
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 12,
        read_fn=read_frozen,
        liveness_config=LivenessConfig(
            frozen_screen_sec=2.0,
            idle_after_sec=0.4,
            no_frame_timeout_sec=10.0,
            os_poll_interval_sec=0.1,
            recovery_os_poll_interval_sec=0.05,
        ),
        opportunity_tracker=frozen_tracker,
        max_waits=10,
    )
    session.run(env_frozen.root, env_frozen.cancel, env_frozen.statuses.append, preview=False, practice=True)

    assert env_frozen.predictor.encode.call_count < frozen_reads[0]
    assert len(frozen_tracker.observed_times) == 0
    diag_frozen = json.loads(env_frozen.status_path.read_text(encoding="utf-8"))
    assert diag_frozen["liveness"]["state"] == "frozen_screen"
    assert diag_frozen["liveness"]["states"].get("frozen_screen", 0) >= 1
    assert diag_frozen["recoveries"].get("frozen_screen", 0) >= 1


def test_wgc_restart_keeps_single_frame_id_generator_preserves_liveness_and_rejects_first_frozen_frame(
    tmp_path, monkeypatch
):
    still = _world_frame(seed=77)
    seen_frame_ids: list[int] = []
    phase = ["freeze"]
    no_frame_burst = [0]
    restarted_frozen_sent = [0]
    freeze_count = [0]

    def read_freeze_then_restart_loop(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if rseq >= 60:
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
            raise session._Stop("done", code="manual_stop", category="", cancel_reason="manual_stop")
        if timeout < 0.2:
            if after is not None and clock[0] <= after:
                advance((after - clock[0]) + 0.01)
            fid = counter()
            seen_frame_ids.append(fid)
            return (
                dict(
                    ok=True,
                    gameHwnd=777,
                    cropFallback=False,
                    captureStart=clock[0],
                    frameId=fid,
                ),
                still,
            )
        if phase[0] == "freeze":
            freeze_count[0] += 1
            advance(1.2)
            fid = seen_frame_ids[0] if seen_frame_ids else counter()
            if fid not in seen_frame_ids:
                seen_frame_ids.append(fid)
            if freeze_count[0] >= 3:
                phase[0] = "no_frame_1"
            return (
                dict(
                    ok=True,
                    gameHwnd=777,
                    cropFallback=False,
                    captureStart=clock[0],
                    frameId=fid,
                ),
                still,
            )
        if phase[0] == "no_frame_1":
            no_frame_burst[0] += 1
            advance(0.5)
            if no_frame_burst[0] >= 4:
                phase[0] = "first_frozen_after_restart"
                no_frame_burst[0] = 0
            return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None
        if phase[0] == "first_frozen_after_restart":
            restarted_frozen_sent[0] += 1
            advance(0.05)
            fid = counter()
            seen_frame_ids.append(fid)
            phase[0] = "no_frame_2"
            return (
                dict(
                    ok=True,
                    gameHwnd=777,
                    cropFallback=False,
                    captureStart=clock[0],
                    frameId=fid,
                ),
                still,
            )
        advance(0.5)
        return dict(ok=False, nativeFatal=False, error="NO_FRESH_FRAME"), None

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 20,
        read_fn=read_freeze_then_restart_loop,
        liveness_config=LivenessConfig(
            frozen_screen_sec=2.0,
            idle_after_sec=0.4,
            no_frame_timeout_sec=10.0,
            os_poll_interval_sec=0.1,
            recovery_os_poll_interval_sec=0.05,
        ),
        max_waits=6,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert len(env.liveness_instances) == 1
    assert env.source_starts[0] >= 2
    assert len(set(env.source_counters)) == 1
    assert seen_frame_ids == sorted(seen_frame_ids)
    assert len(seen_frame_ids) == len(set(seen_frame_ids))
    assert restarted_frozen_sent[0] >= 1

    assert len(env.wait_delays) >= 3
    assert env.wait_delays[-1] > env.wait_delays[0]
    assert max(env.wait_delays) <= 4.0

    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["states"].get("frozen_screen", 0) >= 1
    assert diag["liveness"]["states"].get("no_frame", 0) >= 1


def test_recovery_requires_distinct_moving_frames_and_healthy_os_before_resuming(tmp_path, monkeypatch):
    still = _world_frame(seed=91)
    ping_a = _world_frame(seed=91, shift=12)
    ping_b = _world_frame(seed=91, shift=26)
    move_1 = _world_frame(seed=91, shift=40)
    move_2 = _world_frame(seed=91, shift=56)
    move_3 = _world_frame(seed=91, shift=72)
    move_4 = _world_frame(seed=91, shift=88)

    script = [
        (0.05, still),
        (2.2, still),
        (0.15, ping_a),
        (0.15, ping_b),
        (0.15, ping_a),
        (0.15, ping_b),
        (0.15, move_1),
        (0.15, move_2),
        (0.15, move_3),
        (0.15, move_4),
    ]
    idx_box = [0]
    pred_at_step: list[int] = []

    def read_recovery_script(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if timeout < 0.2:
            if after is not None and clock[0] <= after:
                advance((after - clock[0]) + 0.01)
            fid = counter()
            cur_img = script[min(max(idx_box[0] - 1, 0), len(script) - 1)][1]
            return (
                dict(ok=True, gameHwnd=777, cropFallback=False, captureStart=clock[0], frameId=fid),
                cur_img,
            )
        if idx_box[0] >= len(script):
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
            raise session._Stop("done", code="manual_stop", category="", cancel_reason="manual_stop")
        dt, img = script[idx_box[0]]
        step_i = idx_box[0]
        idx_box[0] += 1
        advance(dt)
        fid = 1 if step_i == 1 else counter()
        pred_at_step.append(pred_seq[0])
        return (
            dict(ok=True, gameHwnd=777, cropFallback=False, captureStart=clock[0], frameId=fid),
            img,
        )

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 10,
        read_fn=read_recovery_script,
        liveness_config=LivenessConfig(
            frozen_screen_sec=2.0,
            idle_after_sec=0.4,
            no_frame_timeout_sec=3.0,
            os_poll_interval_sec=0.1,
            recovery_os_poll_interval_sec=0.05,
            recovery_moving_frames=3,
            recovery_min_span_sec=0.25,
            recovery_os_polls=2,
        ),
        max_waits=5,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert pred_at_step[:7] == [0, 1, 1, 1, 1, 1, 1]
    assert pred_at_step[-1] > 1
    assert env.predictor.encode.call_count >= 3
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["states"].get("frozen_screen", 0) >= 1
    assert diag["liveness"]["states"].get("recovering", 0) >= 1
    assert diag["liveness"]["recoveries_completed"] >= 1
    assert diag["liveness"]["state"] == "healthy"


@pytest.mark.parametrize("stage_hung", ["allow", "worker"])
def test_mid_step_hung_blocks_dispatch_in_allow_and_worker(tmp_path, monkeypatch, stage_hung):
    probe = _FakeWin32Probe(hung=False)

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        probe=probe,
        max_waits=2,
    )

    orig_encode = env.predictor.encode.side_effect
    post_encode_preflights = [0]
    orig_probe_call = _FakeWin32Probe.__call__

    def encode_and_arm(frame):
        res = orig_encode(frame)
        env.advance_clock(0.15)
        return res

    env.predictor.encode.side_effect = encode_and_arm

    def staged_probe(self, hwnd, pid, process_create_time=None):
        if self is probe and env.predictor.encode.call_count >= 1:
            post_encode_preflights[0] += 1
            if (stage_hung == "allow" and post_encode_preflights[0] >= 1) or (
                stage_hung == "worker" and post_encode_preflights[0] >= 2
            ):
                self.hung = True
        return orig_probe_call(self, hwnd, pid, process_create_time)

    monkeypatch.setattr(_FakeWin32Probe, "__call__", staged_probe)
    orig_guard = session.demo._guard

    def advance_between_preflights():
        if env.predictor.encode.call_count >= 1:
            env.advance_clock(0.15)
        return orig_guard()

    from play_runtime.vision_score_policy import ScorePolicy

    monkeypatch.setattr(
        ScorePolicy,
        "choose",
        lambda self, s, actions, *adj: (setattr(self, "chosen_probability", 1.0) or next((i for i, row in enumerate(actions) if row[1] > 0.5), 0)),
    )
    monkeypatch.setattr(session.demo, "_guard", advance_between_preflights)

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert [item for item in env.dispatched if item[0] != "vision_release"] == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["state"] == "game_hung"


def test_real_target_stale_or_unverified_hwnd_never_fails_open(tmp_path, monkeypatch):
    class InvalidUser32:
        def IsWindow(self, hwnd):
            return 0

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            return 0

        def IsHungAppWindow(self, hwnd):
            return 0

    real_probe = DefaultWin32Probe(user32=InvalidUser32(), create_time_fn=lambda p: None)
    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        probe=real_probe,
        fg_game=None,
        fg_game_set=True,
        max_waits=2,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    env.activate.assert_not_called()
    env.predictor.predict.assert_not_called()
    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["safe_for_window_calls"] is False
    assert diag["liveness"]["allow_play"] is False


def test_default_liveness_probe_always_uses_real_win32_probe_and_default_config(monkeypatch):
    assert not hasattr(session, "_is_mocked_target_env")
    probe = session._default_liveness_probe()
    assert isinstance(probe, DefaultWin32Probe)
    gate = session._build_liveness()
    assert isinstance(gate._win32_probe, DefaultWin32Probe)
    assert gate.config == LivenessConfig()

    class UnknownFrames:
        pass

    UnknownFrames.__module__ = "unknown_external_module"

    def unknown_client(hwnd):
        return (0, 0, 960, 576)

    unknown_client.__module__ = "unknown_external_module"

    def unknown_check_screen(bot, frame):
        return None

    unknown_check_screen.__module__ = "unknown_external_module"

    monkeypatch.setattr(session.demo, "GameFrames", UnknownFrames)
    monkeypatch.setattr(session.demo, "_client", unknown_client)
    monkeypatch.setattr(session.demo, "_check_screen", unknown_check_screen)

    probe_unknown = session._default_liveness_probe()
    assert isinstance(probe_unknown, DefaultWin32Probe)
    gate_unknown = session._build_liveness()
    assert isinstance(gate_unknown._win32_probe, DefaultWin32Probe)
    assert gate_unknown.config == LivenessConfig()

    custom_probe = _FakeWin32Probe(hung=False)
    gate_injected = session._build_liveness(win32_probe=custom_probe)
    assert gate_injected._win32_probe is custom_probe
    assert gate_injected.config == LivenessConfig()


def test_esc_stop_works_immediately_during_liveness_block(tmp_path, monkeypatch):
    probe = _FakeWin32Probe(hung=True)
    esc_armed = [False]

    def press_esc_after_hung_wait(vk, rseq, pseq):
        if vk == 27 and esc_armed[0]:
            return True
        return False

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        probe=probe,
        fg_game=None,
        fg_game_set=True,
        down_keys_fn=press_esc_after_hung_wait,
        max_waits=10,
    )
    orig_wait = env.cancel.wait

    def arm_esc_on_wait(delay=0.0):
        esc_armed[0] = True
        return orig_wait(delay)

    monkeypatch.setattr(env.cancel, "wait", arm_esc_on_wait)

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    env.activate.assert_not_called()
    assert [item for item in env.dispatched if item[0] != "vision_release"] == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["state"] == "game_hung"
    assert diag["reason_code"] == "escape"
    assert diag["running"] is False


def test_preview_mode_gates_prediction_when_game_hung(tmp_path, monkeypatch):
    probe = _FakeWin32Probe(hung=True)
    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        probe=probe,
        preview=True,
        practice=False,
        max_waits=2,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=True, practice=False)

    env.client.assert_not_called()
    env.predictor.predict.assert_not_called()
    assert [item for item in env.dispatched if item[0] != "vision_release"] == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["state"] == "game_hung"
    assert diag["recoveries"].get("game_hung", 0) >= 1


def test_deadlock_recovery_log_requires_distinct_frames_and_preserves_user_input_guard(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line(
            "2026/12/23 18:21:25",
            "CRIT",
            "KakaoClient",
            17904,
            "Deadlock detected with timeout 15000ms running graph nodes MsgProc",
        ),
        encoding="utf-8",
    )
    probe = _FakeWin32Probe(hung=True)
    recovered_written = [False]
    user_seq_bumped = [False]
    move_frames = [_world_frame(seed=120 + i * 17) for i in range(6)]
    frame_idx = [0]

    def read_after_log_recovery(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if timeout < 0.2:
            if after is not None and clock[0] <= after:
                advance((after - clock[0]) + 0.01)
            fid = counter()
            cur = move_frames[min(max(frame_idx[0] - 1, 0), len(move_frames) - 1)]
            return (
                dict(ok=True, gameHwnd=777, cropFallback=False, captureStart=clock[0], frameId=fid),
                cur,
            )
        if frame_idx[0] >= len(move_frames):
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
            raise session._Stop("done", code="manual_stop", category="", cancel_reason="manual_stop")
        advance(0.15)
        img = move_frames[frame_idx[0]]
        frame_idx[0] += 1
        fid = counter()
        return (
            dict(ok=True, gameHwnd=777, cropFallback=False, captureStart=clock[0], frameId=fid),
            img,
        )

    def worker_status_with_user_input(pseq, rseq):
        if pseq >= 1 and not user_seq_bumped[0]:
            user_seq_bumped[0] = True
            return {
                "ok": True,
                "pid": 999,
                "emergencyStopped": False,
                "userInputSeq": 1,
                "userMouseTouchSeq": 0,
            }
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 1 if user_seq_bumped[0] else 0,
            "userMouseTouchSeq": 0,
        }

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 6,
        read_fn=read_after_log_recovery,
        probe=probe,
        log_path=log_file,
        worker_status_fn=worker_status_with_user_input,
        max_waits=6,
    )
    orig_wait = env.cancel.wait

    def recover_on_first_wait(delay=0.0):
        if not recovered_written[0]:
            recovered_written[0] = True
            probe.hung = False
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    _log_line(
                        "2026/12/23 18:21:31",
                        "INFO",
                        "KakaoClient",
                        17904,
                        "Recovered from deadlock",
                    )
                )
        return orig_wait(delay)

    monkeypatch.setattr(env.cancel, "wait", recover_on_first_wait)

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert recovered_written[0] is True
    assert user_seq_bumped[0] is True
    assert env.predictor.predict.call_count <= 3
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["liveness"]["states"].get("game_hung", 0) >= 1
    assert diag["liveness"]["states"].get("recovering", 0) >= 1
    assert diag["liveness"]["recoveries_completed"] >= 1
    assert diag["recoveries"].get("user_input", 0) >= 1
