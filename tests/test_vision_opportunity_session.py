import hashlib
import json
import math
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as real_bot
from play_runtime import vision_actions as real_vision_actions
from play_runtime import vision_opportunity
from play_runtime import vision_session as session
from play_runtime.vision_feedback import Feedback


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


def _clean_hud_frame(seed=0):
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    frame[70:450, 90:870] = rng.integers(20, 42, size=(380, 780, 3), dtype=np.uint8)
    y0 = int(576 * 0.795)
    strip_h = max(6, int(576 * 0.035))
    strip_top = 576 - strip_h
    frame[strip_top:strip_top + strip_h // 2, int(960 * 0.32):int(960 * 0.68)] = 20
    frame[strip_top + strip_h // 2:, int(960 * 0.32):int(960 * 0.68)] = 150
    sk_y0 = y0 + int(576 * 0.08)
    sk_y1 = y0 + int(576 * 0.18)
    sk_x0 = int(960 * 0.735)
    sk_x1 = int(960 * 0.865)
    frame[sk_y0:sk_y1:2, sk_x0:sk_x1] = 160
    frame[sk_y0 + 1:sk_y1:2, sk_x0:sk_x1] = 30
    left_w = int(960 * 0.13)
    frame[y0:, :left_w:2] = (20, 20, 170)
    frame[y0:, 1:left_w:2] = (10, 10, 40)
    hp_y0, hp_y1 = int(576 * 0.82), int(576 * 0.97)
    hp_x0, hp_x1 = int(960 * 0.025), int(960 * 0.105)
    frame[hp_y0:hp_y1, hp_x0:hp_x1] = (10, 15, 220)
    frame[hp_y0:hp_y1, hp_x0:hp_x1:2] = (10, 15, 130)
    right_x0 = int(960 * 0.87)
    frame[y0:, right_x0::2] = (190, 25, 15)
    frame[y0:, right_x0 + 1::2] = (45, 10, 10)
    mp_x0, mp_x1 = int(960 * 0.895), int(960 * 0.975)
    frame[hp_y0:hp_y1, mp_x0:mp_x1] = (220, 30, 10)
    frame[hp_y0:hp_y1, mp_x0:mp_x1:2] = (120, 20, 10)
    return frame


def _marsh_camp_frame(seed=0):
    out = _clean_hud_frame(seed)
    out[168:268, 426:534] = (230, 190, 180)
    out[272:348, 207:319] = (220, 110, 60)
    return out


def _corridor_frame(seed=0):
    frame = _clean_hud_frame(seed)
    cv2.line(frame, (360, 170), (660, 170), (225, 130, 35), 2)
    cv2.line(frame, (360, 350), (660, 350), (225, 130, 35), 2)
    cv2.line(frame, (360, 170), (360, 350), (225, 130, 35), 2)
    return frame


def _enemy_boxes(x=620, y=280):
    hp = {
        "x": x - 26,
        "y": y - 30,
        "w": 52,
        "h": 60,
        "kind": "hp_bar",
        "aimX": x,
        "aimY": y,
        "barPixels": 24,
    }
    mot = {
        "x": x - 22,
        "y": y - 24,
        "w": 44,
        "h": 48,
        "kind": "motion",
        "aimX": x + 2,
        "aimY": y + 1,
        "flowX": -2.5,
        "flowY": 0.4,
        "flowMag": 2.53,
    }
    return [hp], [mot]


def _pulsing_hazard_frame(seed, radius):
    frame = _clean_hud_frame(seed)
    cv2.circle(frame, (480, 271), radius, (20, 25, 220), -1)
    hz = {
        "x": 480 - radius,
        "y": 271 - radius,
        "w": radius * 2,
        "h": radius * 2,
        "cx": 480,
        "cy": 271,
        "kind": "aoe",
    }
    return frame, [hz]


def _valid_bfs_result():
    wall_mask = np.zeros((320, 760), dtype=np.uint8)
    wall_mask[10:12, 10:90] = 255
    return (
        2,
        "E",
        0.9,
        0.0,
        {
            "originImg": (480, 271),
            "pathImg": [(480, 271), (550, 270), (620, 270), (720, 270)],
            "goalImg": (720, 270),
            "moveImg": (620, 270),
            "goalKind": "corridor",
            "renderInfo": {
                "usedTabRidge": True,
                "wallMaskRoi": wall_mask,
                "fogMaskRoi": np.zeros((320, 760), dtype=np.uint8),
            },
        },
    )


def _setup_env(
    tmp_path,
    monkeypatch,
    *,
    frames_spec,
    use_real_feedback=False,
    enable_feedback_markers=True,
    feedback_override=None,
    opportunity_module_override=None,
    bot_minimal=False,
    hp_boxes=None,
    motion_boxes=None,
    hazards_fn=None,
    bfs_result=None,
    shift=(0.0, 0.0, 0.0),
    hud_ok=True,
    panel_open=False,
    panel_veto_fn=None,
    check_screen_fn=None,
    overlay_healthy_fn=None,
    worker_status_fn=None,
    call_worker_fn=None,
    target_fn=None,
    game_target_fn=None,
    down_keys_fn=None,
    guard_fn=None,
    actions_override=None,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v222-opportunity-candidate"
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

    root = tmp_path / "training"
    root.mkdir(parents=True, exist_ok=True)
    if enable_feedback_markers:
        (root / "vision_auto.enabled").touch()
        (root / "vision_judge.enabled").touch()

    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(_WASD_CONFIG, encoding="utf-8")

    clock = [100.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    step_idx = [0]
    current_frame = [None]
    current_spec = [None]

    def fast_wait(delay=0.0):
        clock[0] += max(float(delay or 0.0), 0.02)
        return cancel.is_set()

    monkeypatch.setattr(cancel, "wait", fast_wait)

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
    worker_starts = [0]
    current_worker_pid = [9001]

    class FakeFrames:
        def __init__(self, fg, counter):
            self.fg = fg

        def start(self):
            pass

        def read(self, timeout=0.3, after=None):
            if timeout < 0.2:
                t = max(clock[0], (after or 0.0) + 0.005)
                clock[0] = t + 0.005
                return (
                    dict(
                        ok=True,
                        gameHwnd=current_hwnd[0],
                        cropFallback=False,
                        captureStart=t,
                        frameId=written_frame_id[0] + 1000,
                    ),
                    current_frame[0],
                )
            if step_idx[0] >= len(frames_spec):
                cancel._vision_cancel_reason = "manual_stop"
                cancel.set()
                raise session._Stop("연습 AI를 중지했습니다.", code="manual_stop", category="", cancel_reason="manual_stop")
            spec = frames_spec[step_idx[0]]
            step_idx[0] += 1
            current_spec[0] = spec
            if "on_step" in spec:
                spec["on_step"](step_idx[0])
            frame = spec["frame"]
            current_frame[0] = frame
            cap_t = spec["t"]
            clock[0] = cap_t + spec.get("capture_age", 0.01)
            shot = dict(
                ok=spec.get("shot_ok", True),
                gameHwnd=spec.get("shot_hwnd", current_hwnd[0]),
                cropFallback=spec.get("crop_fallback", False),
                captureStart=cap_t,
                frameId=step_idx[0],
            )
            return shot, frame

        def close(self):
            pass

    current_hwnd = [77]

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
            worker_starts[0] += 1
            wpid = 9000 + worker_starts[0]
            current_worker_pid[0] = wpid
            self.worker = FakeProc(wpid)
            return True

        def spawn(self, cmd):
            return FakeProc(998)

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

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
        if action == "shutdown":
            return {"ok": True}
        if action == "status":
            if worker_status_fn is not None:
                custom = worker_status_fn(step_idx[0], current_worker_pid[0])
                if custom is not None:
                    return custom
            return {
                "ok": True,
                "pid": current_worker_pid[0],
                "emergencyStopped": False,
                "userInputSeq": 0,
                "userMouseTouchSeq": 0,
            }
        if call_worker_fn is not None:
            custom = call_worker_fn(action, params, step_idx[0])
            if custom is not None:
                if custom.get("ok") is True:
                    dispatched.append((action, params))
                return custom
        dispatched.append((action, params))
        return {"ok": True}

    hp_list = list(hp_boxes or [])
    hp_targets = [(b["aimX"], b["aimY"], math.hypot(b["aimX"] - 480, b["aimY"] - 271), False) for b in hp_list]
    mot_list = list(motion_boxes or [])
    mot_targets = [(b["aimX"], b["aimY"], math.hypot(b["aimX"] - 480, b["aimY"] - 271), False) for b in mot_list]

    def fake_hazards(frame, prev_proj_centers=None, ignore_mask=None):
        if hazards_fn is not None:
            return hazards_fn(step_idx[0], frame)
        return []

    bot_fields = dict(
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
                waypoints=[],
                exits=[],
                goals=[],
                forbidden=np.zeros((576, 960), dtype=np.uint8),
                waypoint_mask=np.zeros((576, 960), dtype=np.uint8),
                attack_mask=np.zeros((576, 960), dtype=np.uint8),
            )
        ),
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
    )
    if not bot_minimal:
        bot_fields.update(
            is_active_ingame_hud_bgr=Mock(side_effect=lambda f: hud_ok(step_idx[0]) if callable(hud_ok) else hud_ok),
            estimate_hp_mp_ratio_bgr=Mock(return_value=(0.85, 0.75)),
            detect_any_ui_panel_open_bgr=Mock(side_effect=lambda f: panel_open(step_idx[0]) if callable(panel_open) else panel_open),
            detect_world_or_waypoint_ui_bgr=Mock(return_value=False),
            build_overlay_ignore_mask=Mock(return_value=np.zeros((576, 960), dtype=np.uint8)),
            detect_monsters_with_boxes_bgr=Mock(return_value=(hp_targets, hp_list)),
            detect_moving_monsters_with_boxes_bgr=Mock(return_value=(mot_targets, mot_list)),
            _motion_overlaps_hp_body=real_bot._motion_overlaps_hp_body,
            detect_danger_hazards_bgr=Mock(side_effect=fake_hazards),
            _point_hits_hazard=real_bot._point_hits_hazard,
            estimate_background_shift_vec=Mock(return_value=shift),
            choose_bfs_frontier_direction_from_map_bgr=Mock(return_value=bfs_result),
        )
    bot_mock = SimpleNamespace(**bot_fields)

    def fake_read(path):
        if path == worker_file:
            return {"pid": current_worker_pid[0]}
        if path == overlay_hb:
            healthy = overlay_healthy_fn(step_idx[0]) if overlay_healthy_fn else True
            if healthy:
                return {"pid": 998, "running": True, "ts": now}
            return {}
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

    def default_game_target():
        if game_target_fn is not None:
            res = game_target_fn(step_idx[0])
            if res is not None:
                current_hwnd[0] = res[0]
            return res
        return (current_hwnd[0], 123)

    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        game_target=Mock(side_effect=default_game_target),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
        FocusRecovery=SimpleNamespace(restore=Mock(return_value=True)),
    )

    def fake_predict(frame):
        spec = current_spec[0] or {}
        clock[0] += spec.get("predict_delay", 0.01)
        return spec.get("prediction", {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.0})

    predictor = Mock()
    predictor.predict.side_effect = fake_predict
    bridge = SimpleNamespace(
        Predictor=Mock(return_value=predictor),
        model_ready=Mock(return_value=False),
        practice_ready=Mock(return_value=True),
    )

    def fake_target(target):
        if target_fn is not None:
            return target_fn(step_idx[0], target)
        return target

    def fake_check_screen(bot, frame):
        if check_screen_fn is not None:
            return check_screen_fn(step_idx[0], bot, frame)
        return None

    def fake_panel_veto(frame):
        if panel_veto_fn is not None:
            return panel_veto_fn(step_idx[0], frame)
        return False

    def fake_down(vk):
        if down_keys_fn is not None:
            return vk in down_keys_fn(step_idx[0])
        return False

    def fake_guard(*, defer_ctrl=False):
        if guard_fn is not None:
            return guard_fn(step_idx[0])
        return False

    if use_real_feedback:
        real_fb_holder = []

        def make_fb(r, b):
            fb = Feedback(r, b)
            fb.prepare = lambda frame, actions, cursor: (frame, actions, cursor)
            real_fb_holder.append(fb)
            return fb

        fb_factory = make_fb
        fb_ref = real_fb_holder
    elif feedback_override is not None:
        fb_factory = Mock(return_value=feedback_override)
        fb_ref = feedback_override
    else:
        fb_mock = SimpleNamespace(
            offer=Mock(),
            offer_opportunity=Mock(return_value=True),
            close=Mock(),
            epoch=0,
            enabled=True,
        )
        fb_factory = Mock(return_value=fb_mock)
        fb_ref = fb_mock

    live_trainer_inst = Mock()
    actions_inst = actions_override if actions_override is not None else real_vision_actions.VisionActions()

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(real_vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session, "_process_create_time", lambda pid: 1.0)
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session.demo, "_guard", fake_guard)
    monkeypatch.setattr(session.demo, "_down", fake_down)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (current_hwnd[0], 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", fake_target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, None))
    monkeypatch.setattr(session.demo, "_check_screen", fake_check_screen)
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", Mock(return_value="Ice_Shot"))
    monkeypatch.setattr(skill_bar, "catalog", Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary")})))

    va_module = SimpleNamespace(
        VisionActions=Mock(return_value=actions_inst),
        _point=real_vision_actions._point,
        _plan=real_vision_actions._plan,
        is_walk_only=real_vision_actions.is_walk_only,
        drop_reason=real_vision_actions.drop_reason,
    )

    modules = [
        ("controller", controller_mock),
        ("poe2_local_reflex_bot", bot_mock),
        ("vision_actions", va_module),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=fb_factory,
                executed=lambda action, params, bindings: ["move_up"] if action == "walk_pulse" else ["skill_5"],
            ),
        ),
        ("legacy_safety", SimpleNamespace(load_veto=Mock(return_value=fake_panel_veto))),
        ("vision_live_training", SimpleNamespace(LiveTrainer=Mock(return_value=live_trainer_inst))),
    ]
    if opportunity_module_override is not None:
        modules.append(("vision_opportunity", opportunity_module_override))
    else:
        modules.append(("vision_opportunity", vision_opportunity))
    for name, mod in modules:
        monkeypatch.setitem(sys.modules, f"play_runtime.{name}", mod)
        monkeypatch.setattr(play_runtime, name, mod, raising=False)

    return SimpleNamespace(
        root=root,
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        feedback=fb_ref,
        bot=bot_mock,
        actions=actions_inst,
        clock=clock,
        step_idx=step_idx,
        history_dir=root / "vision_session_history",
    )


def test_true_idle_attack_emits_once_and_writes_masked_feedback_pair(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()
    frames = [
        {"t": 100.0, "frame": _clean_hud_frame(1)},
        {"t": 100.5, "frame": _clean_hud_frame(2)},
        {"t": 101.0, "frame": _clean_hud_frame(3)},
        {"t": 101.6, "frame": _clean_hud_frame(4)},
        {"t": 101.9, "frame": _clean_hud_frame(5)},
        {"t": 102.5, "frame": _clean_hud_frame(6)},
        {"t": 104.5, "frame": _clean_hud_frame(7)},
    ]
    env = _setup_env(
        tmp_path,
        monkeypatch,
        frames_spec=frames,
        use_real_feedback=True,
        hp_boxes=hp,
        motion_boxes=mot,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    manifests = list(env.root.glob("vision_pending/*/manifest.jsonl"))
    assert len(manifests) == 1
    rows = [json.loads(line) for line in manifests[0].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["opportunity"] == "idle_attack"
    assert row["actions"] == []
    assert row["cursor"] is None
    assert row["t"] == pytest.approx(101.6)
    assert (manifests[0].parent / "closed.flag").exists()
    for key in ("frame", "after"):
        img = cv2.imdecode(np.frombuffer((manifests[0].parent / row[key]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert not img[248:, :440].any()
        assert int(img[240:, :448].max()) <= 4

    history_files = list(env.history_dir.glob("session_*.json"))
    assert len(history_files) == 1
    rec = json.loads(history_files[0].read_text(encoding="utf-8"))
    assert set(rec.keys()) == _HISTORY_TOP_KEYS


def test_true_idle_evade_and_move_and_right_cursor_empty_predictions(tmp_path, monkeypatch):
    f1, hz1 = _pulsing_hazard_frame(11, 34)
    f2, hz2 = _pulsing_hazard_frame(12, 42)
    f3, hz3 = _pulsing_hazard_frame(13, 48)
    hz_map = {1: hz1, 2: hz2, 3: hz3}
    evade_env = _setup_env(
        tmp_path / "evade",
        monkeypatch,
        frames_spec=[
            {"t": 200.0, "frame": f1, "prediction": {"keys": [], "cursor": [0.82, 0.4], "confidence": 0.0}},
            {"t": 201.6, "frame": f2, "prediction": {"keys": [], "cursor": [0.82, 0.4], "confidence": 0.0}},
            {"t": 203.5, "frame": f3, "prediction": {"keys": [], "cursor": [0.82, 0.4], "confidence": 0.0}},
        ],
        hazards_fn=lambda step, frame: hz_map.get(step, hz3),
    )
    session.run(evade_env.root, evade_env.cancel, evade_env.statuses.append, preview=False, practice=True)
    evade_env.feedback.offer_opportunity.assert_called_once()
    assert evade_env.feedback.offer_opportunity.call_args.args[1:] == (201.6, "idle_evade")

    move_env = _setup_env(
        tmp_path / "move",
        monkeypatch,
        frames_spec=[
            {"t": 300.0, "frame": _corridor_frame(21)},
            {"t": 301.6, "frame": _corridor_frame(22)},
            {"t": 304.0, "frame": _corridor_frame(23)},
        ],
        bfs_result=_valid_bfs_result(),
    )
    session.run(move_env.root, move_env.cancel, move_env.statuses.append, preview=False, practice=True)
    move_env.feedback.offer_opportunity.assert_called_once()
    assert move_env.feedback.offer_opportunity.call_args.args[1:] == (301.6, "idle_move")


def test_preview_mode_never_uses_opportunity_tracker(tmp_path, monkeypatch):
    tracker_cls = Mock()
    hp, mot = _enemy_boxes()
    env = _setup_env(
        tmp_path,
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(31)},
            {"t": 101.6, "frame": _clean_hud_frame(32)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=tracker_cls),
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=True, practice=False)
    tracker_cls.assert_not_called()
    env.feedback.offer_opportunity.assert_not_called()


@pytest.mark.parametrize(
    "bad_pred",
    [
        {"keys": [], "cursor": [0.5, 0.4], "confidence": float("nan")},
        {"keys": [], "cursor": [0.5, 0.4], "confidence": -0.1},
        {"keys": [], "cursor": [1.5, 0.4], "confidence": 0.0},
        {"keys": [], "cursor": [float("inf"), 0.4], "confidence": 0.0},
        {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.30},
        {"keys": ["mouse_right"], "cursor": [0.95, 0.95], "confidence": 0.90},
    ],
)
def test_invalid_or_blocked_predictions_never_observe_and_reset(tmp_path, monkeypatch, bad_pred):
    tracker_inst = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    env = _setup_env(
        tmp_path,
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(41), "prediction": bad_pred},
            {"t": 101.6, "frame": _clean_hud_frame(42), "prediction": bad_pred},
        ],
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=tracker_inst)),
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    tracker_inst.observe.assert_not_called()
    assert tracker_inst.reset.call_count >= 2
    env.feedback.offer_opportunity.assert_not_called()


def test_blocks_town_panel_loading_stale_user_input_and_cooldown(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()

    town_env = _setup_env(
        tmp_path / "town",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _marsh_camp_frame(51)},
            {"t": 101.6, "frame": _marsh_camp_frame(52)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
    )
    session.run(town_env.root, town_env.cancel, town_env.statuses.append, preview=False, practice=True)
    town_env.feedback.offer_opportunity.assert_not_called()

    panel_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    panel_env = _setup_env(
        tmp_path / "panel",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(53)},
            {"t": 101.6, "frame": _clean_hud_frame(54)},
        ],
        panel_veto_fn=lambda step, frame: True,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=panel_tracker)),
    )
    session.run(panel_env.root, panel_env.cancel, panel_env.statuses.append, preview=False, practice=True)
    panel_tracker.observe.assert_not_called()
    assert panel_tracker.reset.call_count >= 2

    loading_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    loading_env = _setup_env(
        tmp_path / "loading",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(55)},
            {"t": 101.6, "frame": _clean_hud_frame(56)},
        ],
        check_screen_fn=lambda step, bot, frame: (_ for _ in ()).throw(session.demo._End("unsafe_screen")),
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=loading_tracker)),
    )
    session.run(loading_env.root, loading_env.cancel, loading_env.statuses.append, preview=False, practice=True)
    loading_tracker.observe.assert_not_called()
    assert loading_tracker.reset.call_count >= 1

    stale_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    stale_env = _setup_env(
        tmp_path / "stale",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(57), "predict_delay": 0.50},
            {"t": 101.6, "frame": _clean_hud_frame(58), "capture_age": 0.25},
        ],
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=stale_tracker)),
    )
    session.run(stale_env.root, stale_env.cancel, stale_env.statuses.append, preview=False, practice=True)
    stale_tracker.observe.assert_not_called()
    assert stale_tracker.reset.call_count >= 2

    user_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    user_env = _setup_env(
        tmp_path / "user_input",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(59)},
            {"t": 101.6, "frame": _clean_hud_frame(60)},
        ],
        worker_status_fn=lambda step, pid: {
            "ok": True,
            "pid": pid,
            "emergencyStopped": False,
            "userInputSeq": step,
            "userMouseTouchSeq": 0,
        },
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=user_tracker)),
    )
    session.run(user_env.root, user_env.cancel, user_env.statuses.append, preview=False, practice=True)
    user_tracker.observe.assert_not_called()
    assert user_tracker.reset.call_count >= 1

    cd_actions = real_vision_actions.VisionActions()
    cd_actions._ready["skill_5"] = 999.0
    cd_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    cd_env = _setup_env(
        tmp_path / "cooldown",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(61)},
            {"t": 101.6, "frame": _clean_hud_frame(62)},
        ],
        actions_override=cd_actions,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=cd_tracker)),
    )
    session.run(cd_env.root, cd_env.cancel, cd_env.statuses.append, preview=False, practice=True)
    cd_tracker.observe.assert_not_called()
    assert cd_tracker.reset.call_count >= 2


def test_reset_on_action_focus_change_guard_wait_and_worker_recovery_prevents_carryover(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()

    action_env = _setup_env(
        tmp_path / "action_reset",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(71)},
            {"t": 100.8, "frame": _clean_hud_frame(72), "prediction": {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.92}},
            {"t": 101.6, "frame": _clean_hud_frame(73)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
    )
    session.run(action_env.root, action_env.cancel, action_env.statuses.append, preview=False, practice=True)
    action_env.feedback.offer_opportunity.assert_not_called()

    focus_lost_once = [True]

    def target_drop_on_step2(step, target):
        if step == 2 and focus_lost_once[0]:
            focus_lost_once[0] = False
            return None
        return target

    focus_env = _setup_env(
        tmp_path / "focus_reset",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(74)},
            {"t": 100.8, "frame": _clean_hud_frame(75)},
            {"t": 101.6, "frame": _clean_hud_frame(76)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
        target_fn=target_drop_on_step2,
    )
    session.run(focus_env.root, focus_env.cancel, focus_env.statuses.append, preview=False, practice=True)
    focus_env.feedback.offer_opportunity.assert_not_called()

    worker_fail_once = [True]

    def worker_drop_on_step2(step, pid):
        if step == 2 and worker_fail_once[0]:
            worker_fail_once[0] = False
            return {"ok": False, "error": "WORKER_DEAD", "pid": pid, "emergencyStopped": False}
        return None

    worker_env = _setup_env(
        tmp_path / "worker_reset",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(77)},
            {"t": 100.8, "frame": _clean_hud_frame(78)},
            {"t": 101.6, "frame": _clean_hud_frame(79)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
        worker_status_fn=worker_drop_on_step2,
    )
    session.run(worker_env.root, worker_env.cancel, worker_env.statuses.append, preview=False, practice=True)
    worker_env.feedback.offer_opportunity.assert_not_called()

    gap_env = _setup_env(
        tmp_path / "stale_gap",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(80)},
            {"t": 105.0, "frame": _clean_hud_frame(81)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
    )
    session.run(gap_env.root, gap_env.cancel, gap_env.statuses.append, preview=False, practice=True)
    gap_env.feedback.offer_opportunity.assert_not_called()


def test_throttles_no_evidence_burst_and_handles_observe_error_without_stall(tmp_path, monkeypatch):
    frames = [{"t": 100.0 + i * 0.05, "frame": _clean_hud_frame(100 + i)} for i in range(60)]
    spy_tracker = vision_opportunity.OpportunityTracker()
    observe_spy = Mock(wraps=spy_tracker.observe)
    spy_tracker.observe = observe_spy

    env = _setup_env(
        tmp_path / "throttle",
        monkeypatch,
        frames_spec=frames,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=spy_tracker)),
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    env.feedback.offer_opportunity.assert_not_called()
    assert 1 <= observe_spy.call_count <= 8

    boom_tracker = SimpleNamespace(observe=Mock(side_effect=RuntimeError("boom")), reset=Mock())
    boom_env = _setup_env(
        tmp_path / "boom",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(190)},
            {"t": 100.5, "frame": _clean_hud_frame(191), "prediction": {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.9}},
        ],
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=boom_tracker)),
    )
    session.run(boom_env.root, boom_env.cancel, boom_env.statuses.append, preview=False, practice=True)
    assert boom_env.dispatched
    assert boom_tracker.reset.call_count >= 2


def test_no_additional_permissions_and_safe_defaults_for_mocks(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()

    no_perm_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    no_perm_env = _setup_env(
        tmp_path / "no_perm",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(201)},
            {"t": 101.6, "frame": _clean_hud_frame(202)},
        ],
        use_real_feedback=True,
        enable_feedback_markers=False,
        hp_boxes=hp,
        motion_boxes=mot,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=no_perm_tracker)),
    )
    session.run(no_perm_env.root, no_perm_env.cancel, no_perm_env.statuses.append, preview=False, practice=True)
    no_perm_tracker.observe.assert_not_called()
    assert not list(no_perm_env.root.glob("vision_pending/*"))
    assert not (no_perm_env.root / "vision_auto.enabled").exists()
    assert not (no_perm_env.root / "vision_judge.enabled").exists()

    no_api_fb = SimpleNamespace(offer=Mock(), close=Mock(), epoch=0)
    no_api_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    no_api_env = _setup_env(
        tmp_path / "no_api_fb",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(203)},
            {"t": 101.6, "frame": _clean_hud_frame(204)},
        ],
        feedback_override=no_api_fb,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=no_api_tracker)),
    )
    session.run(no_api_env.root, no_api_env.cancel, no_api_env.statuses.append, preview=False, practice=True)
    no_api_tracker.observe.assert_not_called()

    missing_mod_env = _setup_env(
        tmp_path / "missing_mod",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(205)},
            {"t": 101.6, "frame": _clean_hud_frame(206)},
        ],
        opportunity_module_override=SimpleNamespace(),
    )
    session.run(missing_mod_env.root, missing_mod_env.cancel, missing_mod_env.statuses.append, preview=False, practice=True)
    missing_mod_env.feedback.offer_opportunity.assert_not_called()

    minimal_bot_env = _setup_env(
        tmp_path / "minimal_bot",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(207)},
            {"t": 101.6, "frame": _clean_hud_frame(208)},
        ],
        bot_minimal=True,
    )
    session.run(minimal_bot_env.root, minimal_bot_env.cancel, minimal_bot_env.statuses.append, preview=False, practice=True)
    minimal_bot_env.feedback.offer_opportunity.assert_not_called()


def test_prolonged_same_episode_no_duplicates_and_action_frames_zero_observe(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()
    spy_tracker = vision_opportunity.OpportunityTracker()
    observe_spy = Mock(wraps=spy_tracker.observe)
    spy_tracker.observe = observe_spy

    frames = [{"t": 100.0 + i * 0.5, "frame": _clean_hud_frame(300 + i)} for i in range(25)]
    env = _setup_env(
        tmp_path / "prolonged",
        monkeypatch,
        frames_spec=frames,
        hp_boxes=hp,
        motion_boxes=mot,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=spy_tracker)),
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    env.feedback.offer_opportunity.assert_called_once()
    assert observe_spy.call_count <= 5

    action_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    action_frames = [
        {"t": 100.0 + i * 0.5, "frame": _clean_hud_frame(350 + i), "prediction": {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.92}}
        for i in range(6)
    ]
    action_env = _setup_env(
        tmp_path / "actions_only",
        monkeypatch,
        frames_spec=action_frames,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=action_tracker)),
    )
    session.run(action_env.root, action_env.cancel, action_env.statuses.append, preview=False, practice=True)
    action_tracker.observe.assert_not_called()
    assert len(action_env.dispatched) == 6


def test_worker_cooldown_overlay_unhealthy_uncertain_and_resumes_after_reset(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()

    def worker_cd(action, params, step):
        if step == 1:
            return {"ok": False, "cooldown": True}
        return {"ok": True}

    cd_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    cd_env = _setup_env(
        tmp_path / "worker_cd",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(401), "prediction": {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.9}},
            {"t": 100.2, "frame": _clean_hud_frame(402)},
            {"t": 100.3, "frame": _clean_hud_frame(403)},
        ],
        call_worker_fn=worker_cd,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=cd_tracker)),
    )
    session.run(cd_env.root, cd_env.cancel, cd_env.statuses.append, preview=False, practice=True)
    cd_tracker.observe.assert_not_called()

    unhealthy_tracker = SimpleNamespace(observe=Mock(return_value=None), reset=Mock())
    unhealthy_env = _setup_env(
        tmp_path / "overlay_unhealthy",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(404)},
            {"t": 101.6, "frame": _clean_hud_frame(405)},
        ],
        overlay_healthy_fn=lambda step: step == 0,
        opportunity_module_override=SimpleNamespace(OpportunityTracker=Mock(return_value=unhealthy_tracker)),
    )
    session.run(unhealthy_env.root, unhealthy_env.cancel, unhealthy_env.statuses.append, preview=False, practice=True)
    unhealthy_tracker.observe.assert_not_called()

    uncertain_env = _setup_env(
        tmp_path / "uncertain",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(406)},
            {"t": 101.6, "frame": _clean_hud_frame(407)},
            {"t": 103.2, "frame": _clean_hud_frame(408)},
        ],
        hp_boxes=hp,
        motion_boxes=[],
    )
    session.run(uncertain_env.root, uncertain_env.cancel, uncertain_env.statuses.append, preview=False, practice=True)
    uncertain_env.feedback.offer_opportunity.assert_not_called()

    resume_env = _setup_env(
        tmp_path / "resume_after_action",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(410)},
            {"t": 100.8, "frame": _clean_hud_frame(411), "prediction": {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.92}},
            {"t": 101.6, "frame": _clean_hud_frame(412)},
            {"t": 103.3, "frame": _clean_hud_frame(413)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
    )
    session.run(resume_env.root, resume_env.cancel, resume_env.statuses.append, preview=False, practice=True)
    resume_env.feedback.offer_opportunity.assert_called_once()
    assert resume_env.feedback.offer_opportunity.call_args.args[1:] == (103.3, "idle_attack")


def test_window_replace_resets_opportunity_and_regular_mode_works(tmp_path, monkeypatch):
    hp, mot = _enemy_boxes()
    replaced = [False]

    def game_target_replace(step):
        if step >= 2 and not replaced[0]:
            replaced[0] = True
            return (88, 123)
        return (88 if replaced[0] else 77, 123)

    win_env = _setup_env(
        tmp_path / "window_replace",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(420)},
            {"t": 100.8, "frame": _clean_hud_frame(421)},
            {"t": 101.6, "frame": _clean_hud_frame(422)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
        game_target_fn=game_target_replace,
    )
    session.run(win_env.root, win_env.cancel, win_env.statuses.append, preview=False, practice=True)
    win_env.feedback.offer_opportunity.assert_not_called()

    reg_env = _setup_env(
        tmp_path / "regular_mode",
        monkeypatch,
        frames_spec=[
            {"t": 100.0, "frame": _clean_hud_frame(423)},
            {"t": 101.6, "frame": _clean_hud_frame(424)},
        ],
        hp_boxes=hp,
        motion_boxes=mot,
    )
    monkeypatch.setattr(session._bridge(), "model_ready", Mock(return_value=True))
    session.run(reg_env.root, reg_env.cancel, reg_env.statuses.append, preview=False, practice=False)
    reg_env.feedback.offer_opportunity.assert_called_once()
    assert reg_env.feedback.offer_opportunity.call_args.args[1:] == (101.6, "idle_attack")
