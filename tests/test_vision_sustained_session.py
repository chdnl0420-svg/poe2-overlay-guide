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

from play_runtime import vision_actions as real_vision_actions
from play_runtime import vision_ranged
from play_runtime import vision_session as session


_OWNER = "0123456789abcdef0123456789abcdef"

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

_ALT_SLOT_CONFIG = (
    "[GENERAL]\n"
    "user_input_mode=wasd\n"
    "last_selected_KBM_input_mode=wasd\n"
    "[WASD_ACTION_KEYS]\n"
    "move_up=87\n"
    "move_left=65\n"
    "move_down=83\n"
    "move_right=68\n"
    "use_bound_skill1=1\n"
    "use_bound_skill6=2\n"
    "use_bound_skill7=82\n"
    "use_bound_skill2=53\n"
    "use_bound_skill4=81\n"
    "use_dodge_roll=32\n"
)

_DIRECTIONS = ("up", "down", "left", "right")
_MOVE_TO_DIR = {f"move_{d}": d for d in _DIRECTIONS}


def _solid_frame(value=28):
    return np.full((576, 960, 3), value, dtype=np.uint8)


def _hud_frame():
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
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


class FakeSustainedActions:
    def __init__(self, *, event_log=None, force_bad_hold_attack="", fail_with_reason=""):
        self.owner = _OWNER
        self.seq = 0
        self._held_keys = set()
        self._held_attack = ""
        self.last_drop_reason = ""
        self.step_calls = []
        self.sustained_calls = []
        self.release_calls = []
        self._event_log = event_log if event_log is not None else []
        self._force_bad_hold_attack = force_bad_hold_attack
        self._fail_with_reason = fail_with_reason
        self._ready = {}

    @property
    def held_keys(self):
        return set(self._held_keys)

    @property
    def held_attack(self):
        return self._held_attack

    @property
    def holding(self):
        return bool(self._held_keys or self._held_attack)

    def is_click_on_cooldown(self, now=None):
        return False

    def has_ready_non_move(self, keys, now=None):
        return True

    def release(self, worker):
        was_holding = self.holding
        self._held_keys.clear()
        self._held_attack = ""
        self.release_calls.append(worker)
        if was_holding:
            self.seq += 1
            self._event_log.append(("release", self.seq))
            worker("vision_release", {"owner": self.owner, "seq": self.seq})
        return True

    def step(self, prediction, *, shot, frame, bindings, allow, worker):
        self.step_calls.append(dict(prediction))
        if allow() is not True:
            self.last_drop_reason = "allow_veto"
            return False
        keys = prediction["keys"]
        moves = [d for d in _DIRECTIONS if f"move_{d}" in keys]
        if moves:
            res = worker("walk_pulse", {"direction": "+".join(moves), "holdMs": 110})
            return isinstance(res, dict) and res.get("ok") is True
        return True

    def step_sustained(
        self,
        prediction,
        *,
        shot,
        frame,
        bindings,
        allow,
        worker,
        role_by_key,
        release_worker,
    ):
        self.last_drop_reason = ""
        self.sustained_calls.append(
            {
                "prediction": dict(prediction),
                "role_by_key": dict(role_by_key),
                "release_worker": release_worker,
            }
        )
        if self._fail_with_reason:
            self.last_drop_reason = self._fail_with_reason
            return False
        point = real_vision_actions._point(prediction, shot, frame)
        if point is None:
            self.last_drop_reason = "invalid_point"
            return False
        keys = list(prediction["keys"])
        moves = [d for d in _DIRECTIONS if f"move_{d}" in keys]
        direction = "+".join(moves)
        attack = ""
        held_keys = {f"move_{d}" for d in moves}
        instant_calls = []

        if self._force_bad_hold_attack:
            attack = self._force_bad_hold_attack
        else:
            code_by_name = {name: vk for vk, name in bindings.items()}
            for key in keys:
                if key in _MOVE_TO_DIR:
                    continue
                role = role_by_key.get(key, "")
                if key == "mouse_right":
                    if role in ("primary", "channel"):
                        attack = "right"
                        held_keys.add("mouse_right")
                    else:
                        instant_calls.append(
                            ("click", dict(point, button="right", holdMs=40, aimed=True))
                        )
                elif key == "mouse_left":
                    instant_calls.append(
                        ("click", dict(point, button="left", holdMs=40, aimed=True))
                    )
                elif key == "dodge":
                    vk = code_by_name[key]
                    instant_calls.append(
                        ("press_key", {"keys": "Space" if vk == 32 else chr(vk), "dodge": True, "holdMs": 45})
                    )
                elif key.startswith("skill_"):
                    vk = code_by_name[key]
                    if role == "channel":
                        attack = f"channel:{chr(vk)}"
                        held_keys.add(key)
                    else:
                        instant_calls.append(("press_key", {"keys": chr(vk), "holdMs": 45}))

        need_aim = bool(attack or instant_calls)
        if need_aim:
            if allow() is not True:
                self.last_drop_reason = "allow_veto"
                return False
            res = worker("mouse_curve", dict(point, duration=55))
            if not isinstance(res, dict) or res.get("ok") is not True:
                self.last_drop_reason = "worker_error"
                return False

        for act, prm in instant_calls:
            if allow() is not True:
                self.last_drop_reason = "allow_veto"
                return False
            res = worker(act, prm)
            if not isinstance(res, dict) or res.get("ok") is not True:
                self.last_drop_reason = "worker_error"
                return False

        if direction or attack:
            if allow() is not True:
                self.last_drop_reason = "allow_veto"
                return False
            self.seq += 1
            params = {
                "direction": direction,
                "attack": attack,
                "leaseMs": 350,
                "seq": self.seq,
                "owner": self.owner,
            }
            res = worker("vision_hold", params)
            if not isinstance(res, dict) or res.get("ok") is not True:
                self.last_drop_reason = "worker_error"
                return False
            if res.get("cooldown") is True:
                self.last_drop_reason = "cooldown"
                return False
            self._held_keys = held_keys
            self._held_attack = attack
            self._event_log.append(("hold", direction, attack, self.seq))
        elif self.holding:
            self.release(release_worker)
        return True


def _make_sustained_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    actions_obj=None,
    config_text=_WASD_CONFIG,
    identify_fn=None,
    catalog_meta=None,
    frame_fn=None,
    read_override=None,
    down_keys_fn=None,
    worker_status_fn=None,
    worker_action_fn=None,
    forbidden_fn=None,
    panel_veto_fn=None,
    check_screen_fn=None,
    target_fn=None,
    controller_zone=None,
    town_gate_override=None,
    liveness_override=None,
    require_click_confirm=False,
    clock_step=0.04,
    max_recovery_waits=2,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    content = b"v263-sustained-model"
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
    config = tmp_path / "poe2_production_Config.ini"
    config.write_text(config_text, encoding="utf-8")

    clock = [100.0]
    wall = [1_700_000_100.0]
    cancel = threading.Event()
    statuses = []
    dispatched = []
    raw_worker_calls = []
    event_log = []
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    recovery_waits = [0]
    default_frame = _hud_frame()

    if actions_obj is None:
        actions_obj = FakeSustainedActions(event_log=event_log)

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
        os.utime(p, (wall[0], wall[0]))

    written_frame_id = [1]

    def fake_write_json(path, data):
        if isinstance(data, dict) and "frameId" in data:
            written_frame_id[0] = data["frameId"]
        return True

    def fake_call_worker(action, params=None, timeout=None):
        raw_worker_calls.append((action, dict(params) if isinstance(params, dict) else params))
        if action == "status":
            if worker_status_fn is not None:
                return worker_status_fn(pred_seq[0], frame_seq[0])
            return {
                "ok": True,
                "pid": 999,
                "emergencyStopped": False,
                "userInputSeq": 0,
                "userMouseTouchSeq": 0,
            }
        if action == "shutdown":
            return {"ok": True}
        dispatched.append((action, dict(params) if isinstance(params, dict) else params))
        if worker_action_fn is not None:
            custom = worker_action_fn(action, params, pred_seq[0])
            if custom is not None:
                return custom
        if action == "vision_hold" and isinstance(params, dict):
            return {
                "ok": True,
                "direction": params["direction"],
                "attack": params["attack"],
                "seq": params["seq"],
            }
        if action == "vision_release" and isinstance(params, dict):
            return {"ok": True, "seq": params.get("seq", 0)}
        return {"ok": True}

    def build_zones(frame):
        forb = (
            forbidden_fn(frame_seq[0], pred_seq[0])
            if forbidden_fn is not None
            else np.zeros((576, 960), dtype=np.uint8)
        )
        return SimpleNamespace(
            forbidden=forb,
            waypoint_mask=np.zeros((576, 960), dtype=np.uint8),
            attack_mask=np.zeros((576, 960), dtype=np.uint8),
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
        build_interaction_zones_bgr=Mock(side_effect=build_zones),
        ground_label_at=Mock(return_value=False),
        waypoint_destination=Mock(return_value=False),
        is_active_ingame_hud_bgr=Mock(return_value=True),
        estimate_hp_mp_ratio_bgr=Mock(return_value=(0.9, 0.8)),
        detect_any_ui_panel_open_bgr=Mock(return_value=False),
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

    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        read=fake_read,
        game_target=Mock(return_value=(77, 123)),
        Session=FakeSession,
        command=Mock(return_value=["overlay"]),
        current_zone=controller_zone or "",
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
        if target_fn is not None:
            return target_fn(target, pred_seq[0], frame_seq[0])
        return target

    panel_veto = Mock(
        side_effect=lambda f: panel_veto_fn(f, pred_seq[0], frame_seq[0]) if panel_veto_fn else False
    )
    check_screen = Mock(
        side_effect=lambda b, f: check_screen_fn(b, f, pred_seq[0], frame_seq[0]) if check_screen_fn else None
    )
    feedback_inst = Mock()
    feedback_inst.epoch = 0
    feedback_inst.enabled = True
    feedback_inst.legacy = False
    feedback_inst.done = threading.Event()
    feedback_inst._opp_used = 0
    feedback_inst.opportunity_budget = 0

    default_meta = {
        "Ice_Shot": ("얼음 화살", "primary"),
        "Snipe": ("저격", "channel"),
        "Detonating_Arrow": ("폭발 화살", "channel"),
        "Lightning_Rod": ("피뢰침", "area"),
        "Escape_Shot": ("탈출 사격", "retreat"),
        "Herald_of_Ice": ("얼음의 전령", "buff"),
    }
    if catalog_meta is not None:
        default_meta.update(catalog_meta)

    def default_identify(frame, slot):
        if identify_fn is not None:
            return identify_fn(frame, slot, pred_seq[0])
        return "Ice_Shot"

    identify_mock = Mock(side_effect=default_identify)

    class FakeLiveness:
        def __init__(self):
            from play_runtime.vision_liveness import LivenessSnapshot, LivenessState
            self._snap = LivenessSnapshot(
                state=LivenessState.HEALTHY,
                blocked=False,
                allow_play=True,
                safe_for_window_calls=True,
                reason_code="ok",
                observed_mono=100.0,
                evidence={},
                counters={},
            )

        def bind_target(self, hwnd, pid, created=None):
            pass

        def preflight(self, hwnd=None, pid=None, created=None):
            return self._snap

        def observe(self, frame, frame_id, ts):
            return self._snap

        def snapshot(self):
            return self._snap

        def on_focus_change(self, focused):
            pass

        def reset_capture_stream(self):
            pass

        def reset(self):
            pass

    liveness_inst = liveness_override if liveness_override is not None else FakeLiveness()

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: wall[0])
    monkeypatch.setattr(session, "_bridge", lambda: bridge)
    monkeypatch.setattr(session, "_process_create_time", lambda pid: 1.0)
    monkeypatch.setattr(session, "_build_liveness", lambda **kwargs: liveness_inst)
    monkeypatch.setattr(session, "_build_town_gate", lambda **kwargs: town_gate_override)
    monkeypatch.setattr(session, "_build_opportunity_tracker", lambda pv: None)
    monkeypatch.setattr(session, "_cursor_position", lambda: (480, 230))
    if require_click_confirm:
        orig_gate = session._ClickGate
        monkeypatch.setattr(session, "_ClickGate", lambda **kw: orig_gate(require_confirm=True))
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(session.demo, "_target", fake_target)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, (0, 0, 960, 576)))
    monkeypatch.setattr(session.demo, "_check_screen", check_screen)
    monkeypatch.setattr(session.demo, "_guard", lambda: None)
    monkeypatch.setattr(
        session.demo,
        "_down",
        lambda vk: bool(down_keys_fn(vk, pred_seq[0], frame_seq[0])) if down_keys_fn else False,
    )
    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", identify_mock)
    monkeypatch.setattr(skill_bar, "catalog", Mock(return_value=(list(default_meta), default_meta)))

    va_mod = SimpleNamespace(
        VisionActions=Mock(return_value=actions_obj),
        _point=real_vision_actions._point,
        _plan=real_vision_actions._plan,
        is_walk_only=real_vision_actions.is_walk_only,
        drop_reason=real_vision_actions.drop_reason,
        extract_safe_walk_prediction=real_vision_actions.extract_safe_walk_prediction,
        extract_bounds_recovery_walk=real_vision_actions.extract_bounds_recovery_walk,
        attach_town_permit=real_vision_actions.attach_town_permit,
        clear_town_permit=real_vision_actions.clear_town_permit,
    )
    monkeypatch.setitem(sys.modules, "play_runtime.vision_actions", va_mod)
    monkeypatch.setattr(play_runtime, "vision_actions", va_mod, raising=False)
    monkeypatch.setitem(sys.modules, "play_runtime.controller", controller_mock)
    monkeypatch.setattr(play_runtime, "controller", controller_mock, raising=False)
    monkeypatch.setitem(sys.modules, "play_runtime.poe2_local_reflex_bot", bot_mock)
    monkeypatch.setattr(play_runtime, "poe2_local_reflex_bot", bot_mock, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "play_runtime.vision_feedback",
        SimpleNamespace(
            Feedback=Mock(return_value=feedback_inst),
            executed=lambda action, params, bindings: (
                ["move_" + d for d in params["direction"].split("+")]
                if action == "walk_pulse"
                else (
                    [bindings[32 if params["keys"] == "Space" else ord(params["keys"])]]
                    if action == "press_key"
                    else (["mouse_right"] if action == "click" and params.get("button") == "right" else [])
                )
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "play_runtime.legacy_safety",
        SimpleNamespace(load_veto=lambda: panel_veto),
    )
    monkeypatch.setitem(
        sys.modules,
        "play_runtime.vision_live_training",
        SimpleNamespace(LiveTrainer=Mock(return_value=SimpleNamespace(finish=lambda: None))),
    )

    return SimpleNamespace(
        root=root,
        cancel=cancel,
        statuses=statuses,
        dispatched=dispatched,
        raw_worker_calls=raw_worker_calls,
        event_log=event_log,
        actions=actions_obj,
        bot=bot_mock,
        feedback=feedback_inst,
        identify=identify_mock,
        status_path=root / "vision_session_status.json",
        clock=clock,
    )


@pytest.mark.parametrize(
    "direction",
    ["", "up", "down", "left", "right", "up+left", "up+right", "down+left", "down+right"],
)
@pytest.mark.parametrize("attack", ["", "right", "channel:Q", "channel:R", "channel:5", "channel:0"])
def test_dispatch_vision_hold_accepts_valid_contract(monkeypatch, direction, attack):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    params = {
        "direction": direction,
        "attack": attack,
        "leaseMs": 350,
        "seq": 7,
        "owner": _OWNER,
    }
    call = Mock(return_value={"ok": True, "direction": direction, "attack": attack, "seq": 7})
    lost = threading.Event()
    res = session._dispatch(call, lost, "vision_hold", params)
    assert res["ok"] is True
    assert not lost.is_set()
    call.assert_called_once_with("vision_hold", params)


@pytest.mark.parametrize(
    "override",
    [
        {"direction": "right+up"},
        {"direction": "left+down"},
        {"direction": "up+down"},
        {"direction": "left+right"},
        {"direction": "up+up"},
        {"direction": "north"},
        {"direction": None},
        {"attack": "left"},
        {"attack": "mouse_right"},
        {"attack": "channel:"},
        {"attack": "channel:q"},
        {"attack": "channel:QQ"},
        {"attack": "channel:W"},
        {"attack": "channel:A"},
        {"attack": "channel:S"},
        {"attack": "channel:D"},
        {"attack": "channel:X"},
        {"attack": "channel:I"},
        {"attack": "channel:C"},
        {"attack": "channel:Ctrl+Q"},
        {"attack": "channel: "},
        {"leaseMs": 349},
        {"leaseMs": 351},
        {"leaseMs": 350.0},
        {"leaseMs": True},
        {"seq": 0},
        {"seq": -2},
        {"seq": True},
        {"seq": "1"},
        {"owner": _OWNER.upper()},
        {"owner": _OWNER[:-1]},
        {"owner": _OWNER + "0"},
        {"owner": "g" * 32},
        {"extra": 1},
    ],
)
def test_dispatch_vision_hold_rejects_invalid_params(monkeypatch, override):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    base = {
        "direction": "up+right",
        "attack": "right",
        "leaseMs": 350,
        "seq": 1,
        "owner": _OWNER,
    }
    params = dict(base, **override)
    call = Mock()
    lost = threading.Event()
    with pytest.raises(session._Stop):
        session._dispatch(call, lost, "vision_hold", params)
    assert lost.is_set()
    call.assert_not_called()


@pytest.mark.parametrize(
    "bad_resp",
    [
        {"ok": True},
        {"ok": True, "direction": "down", "attack": "right", "seq": 1},
        {"ok": True, "direction": "up", "attack": "", "seq": 1},
        {"ok": True, "direction": "up", "attack": "right", "seq": 2},
        {"ok": True, "direction": "up", "attack": "right", "seq": True},
        {"ok": False, "direction": "up", "attack": "right", "seq": 1},
    ],
)
def test_dispatch_vision_hold_rejects_mismatched_worker_response(monkeypatch, bad_resp):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    params = {
        "direction": "up",
        "attack": "right",
        "leaseMs": 350,
        "seq": 1,
        "owner": _OWNER,
    }
    call = Mock(return_value=bad_resp)
    lost = threading.Event()
    with pytest.raises(session._Stop):
        session._dispatch(call, lost, "vision_hold", params)
    assert lost.is_set()


def test_dispatch_vision_release_strict_allowlist(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    call = Mock(return_value={"ok": True})
    lost = threading.Event()
    valid = {"owner": _OWNER, "seq": 3}
    assert session._dispatch(call, lost, "vision_release", valid)["ok"] is True
    assert not lost.is_set()

    for bad in (
        {"owner": _OWNER},
        {"seq": 3},
        {"owner": _OWNER, "seq": 0},
        {"owner": _OWNER, "seq": True},
        {"owner": _OWNER.upper(), "seq": 3},
        {"owner": _OWNER, "seq": 3, "extra": True},
    ):
        bad_lost = threading.Event()
        bad_call = Mock()
        with pytest.raises(session._Stop):
            session._dispatch(bad_call, bad_lost, "vision_release", bad)
        assert bad_lost.is_set()
        bad_call.assert_not_called()


def test_hands_off_allows_own_right_only_when_permitted_never_left_or_ctrl(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: vk == 2)
    with pytest.raises(session._Stop):
        session._hands_off()
    session._hands_off(allow_right=True)

    for forbidden_vk in (1, 4, 5, 6, 16, 17, 18, 91, 92, 162, 163):
        monkeypatch.setattr(session.demo, "_down", lambda vk, f=forbidden_vk: vk == f)
        with pytest.raises(session._Stop):
            session._hands_off(allow_right=True)


def test_field_step_sustained_passes_raw_release_worker_and_reconciles_labels_feedback_diag(tmp_path, monkeypatch):
    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up", "move_right", "mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        identify_fn=lambda frame, slot, pseq: "Ice_Shot" if slot == 3 else "Snipe",
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert len(env.actions.sustained_calls) == 2
    assert env.actions.step_calls == []
    release = env.actions.sustained_calls[0]["release_worker"]
    params = {"seq": 999}
    before = env.bot.call_worker.call_count
    assert release("vision_release", params) == {"ok": True, "seq": 999}
    assert env.bot.call_worker.call_count == before + 1
    env.bot.call_worker.assert_called_with("vision_release", params)
    assert env.actions.sustained_calls[0]["role_by_key"] == {"mouse_right": "primary"}
    assert env.actions.sustained_calls[1]["role_by_key"] == {"skill_5": "channel"}

    hold_calls = [(a, p) for a, p in env.dispatched if a == "vision_hold"]
    assert len(hold_calls) == 2
    assert hold_calls[0][1]["direction"] == "up+right"
    assert hold_calls[0][1]["attack"] == "right"
    assert hold_calls[1][1]["direction"] == ""
    assert hold_calls[1][1]["attack"] == "channel:Q"

    action_offers = [c.args for c in env.feedback.offer.call_args_list if len(c.args) >= 4]
    assert len(action_offers) == 2
    assert action_offers[0][3] == ["move_up", "move_right", "mouse_right"]
    assert action_offers[1][3] == ["skill_5"]

    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["actions"].get("vision_hold") == 2
    events = [ev["event"] for ev in diag["inputs"]["recent_actions"]]
    assert "move_up" in events and "move_right" in events and "mouse_right" in events and "skill_5" in events
    assert any("이동 공격" in s for s in env.statuses)
    assert any("스킬 사용" in s for s in env.statuses)
    assert any(a == "vision_release" for a, _ in env.raw_worker_calls)


def test_role_by_key_arbitrary_slots_and_instant_or_unknown_never_force_hold(tmp_path, monkeypatch):
    def identify_alt(frame, slot, pseq):
        return {
            6: "Snipe",
            7: "Detonating_Arrow",
            2: "Lightning_Rod",
            4: "Escape_Shot",
        }.get(slot)

    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        config_text=_ALT_SLOT_CONFIG,
        predictions=[
            {"keys": ["mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["skill_7"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["skill_2"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["skill_4"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        identify_fn=identify_alt,
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert [c["role_by_key"] for c in env.actions.sustained_calls] == [
        {"mouse_right": "channel"},
        {"skill_7": "channel"},
        {"skill_2": "area"},
        {"skill_4": "retreat"},
    ]
    holds = [p for a, p in env.dispatched if a == "vision_hold"]
    assert [(h["direction"], h["attack"]) for h in holds] == [
        ("", "right"),
        ("", "channel:R"),
    ]
    presses = [p["keys"] for a, p in env.dispatched if a == "press_key"]
    assert presses == ["5", "Q"]


def test_worker_blocks_forced_vision_hold_for_instant_or_primary_keyboard_skill(tmp_path, monkeypatch):
    bad_actions = FakeSustainedActions(force_bad_hold_attack="channel:Q")
    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        actions_obj=bad_actions,
        predictions=[
            {"keys": ["skill_5"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
        identify_fn=lambda frame, slot, pseq: "Ice_Shot" if slot == 5 else "Ice_Shot",
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert not any(a == "vision_hold" for a, _ in env.dispatched)
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["vetoes"].get("unverified_attack_slot", 0) >= 1


def test_movement_releases_on_empty_prediction_with_no_fabricated_hits(tmp_path, monkeypatch):
    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": [], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.actions.holding is False
    assert [e[0] for e in env.event_log] == ["hold", "release"]
    action_offers = [c.args for c in env.feedback.offer.call_args_list if len(c.args) >= 4]
    assert len(action_offers) == 1
    assert action_offers[0][3] == ["move_up"]


def test_keep_held_valid_right_without_repeated_click_confirmation_and_own_right_not_manual(tmp_path, monkeypatch):
    actions_box = []
    event_log = []
    actions_obj = FakeSustainedActions(event_log=event_log)
    actions_box.append(actions_obj)

    def own_right_down(vk, pseq, fseq):
        return vk == 2 and actions_box[0].holding and "mouse_right" in actions_box[0].held_keys

    def forbidden_on_last(fseq, pseq):
        mask = np.zeros((576, 960), dtype=np.uint8)
        if pseq >= 6:
            mask[:, :] = 1
        return mask

    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        actions_obj=actions_obj,
        require_click_confirm=True,
        down_keys_fn=own_right_down,
        forbidden_fn=forbidden_on_last,
        predictions=[
            {"keys": ["mouse_right"], "cursor": [0.50, 0.40], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.50, 0.40], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.30, 0.30], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.30, 0.30], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.30, 0.30], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.30, 0.30], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    holds = [p for a, p in env.dispatched if a == "vision_hold"]
    assert len(holds) == 4
    assert len([c for c in env.feedback.offer.call_args_list if len(c.args) >= 4]) == 1
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["recoveries"].get("hands_off", 0) == 0
    assert diag["vetoes"].get("aim_forbidden_zone", 0) >= 1
    assert env.actions.holding is False
    assert any(a == "vision_release" for a, _ in env.raw_worker_calls)


@pytest.mark.parametrize("trigger", ["user_mouse_move", "ctrl_press", "left_press"])
def test_physical_user_input_and_ctrl_or_left_always_respected_and_release_hold(tmp_path, monkeypatch, trigger):
    events = []
    actions_obj = FakeSustainedActions(event_log=events)

    def down_fn(vk, pseq, fseq):
        if vk == 2 and actions_obj.holding and "mouse_right" in actions_obj.held_keys:
            return True
        if any(event[0] == "hold" for event in events):
            if trigger == "ctrl_press" and vk == 17:
                return True
            if trigger == "left_press" and vk == 1:
                return True
        return False

    def status_fn(pseq, fseq):
        touch = 1 if (trigger == "user_mouse_move" and pseq >= 1 and actions_obj.holding) else 0
        return {
            "ok": True,
            "pid": 999,
            "emergencyStopped": False,
            "userInputSeq": 0,
            "userMouseTouchSeq": touch,
        }

    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        actions_obj=actions_obj,
        down_keys_fn=down_fn,
        worker_status_fn=status_fn,
        predictions=[
            {"keys": ["move_up", "mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up", "mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.actions.holding is False
    assert any(a == "vision_release" for a, _ in env.raw_worker_calls)
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    if trigger == "user_mouse_move":
        assert diag["recoveries"].get("user_input", 0) >= 1
    else:
        assert diag["recoveries"].get("hands_off", 0) >= 1 or diag["recoveries"].get("menu_or_edit", 0) >= 1


@pytest.mark.parametrize(
    "scenario",
    ["aim_veto", "panel_ui", "focus_loss", "worker_cooldown", "no_frame_gap", "esc_cancel"],
)
def test_release_own_inputs_before_veto_ui_focus_cooldown_timeout_esc(tmp_path, monkeypatch, scenario):
    event_log = []
    actions_obj = FakeSustainedActions(event_log=event_log)
    gap_sent = [False]
    cooldown_sent = [False]

    def forbidden_fn(fseq, pseq):
        mask = np.zeros((576, 960), dtype=np.uint8)
        if scenario == "aim_veto" and pseq >= 2:
            mask[:, :] = 1
        return mask

    def panel_veto_fn(frame, pseq, fseq):
        return scenario == "panel_ui" and pseq >= 2

    def target_fn(target, pseq, fseq):
        if scenario == "focus_loss" and pseq >= 1 and actions_obj.holding:
            return None
        return target

    def down_fn(vk, pseq, fseq):
        if scenario == "esc_cancel" and vk == 27 and pseq >= 1 and actions_obj.holding:
            return True
        return False

    def worker_action_fn(action, params, pseq):
        if scenario == "worker_cooldown" and action == "vision_hold" and pseq >= 2 and not cooldown_sent[0]:
            cooldown_sent[0] = True
            return {"ok": True, "cooldown": True}
        return None

    def read_override(timeout, after, frame_seq, pred_seq, clock, cancel):
        if scenario == "no_frame_gap" and pred_seq[0] >= 1 and actions_obj.holding and not gap_sent[0]:
            gap_sent[0] = True
            return {"ok": False, "error": "NO_FRESH_FRAME"}, None
        return None

    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        actions_obj=actions_obj,
        forbidden_fn=forbidden_fn,
        panel_veto_fn=panel_veto_fn,
        target_fn=target_fn,
        down_keys_fn=down_fn,
        worker_action_fn=worker_action_fn,
        read_override=read_override,
        predictions=[
            {"keys": ["move_up", "mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
            {"keys": ["move_up", "mouse_right"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.actions.holding is False
    assert any(a == "vision_release" for a, _ in env.raw_worker_calls)
    assert any(ev[0] == "release" for ev in event_log)
    if scenario == "esc_cancel":
        diag = json.loads(env.status_path.read_text(encoding="utf-8"))
        assert diag["reason_code"] == "escape"


def test_town_never_uses_step_sustained_and_releases_prior_field_hold(tmp_path, monkeypatch):
    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        controller_zone="클리어펠 야영지",
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert env.actions.sustained_calls == []
    assert len(env.actions.step_calls) == 1
    assert not any(a == "vision_hold" for a, _ in env.dispatched)


def test_legacy_mocked_actions_falls_back_to_step(tmp_path, monkeypatch):
    mocked = Mock()
    step_seen = []

    def legacy_step(prediction, *, shot, frame, bindings, allow, worker):
        step_seen.append(prediction["keys"])
        assert allow() is True
        worker("walk_pulse", {"direction": "up", "holdMs": 110})
        return True

    mocked.step.side_effect = legacy_step
    mocked.is_click_on_cooldown.return_value = False
    mocked.has_ready_non_move.return_value = False
    mocked.last_drop_reason = ""
    mocked._ready = {}

    env = _make_sustained_env(
        tmp_path,
        monkeypatch,
        actions_obj=mocked,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95},
        ],
    )

    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)

    assert step_seen == [["move_up"]]
    assert "step_sustained" not in mocked.__dict__
    assert ("walk_pulse", {"direction": "up", "holdMs": 110}) in env.dispatched


def test_right_side_masks_and_rate_limit_no_bypass_in_sustained_mode(tmp_path, monkeypatch):
    env_mask = _make_sustained_env(
        tmp_path / "mask",
        monkeypatch,
        predictions=[
            {"keys": ["move_up", "mouse_right"], "cursor": [0.50, 0.40], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.30, 0.60], "confidence": 0.95},
            {"keys": ["mouse_right"], "cursor": [0.88, 0.20], "confidence": 0.95},
        ],
    )

    session.run(env_mask.root, env_mask.cancel, env_mask.statuses.append, preview=False, practice=True)

    holds = [p for a, p in env_mask.dispatched if a == "vision_hold"]
    assert len(holds) == 1
    assert env_mask.actions.holding is False
    assert any(a == "vision_release" for a, _ in env_mask.raw_worker_calls)
    diag = json.loads(env_mask.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["drops"].get("cursor_masked", 0) >= 1
    assert diag["inputs"]["drops"].get("cursor_bounds", 0) >= 1

    budget_actions = FakeSustainedActions(fail_with_reason="rate_limit")
    env_budget = _make_sustained_env(
        tmp_path / "budget",
        monkeypatch,
        actions_obj=budget_actions,
        predictions=[
            {"keys": ["move_up"], "cursor": [0.50, 0.40], "confidence": 0.95},
        ],
    )
    session.run(env_budget.root, env_budget.cancel, env_budget.statuses.append, preview=False, practice=True)
    assert not any(a == "vision_hold" for a, _ in env_budget.dispatched)
    diag_budget = json.loads(env_budget.status_path.read_text(encoding="utf-8"))
    assert diag_budget["inputs"]["drops"].get("rate_limit", 0) >= 1
