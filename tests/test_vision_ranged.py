from contextlib import ExitStack
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_io_core as real_bot
from play_runtime import vision_actions
from play_runtime import vision_ranged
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


def _make_hud_frame():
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


def _draw_close_x(frame, cx, cy):
    out = frame.copy()
    out[cy - 6:cy + 7, cx - 6:cx + 7] = (20, 25, 180)
    return out


def _draw_chat_border(frame):
    out = frame.copy()
    out[310:315, 16:348] = 18
    out[315:320, 16:348] = 180
    return out


def _draw_pause_menu(frame):
    out = frame.copy()
    out[118:322, 408:552] = 35
    for y in (130, 150, 170, 190, 210, 230, 250):
        out[y:y + 2, 408:552] = 150
        out[y + 8:y + 10, 408:552] = 20
    return out


def _make_safe_bot(*, hud=True, hp=0.85, mp=0.75, panel=False, forbidden=None,
                   waypoint_mask=None, attack_mask=None, ground_label=False, waypoint_dest=False):
    z_forb = forbidden if forbidden is not None else np.zeros((576, 960), dtype=np.uint8)
    z_wp = waypoint_mask if waypoint_mask is not None else np.zeros((576, 960), dtype=np.uint8)
    z_atk = attack_mask if attack_mask is not None else np.zeros((576, 960), dtype=np.uint8)
    return SimpleNamespace(
        is_active_ingame_hud_bgr=Mock(return_value=hud),
        estimate_hp_mp_ratio_bgr=Mock(return_value=(hp, mp)),
        detect_any_ui_panel_open_bgr=Mock(return_value=panel),
        build_interaction_zones_bgr=Mock(
            return_value=SimpleNamespace(forbidden=z_forb, waypoint_mask=z_wp, attack_mask=z_atk)
        ),
        ground_label_at=Mock(return_value=ground_label),
        waypoint_destination=Mock(return_value=waypoint_dest),
    )


def _make_shot(*, frame_id=1, capture_start=100.0, client=(0, 0, 960, 576), hwnd=77,
               ok=True, crop_fallback=False, emergency=False, native_fatal=False):
    return {
        "ok": ok,
        "gameHwnd": hwnd,
        "cropFallback": crop_fallback,
        "captureStart": capture_start,
        "frameId": frame_id,
        "client": client,
        "emergencyStopped": emergency,
        "nativeFatal": native_fatal,
    }


def _pred(keys, cursor=(0.72, 0.45), confidence=0.92, **extra):
    out = {"keys": list(keys), "cursor": list(cursor), "confidence": confidence}
    out.update(extra)
    return out


def _mint_confirmed_permit(frame=None, bot=None, cursor=(0.72, 0.45), keys=("mouse_right",),
                           client=(0, 0, 960, 576), hwnd=77):
    frame = _make_hud_frame() if frame is None else frame
    bot = _make_safe_bot() if bot is None else bot
    gate = vision_ranged.RightAttackGate()
    shot1 = _make_shot(frame_id=1, capture_start=100.0, client=client, hwnd=hwnd)
    out1 = gate.evaluate(
        _pred(keys, cursor=cursor),
        shot=shot1,
        frame=frame,
        bindings=_BINDINGS,
        bot=bot,
        now=100.05,
        expected_hwnd=hwnd,
    )
    assert out1.primed is True
    assert out1.permit is None
    shot2 = _make_shot(frame_id=2, capture_start=100.08, client=client, hwnd=hwnd)
    out2 = gate.evaluate(
        _pred(keys, cursor=cursor),
        shot=shot2,
        frame=frame,
        bindings=_BINDINGS,
        bot=bot,
        now=100.12,
        expected_hwnd=hwnd,
    )
    assert out2.permit is not None
    return out2.permit, shot2, frame, bot


def test_real_hud_detector_positive_on_synthetic_hud_and_negative_on_login_black():
    hud_frame = _make_hud_frame()
    assert real_bot.is_active_ingame_hud_bgr(hud_frame) is True
    hp, mp = real_bot.estimate_hp_mp_ratio_bgr(hud_frame)
    assert hp > 0.02 and mp >= 0.0
    assert real_bot.detect_any_ui_panel_open_bgr(hud_frame) is False
    ok, reason = vision_ranged.check_screen_safe(hud_frame, real_bot)
    assert ok is True and reason == ""

    black = np.zeros((576, 960, 3), dtype=np.uint8)
    ok_black, reason_black = vision_ranged.check_screen_safe(black, real_bot)
    assert ok_black is False and reason_black == "right_hud_missing"


def test_screen_safe_rejects_chat_pause_close_buttons_headers_death_vendor_waypoint_veto(monkeypatch):
    from play_runtime import inventory, panels, vision_io_core as poe2_checkpoint
    import ui_header_detector

    hud = _make_hud_frame()
    bot = _make_safe_bot()

    ok, reason = vision_ranged.check_screen_safe(_draw_chat_border(hud), bot)
    assert ok is False and reason == "right_chat_open"

    ok, reason = vision_ranged.check_screen_safe(_draw_pause_menu(hud), bot)
    assert ok is False and reason == "right_pause_menu"

    for cx, cy in ((938, 51), (327, 51), (475, 120), (612, 32)):
        ok, reason = vision_ranged.check_screen_safe(_draw_close_x(hud, cx, cy), bot)
        assert ok is False and reason == "right_ui_open"

    ok, reason = vision_ranged.check_screen_safe(hud, _make_safe_bot(hud=False))
    assert ok is False and reason == "right_hud_missing"

    ok, reason = vision_ranged.check_screen_safe(hud, _make_safe_bot(hp=0.01))
    assert ok is False and reason == "right_hp_invalid"

    ok, reason = vision_ranged.check_screen_safe(hud, _make_safe_bot(panel=True))
    assert ok is False and reason == "right_ui_open"

    ok, reason = vision_ranged.check_screen_safe(hud, bot, panel_veto=lambda f: True)
    assert ok is False and reason == "panel_veto"

    monkeypatch.setattr(poe2_checkpoint, "death_banner", lambda f: True)
    ok, reason = vision_ranged.check_screen_safe(hud, bot)
    assert ok is False and reason == "right_death_screen"
    monkeypatch.setattr(poe2_checkpoint, "death_banner", lambda f: False)

    monkeypatch.setattr(poe2_checkpoint, "_button_point", lambda f: (480, 430))
    ok, reason = vision_ranged.check_screen_safe(hud, bot)
    assert ok is False and reason == "right_death_screen"
    monkeypatch.setattr(poe2_checkpoint, "_button_point", lambda f: None)

    monkeypatch.setattr(inventory, "_dialog_exit_point", lambda f: (500, 400))
    ok, reason = vision_ranged.check_screen_safe(hud, bot)
    assert ok is False and reason == "right_dialog_exit"
    monkeypatch.setattr(inventory, "_dialog_exit_point", lambda f: None)

    monkeypatch.setattr(panels, "waypoint_layout", lambda f: True)
    ok, reason = vision_ranged.check_screen_safe(hud, bot)
    assert ok is False and reason == "right_waypoint_open"
    monkeypatch.setattr(panels, "waypoint_layout", lambda f: False)

    monkeypatch.setattr(
        ui_header_detector,
        "detect_ui_headers",
        lambda f: SimpleNamespace(visible_panels={"inventory"}),
    )
    ok, reason = vision_ranged.check_screen_safe(hud, bot)
    assert ok is False and reason == "right_ui_open"


@pytest.mark.parametrize("cursor", [
    (0.62, 0.45),
    (0.72, 0.45),
    (0.80, 0.50),
    (0.88, 0.50),
    (0.90, 0.50),
])
def test_right_field_valid_points_accepted_with_confirmed_permit(cursor):
    permit, shot, frame, _ = _mint_confirmed_permit(cursor=cursor)
    vision_ranged.attach_permit(shot, permit)
    pred = _pred(["mouse_right"], cursor=cursor)
    pt = vision_actions._point(pred, shot, frame)
    assert pt is not None
    assert vision_actions.drop_reason(pred, shot, frame, _BINDINGS) == ""


@pytest.mark.parametrize("cursor", [
    (0.91, 0.50),
    (0.95, 0.50),
    (0.72, 0.13),
    (0.72, 0.10),
    (0.72, 0.79),
    (0.72, 0.85),
    (0.83, 0.20),
    (0.85, 0.35),
    (0.82, 0.72),
    (0.85, 0.75),
])
def test_right_edge_and_hud_margins_rejected(cursor):
    frame = _make_hud_frame()
    bot = _make_safe_bot()
    gate = vision_ranged.RightAttackGate()
    shot1 = _make_shot(frame_id=1, capture_start=100.0)
    out1 = gate.evaluate(
        _pred(["mouse_right"], cursor=cursor),
        shot=shot1,
        frame=frame,
        bindings=_BINDINGS,
        bot=bot,
        now=100.05,
        expected_hwnd=77,
    )
    assert out1.permit is None and out1.primed is False
    assert vision_actions._point(_pred(["mouse_right"], cursor=cursor), shot1, frame) is None


@pytest.mark.parametrize("cursor", [(0.20, 0.60), (0.40, 0.50), (0.45, 0.43)])
def test_bottom_left_mask_remains_untouched(cursor):
    frame = _make_hud_frame()
    shot = _make_shot()
    pred = _pred(["mouse_right"], cursor=cursor)
    assert vision_actions._point(pred, shot, frame) is None
    assert vision_actions.drop_reason(pred, shot, frame, _BINDINGS) == "cursor_masked"


@pytest.mark.parametrize("keys", [
    ["mouse_left"],
    ["mouse_right", "mouse_left"],
    ["skill_5"],
    ["dodge"],
    ["mouse_right", "inventory"],
    ["mouse_right", "chat"],
    ["mouse_right", "unknown"],
    ["mouse_right", "skill_7"],
    [],
])
def test_right_side_permission_never_expands_to_non_right_or_unauthorized_keys(keys):
    frame = _make_hud_frame()
    bot = _make_safe_bot()
    gate = vision_ranged.RightAttackGate()
    shot1 = _make_shot(frame_id=1, capture_start=100.0)
    out = gate.evaluate(
        _pred(keys, cursor=(0.72, 0.45)),
        shot=shot1,
        frame=frame,
        bindings=_BINDINGS,
        bot=bot,
        now=100.05,
        expected_hwnd=77,
    )
    assert out.permit is None and out.primed is False
    assert vision_actions._point(_pred(keys, cursor=(0.72, 0.45)), shot1, frame) is None


def test_untrusted_bool_and_forged_or_mismatched_permit_always_rejected():
    permit, shot, frame, _ = _mint_confirmed_permit(cursor=(0.72, 0.45))
    pred = _pred(["mouse_right"], cursor=(0.72, 0.45))

    pred_with_bool = _pred(["mouse_right"], cursor=(0.72, 0.45), allow_right=True)
    pred_with_bool[vision_ranged.PERMIT_KEY] = True
    assert vision_actions._point(pred_with_bool, _make_shot(), frame) is None

    bool_shot = _make_shot()
    bool_shot[vision_ranged.PERMIT_KEY] = True
    assert vision_actions._point(pred, bool_shot, frame) is None
    assert vision_actions.drop_reason(pred, bool_shot, frame, _BINDINGS) == "cursor_bounds"

    forged = vision_ranged.RightAttackPermit(
        frame_id=shot["frameId"],
        capture_start=shot["captureStart"],
        client=shot["client"],
        aim=permit.aim,
        game_hwnd=77,
        _token=object(),
    )
    forged_shot = dict(shot)
    forged_shot[vision_ranged.PERMIT_KEY] = forged
    assert vision_actions._point(pred, forged_shot, frame) is None

    for mutation in (
        {"frameId": 999},
        {"captureStart": 100.5},
        {"client": (10, 0, 960, 576)},
        {"gameHwnd": 88},
        {"ok": False},
        {"cropFallback": True},
    ):
        bad_shot = dict(shot, **mutation)
        vision_ranged.attach_permit(bad_shot, permit)
        assert vision_actions._point(pred, bad_shot, frame) is None

    vision_ranged.attach_permit(shot, permit)
    shifted_pred = _pred(["mouse_right"], cursor=(0.74, 0.45))
    assert vision_actions._point(shifted_pred, shot, frame) is None

    low_conf = _pred(["mouse_right"], cursor=(0.72, 0.45), confidence=0.69)
    assert vision_actions._point(low_conf, shot, frame) is None

    left_pred = _pred(["mouse_left"], cursor=(0.72, 0.45))
    assert vision_actions._point(left_pred, shot, frame) is None


def test_two_fresh_frames_16px_gate_rejects_stale_duplicate_and_far_aim():
    frame = _make_hud_frame()
    bot = _make_safe_bot()
    gate = vision_ranged.RightAttackGate()

    s1 = _make_shot(frame_id=10, capture_start=200.0)
    o1 = gate.evaluate(_pred(["mouse_right"], (0.72, 0.45)), shot=s1, frame=frame,
                       bindings=_BINDINGS, bot=bot, now=200.04, expected_hwnd=77)
    assert o1.primed is True and o1.permit is None

    s_dup = _make_shot(frame_id=10, capture_start=200.08)
    o_dup = gate.evaluate(_pred(["mouse_right"], (0.72, 0.45)), shot=s_dup, frame=frame,
                          bindings=_BINDINGS, bot=bot, now=200.12, expected_hwnd=77)
    assert o_dup.permit is None and o_dup.primed is True

    s_back = _make_shot(frame_id=11, capture_start=200.05)
    o_back = gate.evaluate(_pred(["mouse_right"], (0.72, 0.45)), shot=s_back, frame=frame,
                           bindings=_BINDINGS, bot=bot, now=200.10, expected_hwnd=77)
    assert o_back.permit is None and o_back.primed is True

    s_far = _make_shot(frame_id=12, capture_start=200.12)
    o_far = gate.evaluate(_pred(["mouse_right"], (0.78, 0.45)), shot=s_far, frame=frame,
                          bindings=_BINDINGS, bot=bot, now=200.16, expected_hwnd=77)
    assert o_far.permit is None and o_far.primed is True

    s_ok = _make_shot(frame_id=13, capture_start=200.18)
    o_ok = gate.evaluate(_pred(["mouse_right"], (0.79, 0.45)), shot=s_ok, frame=frame,
                         bindings=_BINDINGS, bot=bot, now=200.22, expected_hwnd=77)
    assert o_ok.permit is not None and o_ok.primed is False

    s_stale = _make_shot(frame_id=14, capture_start=200.22)
    o_stale = gate.evaluate(_pred(["mouse_right"], (0.79, 0.45)), shot=s_stale, frame=frame,
                            bindings=_BINDINGS, bot=bot, now=200.70, expected_hwnd=77)
    assert o_stale.permit is None and o_stale.primed is False


@pytest.mark.parametrize("danger", ["forbidden", "waypoint_mask", "attack_mask", "ground_label", "waypoint_dest"])
def test_per_target_masks_reject_before_planning_and_before_execution(danger):
    frame = _make_hud_frame()
    aim = (round(0.72 * 960), round(0.45 * 576))
    kwargs = {}
    if danger in ("forbidden", "waypoint_mask", "attack_mask"):
        mask = np.zeros((576, 960), dtype=np.uint8)
        mask[aim[1] + 4, aim[0] - 4] = 255
        kwargs[danger] = mask
    elif danger == "ground_label":
        kwargs["ground_label"] = True
    elif danger == "waypoint_dest":
        kwargs["waypoint_dest"] = True
    bot = _make_safe_bot(**kwargs)

    gate = vision_ranged.RightAttackGate()
    s1 = _make_shot(frame_id=1, capture_start=100.0)
    out = gate.evaluate(_pred(["mouse_right"], (0.72, 0.45)), shot=s1, frame=frame,
                        bindings=_BINDINGS, bot=bot, now=100.05, expected_hwnd=77)
    assert out.permit is None and out.primed is False and out.veto is True

    ok_exec, reason_exec = vision_ranged.verify_before_execution(frame, bot, aim)
    assert ok_exec is False and reason_exec != ""


def test_right_side_cooldown_blocks_mouse_curve_and_walk_leakage_and_keeps_20cps(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    adapter = vision_actions.VisionActions()
    worker = Mock(return_value={"ok": True})
    allow = Mock(return_value=True)

    permit, shot, frame, _ = _mint_confirmed_permit(cursor=(0.72, 0.45), keys=("mouse_right", "move_left"))
    vision_ranged.attach_permit(shot, permit)
    pred = _pred(["mouse_right", "move_left"], cursor=(0.72, 0.45))

    assert adapter.step(pred, shot=shot, frame=frame, bindings=_BINDINGS, allow=allow, worker=worker) is True
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "click", "walk_pulse"]

    worker.reset_mock()
    allow.reset_mock()
    clock[0] = 10.05
    assert adapter.step(pred, shot=shot, frame=frame, bindings=_BINDINGS, allow=allow, worker=worker) is False
    worker.assert_not_called()
    allow.assert_not_called()

    adapter2 = vision_actions.VisionActions()
    worker2 = Mock(return_value={"ok": True})
    for i in range(10):
        clock[0] = 20.0 + i * 0.05
        p, s, f, _ = _mint_confirmed_permit(cursor=(0.72, 0.45))
        vision_ranged.attach_permit(s, p)
        adapter2._ready.clear()
        assert adapter2.step(_pred(["mouse_right"], (0.72, 0.45)), shot=s, frame=f,
                             bindings=_BINDINGS, allow=Mock(return_value=True), worker=worker2) is True
    assert worker2.call_count == 20
    worker2.reset_mock()
    clock[0] = 20.55
    p, s, f, _ = _mint_confirmed_permit(cursor=(0.72, 0.45))
    vision_ranged.attach_permit(s, p)
    adapter2._ready.clear()
    assert adapter2.step(_pred(["mouse_right"], (0.72, 0.45)), shot=s, frame=f,
                         bindings=_BINDINGS, allow=Mock(return_value=True), worker=worker2) is False
    worker2.assert_not_called()


def _make_session_env(
    tmp_path,
    monkeypatch,
    *,
    predictions,
    frame_fn=None,
    hud_fn=None,
    panel_fn=None,
    panel_veto_fn=None,
    forbidden_fn=None,
    attack_mask_fn=None,
    ground_label_fn=None,
    waypoint_dest_fn=None,
    identify_fn=None,
    target_fn=None,
    clock_step=0.02,
):
    import play_runtime
    from play_runtime import skill_bar

    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / "candidate.pt"
    metrics = folder / "metrics.json"
    candidate.write_bytes(b"candidate-bytes")
    metrics.write_text("{}", encoding="utf-8")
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
    default_frame = _make_hud_frame()
    frame_seq = [0]
    pred_seq = [0]
    pred_list = list(predictions)
    worker_starts = [0]
    seen_shots = []

    def fast_wait(delay=0.0):
        clock[0] += max(float(delay or 0.0), 0.05)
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
            cur_frame = frame_fn(frame_seq[0], timeout) if frame_fn is not None else default_frame
            shot = dict(
                ok=True,
                gameHwnd=77,
                cropFallback=False,
                captureStart=t,
                frameId=frame_seq[0],
            )
            seen_shots.append(shot)
            return shot, cur_frame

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

    cursor_pos = [0, 0]

    def fake_call_worker(action, params=None, timeout=None):
        if action == "mouse_curve" and isinstance(params, dict):
            cursor_pos[0], cursor_pos[1] = params["x"], params["y"]
        if action not in ("status", "shutdown"):
            dispatched.append((action, params))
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
        is_active_ingame_hud_bgr=Mock(
            side_effect=lambda f: hud_fn(f, frame_seq[0]) if hud_fn else real_bot.is_active_ingame_hud_bgr(f)
        ),
        estimate_hp_mp_ratio_bgr=Mock(side_effect=real_bot.estimate_hp_mp_ratio_bgr),
        detect_any_ui_panel_open_bgr=Mock(
            side_effect=lambda f: panel_fn(f, frame_seq[0]) if panel_fn else False
        ),
        build_interaction_zones_bgr=Mock(
            side_effect=lambda f: SimpleNamespace(
                forbidden=forbidden_fn(f, frame_seq[0]) if forbidden_fn else np.zeros((576, 960), np.uint8),
                waypoint_mask=np.zeros((576, 960), np.uint8),
                attack_mask=attack_mask_fn(f, frame_seq[0]) if attack_mask_fn else np.zeros((576, 960), np.uint8),
            )
        ),
        ground_label_at=Mock(
            side_effect=lambda f, pt: ground_label_fn(f, pt, frame_seq[0]) if ground_label_fn else False
        ),
        waypoint_destination=Mock(
            side_effect=lambda f, pt: waypoint_dest_fn(f, pt, frame_seq[0]) if waypoint_dest_fn else False
        ),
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

    panel_veto = Mock(side_effect=lambda f: panel_veto_fn(f, frame_seq[0]) if panel_veto_fn else False)
    feedback_inst = Mock()
    live_trainer_inst = Mock()
    identify_mock = Mock(side_effect=lambda f, slot: identify_fn(f, slot) if identify_fn else "Ice_Shot")

    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session.time, "time", lambda: now)
    monkeypatch.setattr(vision_actions, "monotonic", lambda: clock[0])
    monkeypatch.setattr(session, "_cursor_position", lambda: (cursor_pos[0], cursor_pos[1]))
    monkeypatch.setattr(session.demo, "_guard", Mock())
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (77, 123, 1.0))
    monkeypatch.setattr(
        session.demo,
        "_target",
        lambda t: target_fn(t, pred_seq[0]) if target_fn else t,
    )
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, None))
    monkeypatch.setattr(session.demo, "_check_screen", Mock())
    monkeypatch.setattr(session.demo, "GameFrames", FakeFrames)

    monkeypatch.setattr(skill_bar, "CONFIG", config)
    monkeypatch.setattr(skill_bar, "identify", identify_mock)
    monkeypatch.setattr(
        skill_bar,
        "catalog",
        Mock(return_value=([], {"Ice_Shot": ("얼음 화살", "primary"), "Buff_Only": ("버프", "buff")})),
    )

    for name, module in (
        ("controller", controller_mock),
        ("vision_io_core", bot_mock),
        ("vision_actions", vision_actions),
        (
            "vision_feedback",
            SimpleNamespace(
                Feedback=Mock(return_value=feedback_inst),
                executed=Mock(return_value=["mouse_right"]),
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
        identify=identify_mock,
        worker_starts=worker_starts,
        seen_shots=seen_shots,
        status_path=root / "vision_session_status.json",
    )


def _run_play(env):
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
            if exc.code != "cancelled":
                raise


def test_session_executes_confirmed_two_frame_right_attack_and_clears_permit(tmp_path, monkeypatch):
    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.72, 0.45)),
            _pred(["mouse_right"], (0.73, 0.45)),
        ],
    )
    _run_play(env)

    assert env.dispatched == [
        ("mouse_curve", {"x": 701, "y": 259, "duration": 55}),
        ("click", {"x": 701, "y": 259, "button": "right", "holdMs": 40, "aimed": True}),
    ]
    assert env.identify.call_count >= 2
    assert env.worker_starts[0] == 1
    assert all(vision_ranged.PERMIT_KEY not in s for s in env.seen_shots)
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["inputs"]["drops"].get("click_gate") == 1
    assert diag["inputs"]["total"] == 2


def test_session_single_right_frame_never_fires_and_left_to_right_needs_two_right_frames(tmp_path, monkeypatch):
    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.61, 0.45)),
            _pred(["mouse_right"], (0.625, 0.45)),
        ],
    )
    _run_play(env)

    assert env.dispatched == []


def test_session_retains_verify_attacks_and_blocks_non_attack_slot_at_right_side(tmp_path, monkeypatch):
    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.72, 0.45)),
            _pred(["mouse_right"], (0.72, 0.45)),
        ],
        identify_fn=lambda f, slot: "Buff_Only",
    )
    _run_play(env)

    assert env.dispatched == []
    diag = json.loads(env.status_path.read_text(encoding="utf-8"))
    assert diag["vetoes"].get("unverified_attack_slot", 0) >= 1


def test_session_execution_time_veto_blocks_click_when_ui_or_mask_appears_mid_step(tmp_path, monkeypatch):
    def attack_mask_before_click(frame, seq):
        mask = np.zeros((576, 960), dtype=np.uint8)
        if seq >= 4:
            mask[255:265, 686:696] = 255
        return mask

    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.72, 0.45)),
            _pred(["mouse_right"], (0.72, 0.45)),
        ],
        attack_mask_fn=attack_mask_before_click,
    )
    _run_play(env)

    assert [a for a, _ in env.dispatched] == ["mouse_curve"]
    assert all(a != "click" for a, _ in env.dispatched)


def test_session_focus_loss_prevents_primed_right_attack_leakage_and_no_duplicate_workers(tmp_path, monkeypatch):
    lost_once = [False]
    orig_evaluate = vision_ranged.RightAttackGate.evaluate
    primed_seen = [0]

    def spy_evaluate(self, *args, **kwargs):
        out = orig_evaluate(self, *args, **kwargs)
        if out.primed:
            primed_seen[0] += 1
        return out

    monkeypatch.setattr(vision_ranged.RightAttackGate, "evaluate", spy_evaluate)

    def target_drop_after_primed(target, pred_count):
        if primed_seen[0] >= 1 and not lost_once[0]:
            lost_once[0] = True
            return None
        return target

    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.72, 0.45)),
            _pred(["mouse_right"], (0.72, 0.45)),
        ],
        target_fn=target_drop_after_primed,
    )
    _run_play(env)

    assert primed_seen[0] == 2
    assert lost_once[0] is True
    assert env.dispatched == []
    assert env.worker_starts[0] == 1
    assert all(vision_ranged.PERMIT_KEY not in s for s in env.seen_shots)


def test_session_executes_right_attack_with_wasd_move_and_blocks_ui_mid_step(tmp_path, monkeypatch):
    env = _make_session_env(
        tmp_path,
        monkeypatch,
        predictions=[
            _pred(["mouse_right", "move_left"], (0.76, 0.50)),
            _pred(["mouse_right", "move_left"], (0.76, 0.50)),
        ],
    )
    _run_play(env)

    assert env.dispatched == [
        ("mouse_curve", {"x": 730, "y": 288, "duration": 55}),
        ("click", {"x": 730, "y": 288, "button": "right", "holdMs": 40, "aimed": True}),
        ("walk_pulse", {"direction": "left", "holdMs": 110}),
    ]

    hud_frame = _make_hud_frame()
    ui_frame = _draw_close_x(hud_frame, 938, 51)
    env2 = _make_session_env(
        tmp_path / "ui_mid",
        monkeypatch,
        predictions=[
            _pred(["mouse_right"], (0.72, 0.45)),
            _pred(["mouse_right"], (0.72, 0.45)),
        ],
        frame_fn=lambda seq, timeout: ui_frame if seq >= 4 else hud_frame,
    )
    _run_play(env2)

    assert [a for a, _ in env2.dispatched] == ["mouse_curve"]
    assert all(a != "click" for a, _ in env2.dispatched)
    diag2 = json.loads(env2.status_path.read_text(encoding="utf-8"))
    assert diag2["vetoes"].get("right_exec_veto", 0) >= 1
