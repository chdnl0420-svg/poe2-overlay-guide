from dataclasses import dataclass
import math
from typing import Any

import numpy as np


PERMIT_KEY = "_vision_right_attack_permit"
_PERMIT_TOKEN = object()
MIN_CONFIDENCE = 0.70
RIGHT_U_MIN = 0.62
RIGHT_U_EPS = 0.615
RIGHT_U_MAX = 0.90
RIGHT_V_MIN = 0.14
RIGHT_V_MAX = 0.78
TOP_RIGHT_HUD_U = 82
TOP_RIGHT_HUD_V = 36
BOTTOM_RIGHT_HUD_U = 80
BOTTOM_RIGHT_HUD_V = 70
CONFIRM_RADIUS = 16
MAX_PAIR_GAP_SECONDS = 1.0
MAX_PLAN_AGE_SECONDS = 0.4
_DIRECTIONS = ("up", "down", "left", "right")
_MOVES = dict(zip(_DIRECTIONS, "WSAD"))
_MOVE_KEYS = frozenset(f"move_{d}" for d in _DIRECTIONS)
_SKILLS = frozenset(f"skill_{i}" for i in range(1, 9))
_ALLOWED_RIGHT_KEYS = frozenset({"mouse_right", "dodge"} | _MOVE_KEYS | _SKILLS)
_CLOSE_POINTS = ((938, 51), (327, 51), (475, 120), (612, 32))


@dataclass(frozen=True)
class RightAttackPermit:
    frame_id: int
    capture_start: float
    client: tuple[int, int, int, int]
    aim: tuple[int, int]
    game_hwnd: int | None
    _token: object


@dataclass(frozen=True)
class GateOutcome:
    permit: RightAttackPermit | None
    primed: bool
    aim: tuple[int, int] | None
    reason: str
    veto: bool


def valid_frame(frame: Any) -> bool:
    return (
        hasattr(frame, "shape")
        and hasattr(frame, "dtype")
        and frame.shape == (576, 960, 3)
        and frame.dtype == np.uint8
    )


def valid_client(shot: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(shot, dict) or "client" not in shot:
        return None
    rect = shot["client"]
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return None
    if any(type(n) is not int or abs(n) > 65535 for n in rect):
        return None
    x, y, w, h = rect
    if w < 320 or h < 200:
        return None
    return (x, y, w, h)


def valid_right_keys(keys: Any, bindings: Any = None) -> tuple[bool, str]:
    if not isinstance(keys, list) or any(type(k) is not str for k in keys):
        return False, "invalid_keys"
    if not keys:
        return False, "empty_keys"
    actions = set(keys)
    if len(actions) != len(keys):
        return False, "duplicate_keys"
    if "mouse_left" in actions:
        return False, "unsafe_keys"
    if "mouse_right" not in actions:
        return False, "not_mouse_right"
    if not actions <= _ALLOWED_RIGHT_KEYS:
        return False, "unsafe_keys"
    moves = [d for d in _DIRECTIONS if "move_" + d in actions]
    if {"up", "down"} <= set(moves) or {"left", "right"} <= set(moves):
        return False, "conflicting_moves"
    if len(actions & _SKILLS) > 1:
        return False, "unsafe_keys"
    if bindings is not None:
        if not isinstance(bindings, dict):
            return False, "invalid_bindings"
        codes = {}
        for vk, name in bindings.items():
            if name in actions:
                if type(vk) is not int or name in codes:
                    return False, "invalid_bindings"
                codes[name] = vk
        if codes.keys() != actions:
            return False, "unbound_keys"
        for name in actions:
            vk = codes[name]
            letter = 65 <= vk <= 90 and chr(vk) not in "WASDXIC"
            if name == "mouse_right":
                if vk != 2:
                    return False, "unsafe_binding"
            elif name == "dodge":
                if not (vk == 32 or letter):
                    return False, "unsafe_binding"
            elif name in _SKILLS:
                if not (letter or 48 <= vk <= 57):
                    return False, "unsafe_binding"
            elif not any(name == "move_" + d and vk == ord(_MOVES[d]) for d in moves):
                return False, "unsafe_binding"
    return True, ""


def is_right_side_cursor(prediction: Any, shot: Any) -> bool:
    if not isinstance(prediction, dict) or "cursor" not in prediction:
        return False
    cursor = prediction["cursor"]
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return False
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor):
        return False
    if not (math.isfinite(u) and math.isfinite(v)):
        return False
    rect = valid_client(shot)
    if rect is None:
        return False
    w = rect[2]
    return u >= RIGHT_U_MIN or round(u * w) * 100 >= 62 * w


def right_field_point(
    prediction: Any,
    shot: Any,
    frame: Any,
    *,
    sampled=None,
) -> tuple[dict[str, int] | None, tuple[int, int] | None, str]:
    if not valid_frame(frame):
        return None, None, "invalid_frame"
    if not isinstance(prediction, dict):
        return None, None, "invalid_prediction"
    if "confidence" not in prediction:
        return None, None, "invalid_confidence"
    confidence = prediction["confidence"]
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not (0 <= confidence <= 1):
        return None, None, "invalid_confidence"
    if sampled is not None:
        from .vision_score_scene import Option
        if (not isinstance(sampled, Option) or sampled.kind != "play" or not sampled.point or
                confidence <= 0 or prediction.get("keys") != list(sampled.keys)
                or prediction.get("cursor") != [sampled.point[0]/960, sampled.point[1]/576]):
            return None, None, "invalid_sample"
    elif confidence < MIN_CONFIDENCE:
        return None, None, "low_confidence"
    ok_keys, key_reason = valid_right_keys(prediction.get("keys"))
    if not ok_keys:
        return None, None, key_reason
    if "cursor" not in prediction:
        return None, None, "invalid_cursor"
    cursor = prediction["cursor"]
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None, None, "invalid_cursor"
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor):
        return None, None, "invalid_cursor"
    if not (math.isfinite(u) and math.isfinite(v)):
        return None, None, "invalid_cursor"
    rect = valid_client(shot)
    if rect is None:
        return None, None, "invalid_client"
    x, y, w, h = rect
    if not (RIGHT_U_EPS <= u <= RIGHT_U_MAX and RIGHT_V_MIN <= v <= RIGHT_V_MAX):
        return None, None, "cursor_bounds"
    dx, dy = round(u * w), round(v * h)
    if not (u >= RIGHT_U_MIN or dx * 100 >= 62 * w) or dx * 100 > 90 * w:
        return None, None, "cursor_bounds"
    if dy < 35:
        return None, None, "cursor_masked"
    if dx * 960 < 435 * w and dy * 576 >= 245 * h:
        return None, None, "cursor_masked"
    if dx * 100 >= TOP_RIGHT_HUD_U * w and dy * 100 <= TOP_RIGHT_HUD_V * h:
        return None, None, "cursor_masked"
    if dx * 100 >= BOTTOM_RIGHT_HUD_U * w and dy * 100 >= BOTTOM_RIGHT_HUD_V * h:
        return None, None, "cursor_masked"
    aim = (round(dx * 960 / w), round(dy * 576 / h))
    if not (12 <= aim[0] <= 960 - 13 and 12 <= aim[1] <= 576 - 13):
        return None, None, "cursor_bounds"
    return {"x": x + dx, "y": y + dy}, aim, ""


def check_shot_fresh(
    shot: Any,
    now: float,
    *,
    max_age: float = MAX_PLAN_AGE_SECONDS,
    expected_hwnd: int | None = None,
) -> tuple[bool, str]:
    if not isinstance(shot, dict):
        return False, "right_shot_invalid"
    if shot.get("ok") is not True or shot.get("cropFallback") is not False:
        return False, "right_shot_invalid"
    if shot.get("emergencyStopped") or shot.get("nativeFatal"):
        return False, "right_shot_invalid"
    if type(shot.get("frameId")) is not int:
        return False, "right_shot_invalid"
    start = shot.get("captureStart")
    if type(start) not in (int, float) or not math.isfinite(start):
        return False, "right_shot_invalid"
    if type(now) not in (int, float) or not math.isfinite(now):
        return False, "right_shot_invalid"
    age = now - start
    if not (0 <= age < max_age):
        return False, "prediction_stale"
    if expected_hwnd is not None and shot.get("gameHwnd") != expected_hwnd:
        return False, "focus_hwnd_mismatch"
    if valid_client(shot) is None:
        return False, "invalid_client"
    return True, ""


def check_screen_safe(frame: Any, bot: Any, *, panel_veto: Any = None) -> tuple[bool, str]:
    if not valid_frame(frame):
        return False, "invalid_frame"
    try:
        hud_fn = getattr(bot, "is_active_ingame_hud_bgr", None)
        if not callable(hud_fn) or hud_fn(frame) is not True:
            return False, "right_hud_missing"
        hp_fn = getattr(bot, "estimate_hp_mp_ratio_bgr", None)
        if not callable(hp_fn):
            return False, "right_hud_missing"
        ratio = hp_fn(frame)
        if not isinstance(ratio, (tuple, list)) or len(ratio) != 2:
            return False, "right_hp_invalid"
        hp, mp = ratio
        if (
            type(hp) not in (int, float)
            or type(mp) not in (int, float)
            or not (math.isfinite(hp) and math.isfinite(mp))
            or not (0.02 < hp <= 1.0 and 0.0 <= mp <= 1.0)
        ):
            return False, "right_hp_invalid"

        from . import demo_recording as _demo
        from . import inventory as _inventory
        from . import panels as _panels
        from . import vision_io_core as _checkpoint
        from ui_header_detector import detect_ui_headers

        if _demo._chat(frame) is not False:
            return False, "right_chat_open"
        if _checkpoint.death_banner(frame) is not False:
            return False, "right_death_screen"
        if _checkpoint._button_point(frame) is not None:
            return False, "right_death_screen"
        if _demo._pause_menu(frame) is not False:
            return False, "right_pause_menu"
        if _inventory._dialog_exit_point(frame) is not None:
            return False, "right_dialog_exit"
        headers = detect_ui_headers(frame)
        if getattr(headers, "visible_panels", None):
            return False, "right_ui_open"
        panel_fn = getattr(bot, "detect_any_ui_panel_open_bgr", None)
        if not callable(panel_fn):
            return False, "right_ui_open"
        from . import vision_io_core as _real_bot
        if panel_fn is _real_bot.detect_any_ui_panel_open_bgr:
            # Avoid false positives from coarse _has_panel_title HSV heuristic during combat;
            # real panels are already gated by detect_ui_headers, _CLOSE_POINTS, _pause_menu,
            # _dialog_exit_point, waypoint_layout, and panel_veto.
            if _panels.waypoint_map(frame) is not False:
                return False, "right_waypoint_open"
        elif panel_fn(frame) is not False:
            return False, "right_ui_open"
        if _panels.waypoint_layout(frame) is not False:
            return False, "right_waypoint_open"
        for cx, cy in _CLOSE_POINTS:
            if _panels.close_point(frame, cx, cy) is not False:
                return False, "right_ui_open"
        if panel_veto is not None and panel_veto(frame) is not False:
            return False, "panel_veto"
        return True, ""
    except Exception:
        return False, "right_screen_error"


def check_target_safe(frame: Any, bot: Any, aim: Any) -> tuple[bool, str]:
    if not valid_frame(frame):
        return False, "aim_mask_shape"
    if not isinstance(aim, (tuple, list)) or len(aim) != 2:
        return False, "aim_out_of_bounds"
    x, y = aim
    if type(x) is not int or type(y) is not int:
        return False, "aim_out_of_bounds"
    if not (12 <= x <= 960 - 13 and 12 <= y <= 576 - 13):
        return False, "aim_out_of_bounds"
    try:
        zones_fn = getattr(bot, "build_interaction_zones_bgr", None)
        label_fn = getattr(bot, "ground_label_at", None)
        wp_dest_fn = getattr(bot, "waypoint_destination", None)
        if not (callable(zones_fn) and callable(label_fn) and callable(wp_dest_fn)):
            return False, "aim_mask_shape"
        zones = zones_fn(frame)
        masks = [
            ("aim_forbidden_zone", getattr(zones, "forbidden", None)),
            ("aim_waypoint_zone", getattr(zones, "waypoint_mask", None)),
        ]
        attack_mask = getattr(zones, "attack_mask", None)
        if attack_mask is not None:
            masks.append(("aim_forbidden_zone", attack_mask))
        for code, mask in masks:
            if mask is None or not hasattr(mask, "shape") or mask.shape != frame.shape[:2]:
                return False, "aim_mask_shape"
            patch = mask[y - 12:y + 13, x - 12:x + 13]
            if patch.shape != (25, 25):
                return False, "aim_out_of_bounds"
            if patch.any():
                return False, code
        if label_fn(frame, (x, y)) is not False:
            return False, "aim_ground_label"
        if wp_dest_fn(frame, (x, y)) is not False:
            return False, "aim_waypoint_dest"
        return True, ""
    except Exception:
        return False, "aim_mask_shape"


def verify_before_execution(
    frame: Any,
    bot: Any,
    aim: tuple[int, int],
    *,
    panel_veto: Any = None,
) -> tuple[bool, str]:
    ok_screen, screen_reason = check_screen_safe(frame, bot, panel_veto=panel_veto)
    if not ok_screen:
        return False, screen_reason
    return check_target_safe(frame, bot, aim)


def attach_permit(shot: Any, permit: Any) -> bool:
    if (
        isinstance(shot, dict)
        and isinstance(permit, RightAttackPermit)
        and permit._token is _PERMIT_TOKEN
    ):
        shot[PERMIT_KEY] = permit
        return True
    return False


def clear_permit(shot: Any) -> None:
    if isinstance(shot, dict):
        shot.pop(PERMIT_KEY, None)


def validate_permit(
    shot: Any,
    prediction: Any,
    frame: Any,
    bindings: Any = None,
    *,
    sampled=None,
) -> tuple[dict[str, int] | None, str]:
    if not isinstance(shot, dict):
        return None, "invalid_client"
    permit = shot.get(PERMIT_KEY)
    if not isinstance(permit, RightAttackPermit) or permit._token is not _PERMIT_TOKEN:
        return None, "missing_permit"
    if shot.get("ok") is not True or shot.get("cropFallback") is not False:
        return None, "invalid_permit"
    if shot.get("emergencyStopped") or shot.get("nativeFatal"):
        return None, "invalid_permit"
    rect = valid_client(shot)
    if rect is None or rect != permit.client:
        return None, "invalid_permit"
    if type(shot.get("frameId")) is not int or shot["frameId"] != permit.frame_id:
        return None, "invalid_permit"
    start = shot.get("captureStart")
    if type(start) not in (int, float) or start != permit.capture_start:
        return None, "invalid_permit"
    if permit.game_hwnd is not None and shot.get("gameHwnd") != permit.game_hwnd:
        return None, "invalid_permit"
    if bindings is not None:
        ok_keys, key_reason = valid_right_keys(prediction.get("keys") if isinstance(prediction, dict) else None, bindings)
        if not ok_keys:
            return None, key_reason
    point, aim, reason = right_field_point(prediction, shot, frame, sampled=sampled)
    if point is None:
        return None, reason
    if aim != permit.aim:
        return None, "invalid_permit"
    return point, ""


class RightAttackGate:
    def __init__(
        self,
        *,
        confirm_radius: int = CONFIRM_RADIUS,
        max_pair_gap: float = MAX_PAIR_GAP_SECONDS,
        max_plan_age: float = MAX_PLAN_AGE_SECONDS,
        require_pair: bool = False,
    ):
        self._confirm_radius = confirm_radius
        self._max_pair_gap = max_pair_gap
        self._max_plan_age = max_plan_age
        self._require_pair = bool(require_pair)
        self._previous = None

    def reset(self) -> None:
        self._previous = None

    def evaluate(
        self,
        prediction: Any,
        *,
        shot: Any,
        frame: Any,
        bindings: Any,
        bot: Any,
        now: float,
        panel_veto: Any = None,
        expected_hwnd: int | None = None,
        sampled=None,
    ) -> GateOutcome:
        if not is_right_side_cursor(prediction, shot):
            self.reset()
            return GateOutcome(None, False, None, "", False)
        ok_keys, key_reason = valid_right_keys(
            prediction.get("keys") if isinstance(prediction, dict) else None,
            bindings,
        )
        if not ok_keys:
            self.reset()
            return GateOutcome(None, False, None, key_reason, False)
        point, aim, pt_reason = right_field_point(prediction, shot, frame, sampled=sampled)
        if point is None or aim is None:
            self.reset()
            return GateOutcome(None, False, None, pt_reason, False)
        ok_fresh, fresh_reason = check_shot_fresh(
            shot,
            now,
            max_age=self._max_plan_age,
            expected_hwnd=expected_hwnd,
        )
        if not ok_fresh:
            self.reset()
            return GateOutcome(None, False, None, fresh_reason, False)
        ok_screen, screen_reason = check_screen_safe(frame, bot, panel_veto=panel_veto)
        if not ok_screen:
            self.reset()
            return GateOutcome(None, False, None, screen_reason, False)
        ok_target, target_reason = check_target_safe(frame, bot, aim)
        if not ok_target:
            self.reset()
            return GateOutcome(None, False, None, target_reason, True)

        frame_id = shot["frameId"]
        capture_start = shot["captureStart"]
        game_hwnd = shot.get("gameHwnd")
        prev = self._previous
        confirmed = not self._require_pair
        if not confirmed and prev is not None:
            prev_id, prev_start, prev_aim, prev_hwnd = prev
            if (
                frame_id != prev_id
                and capture_start > prev_start
                and capture_start - prev_start <= self._max_pair_gap
                and prev_hwnd == game_hwnd
                and sum((a - b) ** 2 for a, b in zip(prev_aim, aim)) <= self._confirm_radius ** 2
            ):
                confirmed = True
        self._previous = (frame_id, capture_start, aim, game_hwnd)
        if not confirmed:
            return GateOutcome(None, True, aim, "click_gate", False)
        permit = RightAttackPermit(
            frame_id=frame_id,
            capture_start=capture_start,
            client=valid_client(shot),
            aim=aim,
            game_hwnd=game_hwnd,
            _token=_PERMIT_TOKEN,
        )
        return GateOutcome(permit, False, aim, "", False)
