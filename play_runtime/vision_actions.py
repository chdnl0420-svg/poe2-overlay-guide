"""Translate a single policy prediction into bounded, synchronous worker calls."""

from collections import deque
import math
from time import monotonic

from . import vision_ranged


_DIRECTIONS = ("up", "down", "left", "right")
_MOVES = dict(zip(_DIRECTIONS, "WSAD"))
_MOVE_KEYS = {f"move_{d}" for d in _DIRECTIONS}
_MOUSE_BUTTONS = frozenset({"mouse_left", "mouse_right"})
_SKILLS = {f"skill_{i}" for i in range(1, 9)}
_ALLOWED_MIXED_KEYS = frozenset(_MOUSE_BUTTONS | {"dodge"} | _MOVE_KEYS | _SKILLS)
_SAFE_WALK_CURSOR = (.50, .35)
_MAX_COMMANDS_PER_SECOND = 20
_RATE_WINDOW_SECONDS = 1.0


def _safe_walk_point(x, y, w, h):
    return {"x": x + round(_SAFE_WALK_CURSOR[0] * w), "y": y + round(_SAFE_WALK_CURSOR[1] * h)}


def is_walk_only(keys):
    if not isinstance(keys, (list, tuple)) or not keys or any(type(k) is not str for k in keys):
        return False
    actions = set(keys)
    if len(actions) != len(keys) or not actions <= _MOVE_KEYS:
        return False
    if {"move_up", "move_down"} <= actions or {"move_left", "move_right"} <= actions:
        return False
    return True


def _resolve_point(prediction, shot, frame):
    if (not hasattr(frame, "shape") or not hasattr(frame, "dtype")
            or frame.shape != (576, 960, 3) or frame.dtype != "uint8"):
        return None, "invalid_frame", False
    if not isinstance(prediction, dict):
        return None, "invalid_prediction", False
    if "confidence" not in prediction:
        return None, "invalid_confidence", False
    confidence = prediction["confidence"]
    if type(confidence) not in (int, float) or not (0 <= confidence <= 1):
        return None, "invalid_confidence", False
    if confidence < .70:
        return None, "low_confidence", False
    if "cursor" not in prediction:
        return None, "invalid_cursor", False
    cursor = prediction["cursor"]
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None, "invalid_cursor", False
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor):
        return None, "invalid_cursor", False
    if not (math.isfinite(u) and math.isfinite(v)):
        return None, "invalid_cursor", False
    if not isinstance(shot, dict) or "client" not in shot:
        return None, "invalid_client", False
    rect = shot["client"]
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return None, "invalid_client", False
    if any(type(n) is not int or abs(n) > 65535 for n in rect):
        return None, "invalid_client", False
    x, y, w, h = rect
    if w < 320 or h < 200:
        return None, "invalid_client", False
    walk_only = isinstance(prediction.get("keys"), list) and is_walk_only(prediction["keys"])
    if .10 <= u < .62 and .12 <= v <= .80:
        dx, dy = round(u*w), round(v*h)
        if not (dx*100 >= 62*w or dy < 35 or (dx*960 < 435*w and dy*576 >= 245*h)):
            return {"x": x+dx, "y": y+dy}, "", False
        if not walk_only:
            if dx*100 >= 62*w:
                permitted, _ = vision_ranged.validate_permit(shot, prediction, frame)
                if permitted is not None:
                    return permitted, "", True
            return None, "cursor_masked", False
    elif not walk_only:
        if u >= .62:
            permitted, _ = vision_ranged.validate_permit(shot, prediction, frame)
            if permitted is not None:
                return permitted, "", True
        return None, "cursor_bounds", False
    return _safe_walk_point(x, y, w, h), "", False


def _point_or_reason(prediction, shot, frame):
    point, reason, _ = _resolve_point(prediction, shot, frame)
    return point, reason


def _point(prediction, shot, frame):
    point, _ = _point_or_reason(prediction, shot, frame)
    return point


def _plan_or_reason(keys, bindings, point):
    if not isinstance(keys, list) or any(type(k) is not str for k in keys):
        return None, "invalid_keys"
    if not keys:
        return None, "empty_keys"
    actions = set(keys)
    if len(actions) != len(keys):
        return None, "duplicate_keys"
    moves = [d for d in _DIRECTIONS if "move_"+d in actions]
    if {"up", "down"} <= set(moves) or {"left", "right"} <= set(moves):
        return None, "conflicting_moves"
    if len(actions & _SKILLS) > 1 or ("mouse_left" in actions and len(actions) != 1):
        return None, "unsafe_keys"
    if not isinstance(bindings, dict):
        return None, "invalid_bindings"

    codes = {}
    for vk, name in bindings.items():
        if name in actions:
            if type(vk) is not int or name in codes:
                return None, "invalid_bindings"
            codes[name] = vk
    if codes.keys() != actions:
        return None, "unbound_keys"
    calls = []
    for name in sorted(actions):
        vk = codes[name]
        letter = 65 <= vk <= 90 and chr(vk) not in "WASDXIC"
        if name == "mouse_left" and vk == 1:
            calls.append(("click", dict(point, button="left", holdMs=40, aimed=True), "click", .6))
        elif name == "mouse_right" and vk == 2:
            calls.append(("click", dict(point, button="right", holdMs=40, aimed=True), "click", .18))
        elif name == "dodge" and (vk == 32 or letter):
            key = "Space" if vk == 32 else chr(vk)
            calls.append(("press_key", dict(keys=key, dodge=True, holdMs=45), name, .45))
        elif name in _SKILLS and (letter or 48 <= vk <= 57):
            calls.append(("press_key", dict(keys=chr(vk), holdMs=45), name, .25))
        elif not any(name == "move_"+d and vk == ord(_MOVES[d]) for d in moves):
            return None, "unsafe_binding"
    if moves:
        calls.append(("walk_pulse", dict(direction="+".join(moves), holdMs=110), None, 0))
    return calls, ""


def _plan(keys, bindings, point):
    calls, _ = _plan_or_reason(keys, bindings, point)
    return calls


def drop_reason(prediction, shot, frame, bindings):
    try:
        if (not hasattr(frame, "shape") or not hasattr(frame, "dtype")
                or frame.shape != (576, 960, 3) or frame.dtype != "uint8"):
            return "invalid_frame"
        if not isinstance(prediction, dict):
            return "invalid_prediction"
        if "confidence" not in prediction:
            return "invalid_confidence"
        confidence = prediction["confidence"]
        if type(confidence) not in (int, float) or not (0 <= confidence <= 1):
            return "invalid_confidence"
        if "keys" not in prediction:
            return "invalid_keys"
        keys = prediction["keys"]
        if not isinstance(keys, list) or any(type(k) is not str for k in keys):
            return "invalid_keys"
        if not keys:
            return "empty_keys"
        point, reason = _point_or_reason(prediction, shot, frame)
        if point is None:
            return reason
        plan, reason = _plan_or_reason(keys, bindings, point)
        if not plan:
            return reason or "invalid_plan"
        return ""
    except Exception:
        return "invalid_input"


def extract_safe_walk_prediction(prediction, shot, frame, bindings):
    if (not hasattr(frame, "shape") or not hasattr(frame, "dtype")
            or frame.shape != (576, 960, 3) or frame.dtype != "uint8"):
        return None
    if not isinstance(prediction, dict):
        return None
    confidence = prediction.get("confidence")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not (.70 <= confidence <= 1):
        return None
    cursor = prediction.get("cursor")
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor) or not (math.isfinite(u) and math.isfinite(v)):
        return None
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
    keys = prediction.get("keys")
    if not isinstance(keys, list) or not keys or any(type(k) is not str for k in keys):
        return None
    actions = set(keys)
    if len(actions) != len(keys):
        return None
    if not (actions & _MOUSE_BUTTONS) or not (actions <= _ALLOWED_MIXED_KEYS):
        return None
    moves = [f"move_{d}" for d in _DIRECTIONS if f"move_{d}" in actions]
    if not moves or not is_walk_only(moves):
        return None
    if not isinstance(bindings, dict):
        return None
    safe_point = _safe_walk_point(x, y, w, h)
    plan, reason = _plan_or_reason(moves, bindings, safe_point)
    if reason or not plan or any(item[0] != "walk_pulse" for item in plan):
        return None
    return dict(prediction, keys=moves)


class VisionActions:
    def __init__(self, max_commands=_MAX_COMMANDS_PER_SECOND, window_seconds=_RATE_WINDOW_SECONDS):
        if type(max_commands) is not int or max_commands < 1:
            raise ValueError("max_commands must be a positive integer")
        if type(window_seconds) not in (int, float) or not (0 < window_seconds < float("inf")):
            raise ValueError("window_seconds must be a positive finite number")
        self._ready = {}
        self._max_commands = max_commands
        self._window_seconds = float(window_seconds)
        self._dispatches = deque()
        self.last_drop_reason = ""

    def is_click_on_cooldown(self, now=None):
        t = monotonic() if now is None else now
        until = self._ready.get("click", 0)
        return type(until) in (int, float) and math.isfinite(until) and t < until

    def has_ready_non_move(self, keys, now=None):
        if not isinstance(keys, (list, tuple)):
            return False
        t = monotonic() if now is None else now
        for name in keys:
            if name in _MOVE_KEYS:
                continue
            group = "click" if name in _MOUSE_BUTTONS else name
            until = self._ready.get(group, 0)
            if not (type(until) in (int, float) and math.isfinite(until) and t < until):
                return True
        return False

    def _prune(self, now):
        while self._dispatches and now - self._dispatches[0] >= self._window_seconds:
            self._dispatches.popleft()

    def _has_budget(self, now, count):
        self._prune(now)
        return len(self._dispatches) + count <= self._max_commands

    def _consume_slot(self, now):
        self._prune(now)
        if len(self._dispatches) >= self._max_commands:
            return False
        self._dispatches.append(now)
        return True

    def release(self, worker):
        # The worker releases every pulse before returning. Preserve cooldowns
        # across guard transitions and never release another controller's holds.
        return True

    def step(self, prediction, *, shot, frame, bindings, allow, worker):
        self.last_drop_reason = ""
        try:
            point, point_reason, used_ranged = _resolve_point(prediction, shot, frame)
            if point is None:
                self.last_drop_reason = point_reason or "invalid_point"
                return False
            plan, plan_reason = _plan_or_reason(prediction["keys"], bindings, point)
            if not plan:
                self.last_drop_reason = plan_reason or "invalid_plan"
                return False
            now = monotonic()
            pending = [item for item in plan if now >= self._ready.get(item[2], 0)]
            if not pending:
                self.last_drop_reason = "cooldown"
                return False
            if used_ranged and not any(a == "click" and p.get("button") == "right" for a, p, _, _ in pending):
                self.last_drop_reason = "cooldown"
                return False
            if not is_walk_only(prediction["keys"]):
                pending.insert(0, ("mouse_curve", dict(point, duration=55), None, 0))
            if not self._has_budget(now, len(pending)):
                self.last_drop_reason = "rate_limit"
                return False
            for action, params, group, delay in pending:
                if allow() is not True:
                    self.last_drop_reason = "allow_veto"
                    return False
                attempt_at = monotonic()
                if not self._consume_slot(attempt_at):
                    self.last_drop_reason = "rate_limit"
                    return False
                if group:
                    self._ready[group] = attempt_at + delay
                if worker(action, params).get("ok") is not True:
                    self.last_drop_reason = "worker_error"
                    return False
            return True
        except Exception:
            self.last_drop_reason = "invalid_input"
            return False
