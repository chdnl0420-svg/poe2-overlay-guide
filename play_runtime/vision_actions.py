"""Translate a single policy prediction into bounded, synchronous worker calls."""

from collections import deque
from dataclasses import dataclass
import math
from time import monotonic
import uuid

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
_HOLD_LEASE_MS = 350
_HOLD_KEEP_INTERVAL = 0.12
_CHANNEL_MAX_HOLD_SECONDS = 2.0
_TOWN_PERMIT_KEY = "_vision_town_click_permit"
_TOWN_PERMIT_TOKEN = object()
_TOWN_WAYPOINT_CLOSE_POINT = (612, 32)
_TOWN_WAYPOINT_CLOSE_POINTS = ((612, 32), (600, 15), (750, 25))
_HEX_CHARS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class _TownClickPermit:
    frame_id: int
    client: tuple[int, int, int, int]
    cursor: tuple[float, float]
    point: tuple[int, int]
    decision_id: str
    kind: str
    game_hwnd: int | None
    _token: object


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def clear_town_permit(shot):
    if isinstance(shot, dict):
        shot.pop(_TOWN_PERMIT_KEY, None)


def attach_town_permit(shot, decision):
    clear_town_permit(shot)
    if not isinstance(shot, dict):
        return None
    if (
        shot.get("ok") is not True
        or shot.get("cropFallback") is not False
        or shot.get("emergencyStopped")
        or shot.get("nativeFatal")
    ):
        return None
    frame_id = shot.get("frameId")
    if type(frame_id) is not int:
        return None
    rect = shot.get("client")
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return None
    if any(type(n) is not int or abs(n) > 65535 for n in rect):
        return None
    x, y, w, h = rect
    if w < 320 or h < 200:
        return None
    if getattr(decision, "allow", None) is not True:
        return None
    kind = getattr(decision, "kind", None)
    if kind not in ("waypoint_open", "waypoint_select"):
        return None
    if getattr(decision, "actions", None) != ("mouse_left",):
        return None
    decision_id = getattr(decision, "decision_id", None)
    if not isinstance(decision_id, str) or not decision_id:
        return None
    if not _is_hex64(getattr(decision, "model_sha256", None)):
        return None
    if not _is_hex64(getattr(decision, "exam_id", None)):
        return None
    if getattr(decision, "frame_id", None) != frame_id:
        return None
    cursor = getattr(decision, "cursor", None)
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor):
        return None
    uf, vf = float(u), float(v)
    if not (math.isfinite(uf) and math.isfinite(vf) and 0.0 <= uf <= 1.0 and 0.0 <= vf <= 1.0):
        return None
    expected_px = (
        max(0, min(959, int(round(uf * 960)))),
        max(0, min(575, int(round(vf * 576)))),
    )
    target_px = getattr(decision, "target_px", None)
    verified_px = getattr(decision, "verified_px", None)
    if (
        not isinstance(target_px, (tuple, list))
        or len(target_px) != 2
        or tuple(target_px) != expected_px
        or not isinstance(verified_px, (tuple, list))
        or len(verified_px) != 2
        or any(type(n) is not int for n in verified_px)
    ):
        return None
    px, py = expected_px
    if kind == "waypoint_open":
        if not (65 < px < 895 and 95 < py < 444):
            return None
    else:
        if not (45 < px < 908 and 76 < py < 469):
            return None
        if any(math.hypot(px - cx, py - cy) <= 28.0 for cx, cy in _TOWN_WAYPOINT_CLOSE_POINTS):
            return None
    dx, dy = round(uf * w), round(vf * h)
    point = (x + dx, y + dy)
    shot[_TOWN_PERMIT_KEY] = _TownClickPermit(
        frame_id=frame_id,
        client=(x, y, w, h),
        cursor=(uf, vf),
        point=point,
        decision_id=decision_id,
        kind=kind,
        game_hwnd=shot.get("gameHwnd"),
        _token=_TOWN_PERMIT_TOKEN,
    )
    return {"x": point[0], "y": point[1]}


def _validate_town_permit(shot, prediction, frame):
    if not isinstance(shot, dict):
        return None
    permit = shot.get(_TOWN_PERMIT_KEY)
    if not isinstance(permit, _TownClickPermit) or permit._token is not _TOWN_PERMIT_TOKEN:
        return None
    if (
        not hasattr(frame, "shape")
        or not hasattr(frame, "dtype")
        or frame.shape != (576, 960, 3)
        or frame.dtype != "uint8"
    ):
        return None
    if not isinstance(prediction, dict) or prediction.get("keys") != ["mouse_left"]:
        return None
    confidence = prediction.get("confidence")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not (.70 <= confidence <= 1):
        return None
    cursor = prediction.get("cursor")
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None
    if any(type(n) not in (int, float) for n in cursor):
        return None
    if (float(cursor[0]), float(cursor[1])) != permit.cursor:
        return None
    if shot.get("frameId") != permit.frame_id:
        return None
    rect = shot.get("client")
    if not isinstance(rect, (tuple, list)) or len(rect) != 4 or tuple(rect) != permit.client:
        return None
    if shot.get("gameHwnd") != permit.game_hwnd:
        return None
    return {"x": permit.point[0], "y": permit.point[1]}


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


def _resolve_point(prediction, shot, frame, *, sampled=None):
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
    if sampled is not None:
        from .vision_score_scene import Option
        if (not isinstance(sampled, Option) or sampled.kind != "play" or confidence <= 0.
                or prediction.get("keys") != list(sampled.keys)):
            return None, "invalid_sample", False
        aim_x, aim_y = sampled.point or (480, 200)
        if prediction.get("cursor") != [aim_x / 960, aim_y / 576]:
            return None, "invalid_sample", False
    elif confidence < .70:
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
    if prediction.get("keys") == ["mouse_left"]:
        town_point = _validate_town_permit(shot, prediction, frame)
        if town_point is not None:
            return town_point, "", False
    walk_only = isinstance(prediction.get("keys"), list) and is_walk_only(prediction["keys"])
    if .10 <= u < .62 and .12 <= v <= .80:
        dx, dy = round(u*w), round(v*h)
        if not (dx*100 >= 62*w or dy < 35 or (dx*960 < 435*w and dy*576 >= 245*h)):
            return {"x": x+dx, "y": y+dy}, "", False
        if not walk_only:
            if dx*100 >= 62*w:
                permitted, _ = vision_ranged.validate_permit(shot, prediction, frame, sampled=sampled)
                if permitted is not None:
                    return permitted, "", True
            return None, "cursor_masked", False
    elif not walk_only:
        if u >= .62:
            permitted, _ = vision_ranged.validate_permit(shot, prediction, frame, sampled=sampled)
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


def _plan_or_reason(keys, bindings, point, *, sampled_m4_buff=False):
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
        elif name == "skill_2" and vk == 5 and sampled_m4_buff and keys == ["skill_2"]:
            calls.append(("click", dict(point, button="x1", holdMs=45, aimed=True), name, .25))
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


def extract_bounds_recovery_walk(prediction, shot, frame, bindings):
    """Convert a repeatedly bounds-blocked click into a safe walk-only prediction (no mouse click)."""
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
    if not isinstance(bindings, dict):
        return None
    du = float(u) - 0.5
    dv = float(v) - 0.5
    moves = []
    if abs(dv) >= 0.08:
        moves.append("move_down" if dv > 0 else "move_up")
    if abs(du) >= 0.08:
        moves.append("move_right" if du > 0 else "move_left")
    if not moves:
        moves = ["move_up"]
    if not is_walk_only(moves):
        return None
    safe_point = _safe_walk_point(x, y, w, h)
    plan, reason = _plan_or_reason(moves, bindings, safe_point)
    if reason or not plan or any(item[0] != "walk_pulse" for item in plan):
        return None
    return dict(prediction, keys=moves)


def _is_safe_channel_char(ch):
    return isinstance(ch, str) and len(ch) == 1 and (
        ("A" <= ch <= "Z" and ch not in "WASDXIC") or ("0" <= ch <= "9")
    )


def _valid_hold_response(res, direction, attack, seq):
    return (
        isinstance(res, dict)
        and res.get("ok") is True
        and res.get("direction") == direction
        and res.get("attack") == attack
        and type(res.get("seq")) is int
        and res.get("seq") == seq
    )


def _held_bindings_unchanged(held_vks, bindings):
    if not held_vks:
        return True
    if not isinstance(bindings, dict):
        return False
    for label, expected_vk in held_vks.items():
        matches = [vk for vk, name in bindings.items() if name == label]
        if len(matches) != 1 or type(matches[0]) is not int or matches[0] != expected_vk:
            return False
    return True


def _binding_codes_for_actions(actions, bindings):
    codes = {}
    for vk, name in bindings.items():
        if name in actions:
            codes[name] = vk
    return codes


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
        self._owner = uuid.uuid4().hex
        self._seq = 0
        self._held_direction = ""
        self._held_attack = ""
        self._held_attack_label = ""
        self._held_attack_role = ""
        self._held_vks = {}
        self._last_hold_at = None
        self._last_aim_point = None
        self._channel_started_at = None
        self._channel_sample = None
        self._channel_sample_end = 0.
        self.hold_deadline = None
        self._channel_locked = None
        self.last_hold_was_keep = False

    @property
    def owner(self):
        return self._owner

    @property
    def held_keys(self):
        keys = set()
        if self._held_direction:
            for d in self._held_direction.split("+"):
                keys.add("move_" + d)
        if self._held_attack_label:
            keys.add(self._held_attack_label)
        return keys

    @property
    def held_attack(self):
        return self._held_attack

    @property
    def holding(self):
        return bool(self._held_direction or self._held_attack)

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def _clear_hold_state(self):
        self.hold_deadline = None
        self._held_direction = ""
        self._held_attack = ""
        self._held_attack_label = ""
        self._held_attack_role = ""
        self._held_vks = {}
        self._last_hold_at = None
        self._last_aim_point = None
        self._channel_started_at = None

    def _release_hold(self, worker, *, force=False, retain_on_error=False):
        if not self.holding and not force:
            return True
        seq = self._next_seq()
        params = {"owner": self._owner, "seq": seq}
        if not retain_on_error:
            self._clear_hold_state()
        try:
            res = worker("vision_release", params) if callable(worker) else None
        except Exception:
            res = None
        released = isinstance(res, dict) and res.get("ok") is True
        if released and retain_on_error:
            self._clear_hold_state()
        return released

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
        return self._release_hold(worker)

    def _maybe_clear_channel_lock(self, prediction):
        if self._channel_locked is None:
            return
        if not isinstance(prediction, dict):
            return
        keys = prediction.get("keys")
        if isinstance(keys, list) and all(type(k) is str for k in keys):
            if self._channel_locked not in keys:
                self._channel_locked = None

    def step_sustained(
        self,
        prediction,
        *,
        shot,
        frame,
        bindings,
        allow,
        worker,
        role_by_key=None,
        release_worker=None,
        sampled=None,
    ):
        self.last_drop_reason = ""
        self.last_hold_was_keep = False
        raw_release = release_worker if release_worker is not None else worker
        hold_attempted = False
        dispatching = False
        try:
            self._maybe_clear_channel_lock(prediction)
            if role_by_key is None:
                roles = {}
            elif isinstance(role_by_key, dict):
                roles = role_by_key
            else:
                self._release_hold(raw_release)
                self.last_drop_reason = "invalid_roles"
                return False

            point, point_reason, used_ranged = _resolve_point(prediction, shot, frame, sampled=sampled)
            if point is None:
                self._release_hold(raw_release)
                self.last_drop_reason = point_reason or "invalid_point"
                return False

            keys = prediction["keys"]
            plan, plan_reason = _plan_or_reason(
                keys, bindings, point, sampled_m4_buff=sampled is not None and roles.get("skill_2") == "buff"
            )
            if not plan:
                self._release_hold(raw_release)
                self.last_drop_reason = plan_reason or "invalid_plan"
                return False

            if self.holding and not _held_bindings_unchanged(self._held_vks, bindings):
                self._release_hold(raw_release)
                self.last_drop_reason = "changed_key"
                return False

            actions = set(keys)
            codes = _binding_codes_for_actions(actions, bindings)
            moves = [d for d in _DIRECTIONS if "move_" + d in actions]
            desired_dir = "+".join(moves)
            move_vks = {f"move_{d}": codes[f"move_{d}"] for d in moves}

            skill_name = next(iter(actions & _SKILLS), None)
            skill_role = roles.get(skill_name) if skill_name else None
            right_role = roles.get("mouse_right") if "mouse_right" in actions else None
            skill_is_channel = skill_name is not None and skill_role == "channel"
            right_is_primary = "mouse_right" in actions and right_role == "primary"
            right_is_channel = "mouse_right" in actions and right_role == "channel"
            right_is_sustained = right_is_primary or right_is_channel

            now = monotonic()
            sampled_channel = sampled is not None and skill_is_channel
            if sampled_channel and (type(sampled.duration) not in (int, float)
                                    or not math.isfinite(sampled.duration) or sampled.duration <= 0):
                self._release_hold(raw_release)
                self.last_drop_reason = "invalid_sample"
                return False
            if self._held_attack_role == "channel":
                still_channeling = (
                    (self._held_attack_label == skill_name and skill_is_channel)
                    or (self._held_attack_label == "mouse_right" and right_is_channel)
                )
                if (
                    still_channeling
                    and self._channel_started_at is not None
                    and (now - self._channel_started_at) >= _CHANNEL_MAX_HOLD_SECONDS - 1e-9
                ):
                    capped_label = self._held_attack_label
                    self._release_hold(raw_release)
                    self._channel_locked = capped_label
                    self.last_drop_reason = "channel_cap"
                    return False
            if sampled_channel and sampled is self._channel_sample and now >= self._channel_sample_end:
                self._release_hold(raw_release)
                self.last_drop_reason = "channel_elapsed"
                return False

            plan_by_key = {}
            for item in plan:
                if item[0] == "click" and item[2] == "click":
                    plan_by_key["mouse_" + item[1]["button"]] = item
                elif item[0] in ("click", "press_key"):
                    plan_by_key[item[2]] = item

            desired_attack = ""
            desired_attack_label = ""
            desired_attack_role = ""
            attack_vks = {}
            oneshots = []
            channel_locked_hit = False
            cooldown_blocked = False

            if skill_is_channel:
                ch = chr(codes[skill_name])
                if not _is_safe_channel_char(ch):
                    self._release_hold(raw_release)
                    self.last_drop_reason = "unsafe_binding"
                    return False
                if self._channel_locked == skill_name:
                    channel_locked_hit = True
                else:
                    attack_token = "channel:" + ch
                    continuing = (
                        self._held_attack == attack_token
                        and self._held_attack_label == skill_name
                        and self._held_attack_role == "channel"
                    )
                    if continuing or now >= self._ready.get(skill_name, 0):
                        desired_attack = attack_token
                        desired_attack_label = skill_name
                        desired_attack_role = "channel"
                        attack_vks[skill_name] = codes[skill_name]
                    else:
                        cooldown_blocked = True
            elif skill_name is not None:
                item = plan_by_key.get(skill_name)
                if item is not None:
                    if now >= self._ready.get(item[2], 0):
                        oneshots.append(item)
                    else:
                        cooldown_blocked = True

            if right_is_sustained:
                if not desired_attack:
                    if right_is_channel and self._channel_locked == "mouse_right":
                        channel_locked_hit = True
                    else:
                        continuing = (
                            self._held_attack == "right"
                            and self._held_attack_label == "mouse_right"
                            and self._held_attack_role == right_role
                        )
                        if continuing or now >= self._ready.get("click", 0):
                            desired_attack = "right"
                            desired_attack_label = "mouse_right"
                            desired_attack_role = right_role
                            attack_vks["mouse_right"] = codes["mouse_right"]
                        else:
                            cooldown_blocked = True
            elif "mouse_right" in actions and not desired_attack:
                item = plan_by_key.get("mouse_right")
                if item is not None:
                    if now >= self._ready.get(item[2], 0):
                        oneshots.append(item)
                    else:
                        cooldown_blocked = True

            if "mouse_left" in actions:
                item = plan_by_key.get("mouse_left")
                if item is not None:
                    if now >= self._ready.get(item[2], 0):
                        oneshots.append(item)
                    else:
                        cooldown_blocked = True

            if "dodge" in actions:
                item = plan_by_key.get("dodge")
                if item is not None:
                    if now >= self._ready.get(item[2], 0):
                        oneshots.append(item)
                        desired_attack = desired_attack_label = desired_attack_role = ""
                        attack_vks.clear()
                    else:
                        cooldown_blocked = True

            oneshots.sort(key=lambda item: (item[0], item[2] or ""))

            has_right_exec = desired_attack == "right" or any(
                a == "click" and p.get("button") == "right" for a, p, _, _ in oneshots
            )
            if used_ranged and not has_right_exec:
                self._release_hold(raw_release)
                self.last_drop_reason = "channel_locked" if channel_locked_hit else "cooldown"
                return False

            wants_hold = bool(desired_dir or desired_attack)
            if not wants_hold and not oneshots:
                self._release_hold(raw_release)
                if channel_locked_hit:
                    self.last_drop_reason = "channel_locked"
                elif cooldown_blocked:
                    self.last_drop_reason = "cooldown"
                else:
                    self.last_drop_reason = "invalid_plan"
                return False

            released_channel_start = None
            if sampled is not None and self._held_attack:
                old_point = self._last_aim_point
                _, _, width, height = shot["client"]
                same_aim = old_point is not None and math.hypot(
                    (point["x"] - old_point["x"]) * 960 / width,
                    (point["y"] - old_point["y"]) * 576 / height,
                ) < 12
                same_attack = (desired_attack == self._held_attack
                               and desired_attack_role == self._held_attack_role)
                new_channel_choice = sampled_channel and self._channel_sample is not sampled
                if oneshots or (desired_attack and (not same_aim or not same_attack or new_channel_choice)):
                    released_channel_start = self._channel_started_at if same_attack else None
                    if not self._release_hold(raw_release, retain_on_error=True):
                        self.last_drop_reason = "worker_error"
                        return False
            if not wants_hold:
                self._release_hold(raw_release)

            state_unchanged = (
                self.holding
                and desired_dir == self._held_direction
                and desired_attack == self._held_attack
                and desired_attack_label == self._held_attack_label
                and desired_attack_role == self._held_attack_role
            )

            keep_due = (
                self._last_hold_at is None
                or (now - self._last_hold_at) >= _HOLD_KEEP_INTERVAL - 1e-9
            )
            needs_aim = bool(oneshots) or (
                bool(desired_attack)
                and (desired_attack != self._held_attack or point != self._last_aim_point)
            )
            commands = []
            if needs_aim:
                commands.append(("mouse_curve", dict(point, duration=55), None, 0))
            commands.extend(oneshots)
            if wants_hold and (oneshots or not state_unchanged or keep_due or (sampled is not None and needs_aim)):
                commands.append(("vision_hold", None, None, 0))
            if not commands:
                if allow() is not True:
                    self._release_hold(raw_release)
                    self.last_drop_reason = "allow_veto"
                    return False
                if sampled_channel and sampled is self._channel_sample and monotonic() >= self._channel_sample_end:
                    self._release_hold(raw_release)
                    self.last_drop_reason = "channel_elapsed"
                    return False
                self.last_hold_was_keep = True
                return True

            if not self._has_budget(now, len(commands)):
                self._release_hold(raw_release)
                self.last_drop_reason = "rate_limit"
                return False

            starting_new_attack = bool(desired_attack) and (
                desired_attack != self._held_attack
                or desired_attack_label != self._held_attack_label
                or desired_attack_role != self._held_attack_role
            )
            attack_group = None
            attack_delay = 0
            if starting_new_attack:
                if desired_attack_label == "mouse_right":
                    attack_group = "click"
                    attack_delay = 0.18
                else:
                    attack_group = desired_attack_label
                    attack_delay = 0.25

            dispatching = True
            for action, params, group, delay in commands:
                if allow() is not True:
                    self._release_hold(raw_release)
                    self.last_drop_reason = "allow_veto"
                    return False
                attempt_at = monotonic()
                if not self._consume_slot(attempt_at):
                    self._release_hold(raw_release)
                    self.last_drop_reason = "rate_limit"
                    return False
                if action == "mouse_curve":
                    res = worker(action, params)
                    if not isinstance(res, dict) or res.get("ok") is not True:
                        self._release_hold(raw_release)
                        self.last_drop_reason = "worker_error"
                        return False
                    self._last_aim_point = dict(point)
                elif action == "vision_hold":
                    lease = _HOLD_LEASE_MS
                    self.hold_deadline = None
                    if sampled_channel and desired_attack.startswith("channel:"):
                        channel_start = (self._channel_started_at if self._held_attack == desired_attack
                                         else released_channel_start)
                        cap = (attempt_at if channel_start is None else channel_start) + _CHANNEL_MAX_HOLD_SECONDS
                        end = self._channel_sample_end if sampled is self._channel_sample else attempt_at + sampled.duration
                        end = min(cap, end)
                        self.hold_deadline = min(end, attempt_at + lease / 1000.)
                        lease = min(lease, int((end - attempt_at) * 1000))
                        if lease < 1:
                            self._release_hold(raw_release)
                            self.last_drop_reason = "channel_elapsed"
                            return False
                    seq = self._next_seq()
                    hold_params = {
                        "direction": desired_dir,
                        "attack": desired_attack,
                        "leaseMs": lease,
                        "seq": seq,
                        "owner": self._owner,
                    }
                    if attack_group:
                        self._ready[attack_group] = attempt_at + attack_delay
                    self.last_hold_was_keep = state_unchanged and not oneshots
                    hold_attempted = True
                    res = worker("vision_hold", hold_params)
                    if not _valid_hold_response(res, desired_dir, desired_attack, seq):
                        self._release_hold(raw_release, force=True)
                        self.last_drop_reason = "worker_error"
                        return False
                    if sampled_channel and desired_attack.startswith("channel:"):
                        self._channel_sample, self._channel_sample_end = sampled, end
                    was_same_channel = (
                        self._held_attack_role == "channel"
                        and desired_attack_role == "channel"
                        and desired_attack == self._held_attack
                        and desired_attack_label == self._held_attack_label
                    )
                    self._held_direction = desired_dir
                    self._held_attack = desired_attack
                    self._held_attack_label = desired_attack_label
                    self._held_attack_role = desired_attack_role
                    self._held_vks = {**move_vks, **attack_vks}
                    self._last_hold_at = attempt_at
                    if desired_attack_role == "channel":
                        if not was_same_channel:
                            self._channel_started_at = (attempt_at if released_channel_start is None
                                                        else released_channel_start)
                    else:
                        self._channel_started_at = None
                else:
                    if group:
                        self._ready[group] = attempt_at + delay
                    res = worker(action, params)
                    if not isinstance(res, dict) or res.get("ok") is not True:
                        self._release_hold(raw_release)
                        self.last_drop_reason = "worker_error"
                        return False
            return True
        except Exception:
            if self.holding or hold_attempted:
                self._release_hold(raw_release, force=True)
            self.last_drop_reason = "worker_error" if dispatching else "invalid_input"
            if sampled is not None:
                raise
            return False

    def step(self, prediction, *, shot, frame, bindings, allow, worker):
        self.last_drop_reason = ""
        if self.holding:
            self._release_hold(worker)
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
