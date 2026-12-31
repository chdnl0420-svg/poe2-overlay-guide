"""Translate a single policy prediction into bounded, synchronous worker calls."""

from collections import deque
import math
from time import monotonic
import uuid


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
    walk_only = isinstance(prediction.get("keys"), list) and is_walk_only(prediction["keys"])
    if not walk_only:
        if not (0.02 <= u <= 0.98 and 0.02 <= v <= 0.98):
            return None, "cursor_bounds", False
        from .vision_atlas_mapping import is_point_in_equipped_danger_zone
        from .vision_score_scene import _is_destroy_confirm_danger_point, _is_inventory_panel_open
        if _is_inventory_panel_open(frame):
            if is_point_in_equipped_danger_zone(float(u), float(v)):
                return None, "equipped_danger_zone_blocked", False
        if _is_destroy_confirm_danger_point(frame, float(u) * 960.0, float(v) * 576.0):
            return None, "destroy_confirm_blocked", False
        dx, dy = round(u * w), round(v * h)
        return {"x": x + dx, "y": y + dy}, "", False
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

    def release(self, worker):
        return self._release_hold(worker)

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

            if skill_is_channel:
                ch = chr(codes[skill_name])
                if not _is_safe_channel_char(ch):
                    self._release_hold(raw_release)
                    self.last_drop_reason = "unsafe_binding"
                    return False
                attack_token = "channel:" + ch
                desired_attack = attack_token
                desired_attack_label = skill_name
                desired_attack_role = "channel"
                attack_vks[skill_name] = codes[skill_name]
            elif skill_name is not None:
                item = plan_by_key.get(skill_name)
                if item is not None:
                    oneshots.append(item)

            if right_is_sustained:
                if not desired_attack:
                    desired_attack = "right"
                    desired_attack_label = "mouse_right"
                    desired_attack_role = right_role
                    attack_vks["mouse_right"] = codes["mouse_right"]
            elif "mouse_right" in actions and not desired_attack:
                item = plan_by_key.get("mouse_right")
                if item is not None:
                    oneshots.append(item)

            if "mouse_left" in actions:
                item = plan_by_key.get("mouse_left")
                if item is not None:
                    oneshots.append(item)

            if "dodge" in actions:
                item = plan_by_key.get("dodge")
                if item is not None:
                    oneshots.append(item)
                    desired_attack = desired_attack_label = desired_attack_role = ""
                    attack_vks.clear()

            oneshots.sort(key=lambda item: (item[0], item[2] or ""))

            wants_hold = bool(desired_dir or desired_attack)
            if not wants_hold and not oneshots:
                self._release_hold(raw_release)
                self.last_drop_reason = "invalid_plan"
                return False

            released_channel_start = None
            if sampled is not None and self._held_attack:
                old_point = self._last_aim_point
                same_aim = old_point is not None and point == old_point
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
            if sampled is not None and not sampled.point:
                if desired_attack or any(item[0] == "click" for item in oneshots):
                    self._release_hold(raw_release)
                    self.last_drop_reason = "unconfirmed_aim"
                    return False
                needs_aim = False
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

            dispatching = True
            for action, params, group, delay in commands:
                if allow() is not True:
                    self._release_hold(raw_release)
                    self.last_drop_reason = "allow_veto"
                    return False
                attempt_at = monotonic()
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
                        end = self._channel_sample_end if sampled is self._channel_sample else attempt_at + sampled.duration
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
                    if sampled is not None and desired_attack:
                        hold_params.update(aimX=point["x"], aimY=point["y"])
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
                    if action == "press_key" and sampled is not None and sampled.point:
                        params = dict(params, aimX=point["x"], aimY=point["y"])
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
            point, point_reason, _ = _resolve_point(prediction, shot, frame)
            if point is None:
                self.last_drop_reason = point_reason or "invalid_point"
                return False
            plan, plan_reason = _plan_or_reason(prediction["keys"], bindings, point)
            if not plan:
                self.last_drop_reason = plan_reason or "invalid_plan"
                return False
            pending = list(plan)
            if not is_walk_only(prediction["keys"]):
                pending.insert(0, ("mouse_curve", dict(point, duration=55), None, 0))
            for action, params, group, delay in pending:
                if allow() is not True:
                    self._release_hold(worker)
                    self.last_drop_reason = "allow_veto"
                    return False
                if worker(action, params).get("ok") is not True:
                    self.last_drop_reason = "worker_error"
                    return False
            return True
        except Exception:
            self.last_drop_reason = "invalid_input"
            return False
