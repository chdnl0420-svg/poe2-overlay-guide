"""Translate a single policy prediction into bounded, synchronous worker calls."""

from time import monotonic


_DIRECTIONS = ("up", "down", "left", "right")
_MOVES = dict(zip(_DIRECTIONS, "WSAD"))
_SKILLS = {f"skill_{i}" for i in range(1, 9)}


def _point(prediction, shot, frame):
    if frame.shape != (576, 960, 3) or frame.dtype != "uint8":
        return None
    confidence = prediction["confidence"]
    if type(confidence) not in (int, float) or not .70 <= confidence <= 1:
        return None
    cursor = prediction["cursor"]
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None
    u, v = cursor
    if any(type(n) not in (int, float) for n in cursor):
        return None
    # Keep the cursor away from the HUD and the masked demonstration region.
    if not (.10 <= u < .62 and .12 <= v <= .80):
        return None
    rect = shot["client"]
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        return None
    if any(type(n) is not int or abs(n) > 65535 for n in rect):
        return None
    x, y, w, h = rect
    if w < 320 or h < 200:
        return None
    dx, dy = round(u*w), round(v*h)
    if dx*100 >= 62*w or dy < 35 or (dx*960 < 435*w and dy*576 >= 245*h):
        return None
    return {"x": x+dx, "y": y+dy}


def _plan(keys, bindings, point):
    if not isinstance(keys, list) or not keys or any(type(k) is not str for k in keys):
        return None
    actions = set(keys)
    if len(actions) != len(keys):
        return None
    moves = [d for d in _DIRECTIONS if "move_"+d in actions]
    if {"up", "down"} <= set(moves) or {"left", "right"} <= set(moves):
        return None
    if len(actions & _SKILLS) > 1 or ("mouse_left" in actions and len(actions) != 1):
        return None

    codes = {}
    for vk, name in bindings.items():
        if name in actions:
            if type(vk) is not int or name in codes:
                return None
            codes[name] = vk
    if codes.keys() != actions:
        return None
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
            return None
    if moves:
        calls.append(("walk_pulse", dict(direction="+".join(moves), holdMs=110), None, 0))
    return calls


class VisionActions:
    def __init__(self):
        self._ready = {}

    def release(self, worker):
        # The worker releases every pulse before returning. Preserve cooldowns
        # across guard transitions and never release another controller's holds.
        return True

    def step(self, prediction, *, shot, frame, bindings, allow, worker):
        try:
            point = _point(prediction, shot, frame)
            if point is None:
                return False
            plan = _plan(prediction["keys"], bindings, point)
            if not plan:
                return False
            now = monotonic()
            pending = [item for item in plan if now >= self._ready.get(item[2], 0)]
            if not pending:
                return False
            pending.insert(0, ("mouse_curve", dict(point, duration=55), None, 0))
            for action, params, group, delay in pending:
                if allow() is not True:
                    return False
                if group:
                    # A timeout may still have delivered the input.
                    self._ready[group] = monotonic() + delay
                if worker(action, params).get("ok") is not True:
                    return False
            return True
        except Exception:
            # Invalid input, guard exceptions and transport errors all stop dispatch.
            return False
