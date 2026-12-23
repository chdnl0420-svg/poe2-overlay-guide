"""Human avoidance attempts only. No inference about hits or outcomes."""
import math

import cv2

from . import skill_bar


_DIRECTIONS = {"move_left": (-1, 0), "move_right": (1, 0),
               "move_up": (0, -1), "move_down": (0, 1)}


def _warning(frame):
    # Small field around the avatar, in units of 320 pixels per screen height.
    h, w = frame.shape[:2]
    x, y, r = w // 2, round(.47 * h), round(.22 * h)
    if r < 16 or x < r:
        return None
    patch = cv2.resize(frame[y-r:y+r, x-r:x+r], (140, 140))
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_or(cv2.inRange(hsv, (0, 180, 170), (8, 255, 255)),
                          cv2.inRange(hsv, (155, 180, 170), (179, 255, 255)))


def _exits(frame, before, dx, dy):
    mask, old = _warning(frame), _warning(before)
    if mask is None or old is None:
        return False
    # Require a newly appearing warning near the player. Static scenery and
    # sustained effects provide too little evidence of imminent danger.
    if cv2.countNonZero(old[62:78, 62:78]) > 12:
        return False
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if cv2.pointPolygonTest(c, (70, 70), False) < 0:
            continue
        if cv2.pointPolygonTest(c, (70+36*dx, 70+36*dy), False) >= 0:
            continue
        area = cv2.contourArea(c)
        (x, y), (a, b), angle = cv2.minAreaRect(c)
        if min(a, b) < 4 or area < 180:
            continue
        if max(a, b) >= max(55, 4*min(a, b)) and area > .78*a*b:
            theta = math.radians(angle + (90 if b > a else 0))
            return abs(dx*math.cos(theta) + dy*math.sin(theta)) < .45
        # Round area warning, with movement directed radially outward.
        (x, y), radius = cv2.minEnclosingCircle(c)
        if 11 <= radius <= 46 and area > .82*math.pi*radius**2:
            return (70-x)*dx + (70-y)*dy > .55*math.hypot(70-x, 70-y)
    return False


class EvasionDemo:
    """One instance per uninterrupted field segment, retaining one local frame."""

    def __init__(self, bindings):
        self.slots = {}
        for slot, key in bindings.items():
            if not 1 <= slot <= 8 or "+" in key or list(bindings.values()).count(key) != 1:
                continue
            action = ("mouse_" + skill_bar.MOUSE[key] if key in skill_bar.MOUSE
                      else f"skill_{slot}")
            self.slots[action] = slot
        self.last = None

    def observe(self, frame, t, actions, previous):
        before = None
        if self.last is not None:
            when, image = self.last
            if 0 < t-when <= .16 and image.shape == frame.shape:
                before = image
        self.last = t, frame
        down = actions - previous
        try:
            for action in sorted(down & self.slots.keys()):
                slot = self.slots[action]
                name = skill_bar.identify(frame, slot)
                if name is None and before is not None:
                    name = skill_bar.identify(before, slot)
                if name == "Escape_Shot":
                    return {"kind": "escape_shot", "action": action}
            moves = down & _DIRECTIONS.keys()
            if before is None or not moves or "dodge" in actions:
                return None
            held = actions & _DIRECTIONS.keys()
            dx, dy = map(sum, zip(*(_DIRECTIONS[k] for k in held)))
            length = math.hypot(dx, dy)
            if dx*dx + dy*dy != len(held):
                return None
            if _exits(frame, before, dx/length, dy/length):
                return {"kind": "walk", "action": min(moves)}
        except (cv2.error, OSError, ValueError, KeyError, IndexError):
            # Optional evidence must never interrupt an otherwise valid recording.
            return None
        return None
