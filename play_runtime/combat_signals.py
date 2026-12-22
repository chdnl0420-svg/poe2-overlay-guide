import math
from collections import deque

from .boss_motion import same_title


class CombatSignals:
    ACTIONS = frozenset(("RMB", "Space", "evade_step", "strafe", "mark"))
    REASONS = frozenset(("accepted", "PATTERN_CHANGED", "TARGET_LOST", "blocked"))
    THREATS = frozenset(("slam", "beam", "projectile", "aoe", "charge", "melee", "windup", "poison", "ground", "line", "cone", "circle"))

    def __init__(self):
        self.rows = deque(maxlen=48)
        self.zone = self.title = None

    @staticmethod
    def _num(value, default=0.0):
        try:
            value = float(value)
            return value if math.isfinite(value) else default
        except (TypeError, ValueError, OverflowError):
            return default

    @classmethod
    def _pct(cls, value):
        return round(max(0.0, min(100.0, cls._num(value))), 2)

    @classmethod
    def _point(cls, point):
        if isinstance(point, dict):
            point = (point.get("x"), point.get("y"))
        if not isinstance(point, (tuple, list)) or len(point) < 2:
            return None
        x, y = (cls._num(v, None) for v in point[:2])
        if x is None or y is None:
            return None
        return [max(0, min(767, round(x - 96))),
                max(0, min(399, round(y - 56)))]

    def observe(self, now, zone, bar, box, shift, hp, red_cover, glow, danger):
        title = bar[2] if bar and bar[0]=="boss" else None
        if title is None:
            return
        if (zone != self.zone or self.title is None or
                not same_title(bar,self.title) or
                (self.rows and now < self.rows[-1]["time"])):
            self.rows.clear()
        self.zone, self.title = zone, title
        box = box if isinstance(box, dict) else {}
        body = self._point(box.get("body", (box.get("aimX"), box.get("aimY"))))
        mark = self._point(box.get("markPoint"))
        velocity = None
        if body and self.rows:
            prev = self.rows[-1]
            dt = now - prev["time"]
            if prev["body"] and 0 < dt <= 0.5:
                if isinstance(shift, dict):
                    shift = (shift.get("dx"), shift.get("dy"))
                if not isinstance(shift, (tuple, list)) or len(shift) < 2:
                    shift = (0, 0)
                velocity = [
                    round(self._num((body[i] - prev["body"][i] -
                                     self._num(shift[i])) / dt), 2)
                    for i in range(2)
                ]
        kind = danger.get("kind") if isinstance(danger, dict) else danger
        self.rows.append({
            "time": now,
            "hp": self._pct(hp*100),
            "boss_hp_pct": self._pct(bar[1]),
            "body": body,
            "mark": mark,
            "velocity": velocity,
            "red_cover_pct": self._pct(red_cover) if red_cover is not None else None,
            "glow": bool(glow),
            "threat": kind if isinstance(kind, str) and kind in self.THREATS else None,
        })

    def action(self, now, action, result, point):
        now = self._num(now, None)
        if (not self.rows or now is None or
                not isinstance(action, str) or action not in self.ACTIONS or
                not 0 <= now - self.rows[-1]["time"] <= 0.21):
            return
        if isinstance(result, dict):
            result = result.get("reason", result.get("accepted", False))
        if result is True:
            result = "accepted"
        if not isinstance(result, str) or result not in self.REASONS:
            result = "blocked"
        key = "attack" if action in ("RMB", "mark") else "dodge"
        self.rows[-1][key] = {
            "action": action, "reason": result, "point": self._point(point)
        }

    def snapshot(self, zone, title, stamps):
        stamps = list(stamps)
        if not stamps:
            return []
        start = self._num(stamps[0])
        rows = tuple(self.rows) if (
            zone == self.zone and title is not None and self.title is not None and
            same_title(("boss",100,title),self.title)
        ) else ()
        frames = []
        for stamp in stamps:
            t = self._num(stamp, None)
            frame = {"ms": round((t - start) * 1000) if t is not None else None}
            if rows and t is not None:
                row = min(rows, key=lambda r: abs(r["time"] - t))
                if abs(row["time"] - t) <= 0.21:
                    for key, value in row.items():
                        if key == "time":
                            continue
                        if isinstance(value, dict):
                            value = {k: v[:] if isinstance(v, list) else v
                                     for k, v in value.items()}
                        elif isinstance(value, list):
                            value = value[:]
                        frame[key] = value
            frames.append(frame)
        return frames
