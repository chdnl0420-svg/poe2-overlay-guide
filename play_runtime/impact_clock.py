"""Schedule a single windup against capture and dispatch wall-clock times."""
from copy import copy
import math

from .boss_motion import same_title
from .boss_death import learned_windup


def _red(cue):
    return bool(getattr(cue, "red_glow", False) or getattr(cue, "learned_kind", None) == "red_glow")


class ImpactClock:
    def __init__(self):
        self._latency = .14
        self.reset()

    def reset(self):
        self.pending = None
        self.impact_at = self.due_at = 0.
        self._frame = .16
        self._source = self._missing = None
        self._title = self._zone = None
        self._fired = None

    def record_latency(self, seconds):
        if math.isfinite(seconds):
            sample = min(.35, max(.01, seconds))
            self._latency += .2 * (sample - self._latency)

    def reserve(self, now):
        return self.pending is not None and now + .40 >= self.due_at

    def _move(self, shift):
        if isinstance(shift, dict):
            shift = shift.get("dx"), shift.get("dy")
        try:
            dx, dy = map(float, shift)
        except (TypeError, ValueError, OverflowError):
            return False
        x, y = self._origin
        x, y = x + dx, y + dy
        if not (0 <= x < 960 and 0 <= y < 576):
            return False
        cue = self.pending
        kind = getattr(cue, "learned_kind", None)
        if not kind:
            return dx == dy == 0
        geometry = learned_windup(
            (x, y, kind, getattr(cue, "escape_mode", "away")), cue.title)
        if geometry is None:
            return False
        self._origin = x, y
        cue.center, cue.radius = geometry.center, geometry.radius
        cue.outline, cue.forecast = geometry.outline, geometry.forecast
        return True

    def tick(self, now, zone, bar, cue=None, shift=None, source_time=None):
        source = now if source_time is None else source_time
        if not math.isfinite(source):
            return None
        if zone != self._zone or (self._missing is not None and now - self._missing > .25):
            self.reset()
        if bar and (bar[0] != "boss" or not bar[1] or bar[1] <= 0):
            self.reset()
            return None
        if bar and self._title is not None and not same_title(bar, self._title):
            self.reset()
        self._zone = zone
        if self._source is not None:
            dt = source - self._source
            if dt < 0:
                return None
            if 0 < dt <= .6:
                self._frame += .25 * (dt - self._frame)
            if dt > 0 and self.pending and shift is not None and not self._move(shift):
                self.pending = None
        self._source = source
        if not bar:
            if self._missing is None:
                self._missing = now
            return None
        self._missing = None
        if cue is None:
            self._fired = None
        elif same_title(bar, cue.title):
            red = _red(cue)
            if ((self.pending is None and (self._fired is None or (red and not self._fired)))
                    or (self.pending and red and not _red(self.pending))):
                delay = getattr(cue, "delay_sec", None)
                if delay is None or not math.isfinite(delay) or delay < 0:
                    delay = .94 if red else .38
                self.pending = copy(cue)
                self._origin = cue.center
                self._title = cue.title
                self._delay = delay
                self.impact_at = source + delay
                self.due_at = self.impact_at
        if self.pending is None:
            return None
        # Budget a full analysis tick for slams, limiting lead on short cues.
        if _red(self.pending):
            lead = min(.625 * self._delay, self._latency + self._frame + .22)
        else:
            lead = min(.8 * self._delay, self._latency + .75 * self._frame + .12)
        self.due_at = min(self.due_at, self.impact_at - lead)
        if now + 1e-9 < self.due_at:
            return None
        result, self.pending = self.pending, None
        self._fired = _red(result)
        if now > self.impact_at + .25:
            return None
        result.eta = max(0., self.impact_at - now)
        return result
