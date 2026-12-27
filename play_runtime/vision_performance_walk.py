from collections import Counter, deque
from zlib import crc32

import numpy as np

from .vision_move_rl import (
    _FRONTIER_MIN_DISP, _FRONTIER_MIN_STREAK, _NOVELTY_STRUCT_THRESHOLD,
    _REVISIT_STRUCT_THRESHOLD, _analyze_frame, _measure_coherent_translation,
    _shift_tolerant_struct_dist,
)
from .vision_performance_events import normalize_pure_move_direction


_VECTORS = {"up": -1j, "down": 1j, "left": -1, "right": 1}
_WINDOW = 4.0


def _aligned(step, target):
    return (step * target.conjugate()).real >= .8 * abs(step) * abs(target)


def _stationary(motion):
    return (not motion.coherent and not motion.wrap_repetition
            and motion.response >= .5 and motion.shift_mag < 1)


def _foreground_changed(a, b, motion):
    x, y = round(motion.dx), round(motion.dy)
    registered = np.roll(a, (y, x), axis=(0, 1))
    error = np.abs(registered - b)
    background = error[max(y, 0):96 + min(y, 0), max(x, 0):160 + min(x, 0)]
    center = error[46:66, 68:92]
    return center.mean() > max(6., background.mean() * 1.35)


class WalkExam:
    def __init__(self, collector, *, ack_gap: float = 1.5):
        self.collector = collector
        self.ack_gap = float(ack_gap)
        self.stats = Counter()
        self.seq = -1
        self.discoveries = 0
        self.next_start = float("-inf")
        self.zone = None
        self.previous = None
        self.anchors = deque(maxlen=32)
        self.position = 0j
        self.stagnant = None

    def _finish(self, reason, now):
        self.stats[reason or "interrupted"] += 1
        self.previous = None
        self.collector.observe_move_outcome(
            zone_key=self.zone[0], zone_kind=self.zone[1],
            outcome_observed=bool(reason), reward_reason=reason,
            interrupted=not reason, novelty_discoveries=self.discoveries, mono=now,
        )

    def interrupt(self):
        if self.previous is not None:
            self._finish(None, None)
        self.position = 0j
        self.anchors.clear()
        self.stagnant = None
        self.zone = None

    def _ready(self, zone, now, sampling=False):
        if self.zone != zone:
            self.interrupt()
            self.zone = zone
        if self.previous is not None and now < max(self.sampled, self.last_ack):
            self.stats["clock_reversal"] += 1
            self._finish(None, now)
        elif self.previous is not None and now - self.last_ack > self.ack_gap:
            self.stats["ack_gap"] += 1
            self._finish(None, now)
        if self.previous is not None and now - self.started >= _WINDOW:
            if sampling and now - self.started == _WINDOW and now - self.sampled >= .15:
                return True
            self._timeout(now)
        return self.previous is not None

    def touch_keep(self, zone, now):
        if (self.previous is not None and self.zone == zone
                and now is not None and now >= self.last_ack
                and now - self.last_ack <= self.ack_gap):
            self.last_ack = now

    def _timeout(self, now):
        self.stats["windows_completed"] += 1
        if (not self.moved and self.still >= 4 and len(self.renewals) >= 3
                and self.sampled - self.still_since >= 2
                and now - self.sampled <= .75 and now - self.last_ack <= .75):
            self.stagnant = self.origin
            self._finish("repeated_blocked_stuck", now)
        else:
            self._finish(None, now)

    def ack(self, frame, *, direction: str, zone_key: str, zone_kind: str,
            seq: int, now: float):
        if type(seq) is not int or seq <= self.seq or not self.collector.enabled:
            return
        self.seq = seq
        direction = normalize_pure_move_direction(direction)
        if not direction or not zone_key or zone_kind not in ("field", "combat"):
            self.interrupt()
            return
        if self._ready((zone_key, zone_kind), now):
            self.last_ack = now
            self.target = sum(_VECTORS[k] for k in direction.split("+"))
            return
        if now < self.next_start:
            return
        self.next_start = now + .2
        base = _analyze_frame(frame)
        if not base.reliable:
            return
        if self.stagnant is not None and _shift_tolerant_struct_dist(
            base.struct_fp, self.stagnant
        ) < _REVISIT_STRUCT_THRESHOLD:
            return
        if not self.collector.note_move_action_acked(
            direction=direction, zone_key=zone_key, zone_kind=zone_kind,
            novelty_discoveries=self.discoveries, difficulty="walk_visual_v3", mono=now,
        ):
            return
        self.stagnant = None
        self.started = self.sampled = self.last_ack = now
        self.next_start = now + _WINDOW
        self.previous = base
        self.origin = base.struct_fp
        self.anchors.append((self.position, self.origin))
        self.target = sum(_VECTORS[k] for k in direction.split("+"))
        self.moved = False
        self.renewals = set()
        self.base = base
        self.contiguous = True
        self.still = 0
        self.seen = {crc32(base.roi_gray)}
        self._reset_motion()

    def _reset_motion(self):
        self.streak = 0
        self.delta = self.last_step = 0j

    def observe(self, frame, *, zone_key: str, zone_kind: str, now: float):
        if (self.previous is not None and self.zone == (zone_key, zone_kind)
                and 0 < self.last_ack - now <= .4):
            self.stats["pre_ack_frames"] += 1
            return
        if not self._ready((zone_key, zone_kind), now, sampling=True) or now - self.sampled < .15:
            return
        if now - self.sampled > .75:
            self.contiguous = False
            self.still = 0
            self._reset_motion()
        self.sampled = now
        self.stats["frames_sampled"] += 1
        self._sample(frame, now)
        if self.previous is not None and now - self.started >= _WINDOW:
            self._timeout(now)

    def _sample(self, frame, now):
        curr = _analyze_frame(frame)
        if not curr.reliable:
            self.contiguous = False
            self._reset_motion()
            self.still = 0
            return
        prev, self.previous = self.previous, curr
        key = crc32(curr.roi_gray)
        if key in self.seen:
            self.contiguous = False
            self._reset_motion()
            self.still = 0
            return
        self.seen.add(key)
        if not self.contiguous:
            self.contiguous = True
            return
        a, b = prev.roi_gray, curr.roi_gray
        motion = _measure_coherent_translation(prev, curr)
        if motion.wrap_repetition or abs(float(a.mean() - b.mean())) > 24:
            self._finish(None, now)
            return
        if not motion.coherent:
            self._reset_motion()
            if (_stationary(motion) and now - self.last_ack <= .75
                    and np.abs(a - b).mean() < 4
                    and np.abs(self.base.roi_gray - b).mean() < 4
                    and np.abs(curr.struct_fp - self.origin).mean() < _REVISIT_STRUCT_THRESHOLD
                    and (prev is self.base or _stationary(
                        _measure_coherent_translation(self.base, curr)))):
                if not self.still:
                    self.still_since = now
                    self.renewals.clear()
                self.renewals.add(self.last_ack)
                self.still += 1
            else:
                self.still = 0
            return
        self.still = 0
        self.moved = True
        step = complex(-motion.dx, -motion.dy)
        if not _foreground_changed(a, b, motion):
            self._reset_motion()
            return
        self.position += step
        if not _aligned(step, self.target):
            self._reset_motion()
            return
        if (step * self.last_step.conjugate()).real < 0:
            self._reset_motion()
        self.delta += step
        self.last_step = step
        self.streak += 1
        if self.streak < _FRONTIER_MIN_STREAK or abs(self.delta) < _FRONTIER_MIN_DISP:
            return
        for pos, fp in reversed(self.anchors):
            if (abs(self.position - pos) < _FRONTIER_MIN_DISP
                    or _shift_tolerant_struct_dist(curr.struct_fp, fp) < _NOVELTY_STRUCT_THRESHOLD):
                return
        self.anchors.append((self.position, curr.struct_fp))
        self.discoveries += 1
        self._finish("verified_progress", now)
