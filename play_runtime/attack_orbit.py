import math


def preview_only(observed, pending):
    return bool(pending and observed and observed.kind in ("ground", "circle", "cone", "line", "slam")
                and math.dist(observed.center, pending.center) <= 85
                and (observed.eta is None or observed.eta > .15 or
                     (getattr(pending, "red_glow", False) and observed.forecast is None)))


def timed_danger(clock, now, zone, bar, cue, shift, source_time, observed):
    due = clock.tick(now, zone, bar, cue=cue, shift=shift, source_time=source_time)
    if due is not None:
        return due
    return None if preview_only(observed, clock.pending) else observed


class AttackOrbit:
    def __init__(self):
        self.reset()

    def reset(self):
        self.side = 1
        self.start = None
        self.anchor = None
        self.seen = None

    def observe(self, point, shift, now):
        if point is not None:
            self.anchor, self.seen = point, now
        elif self.anchor is not None:
            if shift is None or not 0 <= now-self.seen <= .45:
                self.anchor = None
            else:
                self.anchor = tuple(a+b for a, b in zip(self.anchor, shift))
        return self.anchor

    def step(self, center, anchor, height, clear):
        if anchor is None or math.dist(center, anchor) < 1:
            return None
        x, y = anchor
        angle = math.atan2(center[1]-y, center[0]-x)
        if self.start is None:
            self.start = angle
        # Approach along a chord. Shorten the last chord to visit the rear
        # of the initial facing before continuing around the other flank.
        radius = min(.22*height, max(.16*height, math.dist(center, anchor)))
        for side in (self.side, -self.side):
            remaining = ((self.start+math.pi-angle)*side) % math.tau
            for arc in (.85, .57, 1.1):
                turn = min(arc, remaining) if remaining > .34 else arc
                target = angle + side*turn
                dx = x + radius*math.cos(target) - center[0]
                dy = y + radius*math.sin(target) - center[1]
                scale = min(1., height*.21/max(1., math.hypot(dx, dy)))
                point = round(center[0]+dx*scale), round(center[1]+dy*scale)
                if clear(point):
                    self.side = side
                    return point
        return None
