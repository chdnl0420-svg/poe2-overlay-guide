import math


class LootReturn:
    def __init__(self):
        self.locations = []
        self.target = None
        self.started = 0.0
        self.scan_until = 0.0
        self.visible_until = self.visible_next = 0.0
        self.visible_count = 0
        self.visible_recent = {}

    def visible_wait(self, frame, forbidden, agent, now, safe):
        """Return candidate count during a fixed controller review window."""
        if not safe or not pickup_allowed(agent):
            self.visible_until = 0.0
            return 0
        if now < self.visible_until:
            return self.visible_count
        if now < self.visible_next:
            return 0
        from .computer import find_labels, label_hint
        import cv2

        self.visible_next = now + .25
        self.visible_recent = {k: end for k, end in self.visible_recent.items() if end > now}
        candidates = []
        for x, y, w, h in find_labels(frame):
            if w <= 4 or h <= 4 or forbidden[y+h//2, x+w//2]:
                continue
            inner = frame[y+2:y+h-2, x+2:x+w-2]
            hint = label_hint(inner)
            if hint.startswith("파랑"):
                continue  # Only the controller can establish the jewel exception.
            # Track the text independently of scrolling screen coordinates.
            small = cv2.resize(inner.max(axis=2), (12, 4), interpolation=cv2.INTER_AREA)
            bits = 0
            for lit in (small > small.mean()).flat:
                bits = (bits << 1) | int(lit)
            candidates.append((hint, w, bits))
        if not any(all(hint != old or abs(w-width) > 5 or (bits ^ prev).bit_count() > 10
                       for old, width, prev in self.visible_recent)
                   for hint, w, bits in candidates):
            return 0
        self.visible_recent.update(dict.fromkeys(candidates, now + 8))
        self.visible_count = len(candidates)
        self.visible_until = now + 1.5
        self.visible_next = now + 2.5  # Guarantee movement time even with unstable labels.
        return self.visible_count

    def _expire(self, now):
        self.locations = [p for p in self.locations if now - p["seen"] < 100]
        if self.target is not None:
            if self.target not in self.locations:
                self.target = None
            elif now - self.started >= 12:
                self.locations.remove(self.target)
                self.target = None

    def remember(self, pos, labels, now):
        if not isinstance(pos, tuple) or len(pos) != 2 or None in pos:
            return
        if not isinstance(labels, list) or not labels:
            return
        self._expire(now)
        centers = [(x + w / 2, y + h / 2) for x, y, w, h in labels]
        for point in self.locations:
            if math.dist(pos, point["pos"]) <= 35:
                point.update(seen=now, centers=centers)
                return
        if len(self.locations) >= 8:
            oldest = min((p for p in self.locations if p is not self.target),
                         key=lambda p: p["seen"])
            self.locations.remove(oldest)
        self.locations.append({"pos": pos, "centers": centers, "seen": now})

    def next_point(self, pos, now):
        self._expire(now)
        if now < self.scan_until or not self.locations:
            return None
        if not isinstance(pos, tuple) or len(pos) != 2 or None in pos:
            return None
        if self.target is None:
            self.target = min(self.locations, key=lambda p: math.dist(pos, p["pos"]))
            self.started = now
        if math.dist(pos, self.target["pos"]) <= 18:
            self.locations.remove(self.target)
            self.target = None
            self.scan_until = now + 1.6
            return None
        return self.target["pos"]


def pickup_allowed(agent):
    enemies = agent.get("detectedMonsters", 0)
    return (
        agent.get("mode") in ("MOVE", "COMBAT")
        and not agent.get("bossPattern")
        and (enemies == 0 or (enemies == 1 and agent.get("lastHpRatio", 0) >= 0.65))
    )
