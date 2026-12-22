class MotionCheck:
    def __init__(self):
        self.reset()

    def reset(self):
        self.deadline = 0
        self.cooldown = 0
        self.stable = 0
        self.last_frame = None
        self.target = None

    def _clear(self):
        self.deadline = 0
        self.stable = 0
        self.last_frame = None
        self.target = None

    def update(self, now, frame_id, *, moving, allowed, shift, boxes, candidates):
        if not allowed or boxes:
            self._clear()
            return False

        if self.deadline > 0:
            if now >= self.deadline:
                self._clear()
                return False

            if frame_id != self.last_frame:
                self.last_frame = frame_id
                self.stable = self.stable + 1 if shift <= 2.5 else 0

                if self.stable >= 2:
                    self._clear()
                    return False

            return True

        if not moving or now < self.cooldown:
            return False

        candidate = max(
            (
                c for c in candidates
                if c.get("kind") == "motion"
                and c.get("state") == "CANDIDATE"
                and c.get("hits", 0) >= 2
                and c.get("misses") == 0
                and c.get("flowMag", 0) >= 1.3
                and not c.get("largeBody", False)
                and c.get("motionFailShots", 0) == 0
            ),
            key=lambda c: c["hits"],
            default=None,
        )

        if candidate is None:
            return False

        self.deadline = now + 0.65
        self.cooldown = now + 3.0
        self.stable = 0
        self.last_frame = frame_id
        self.target = candidate["trackId"]
        return True
