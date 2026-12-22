import numpy as np

from .boss_motion import same_title
from .roll_tracker import track_after_roll


class RollRelock:
    TIMEOUT = 3.0
    PREDICTION_TIMEOUT = 1.5
    MAX_PREDICTIONS = 2

    def __init__(self):
        self.clear()

    def clear(self):
        self._track_id = None
        self._title = None
        self._armed_at = None
        self._clear_view()

    def _clear_view(self):
        self._before = None
        self._anchor = None
        self._patch = None
        self._view_at = None
        self._last_frame = None
        self._last_attempt = None
        self._attempts = 0

    @property
    def waiting(self):
        return self._armed_at is not None

    def arm(self, previous_box, now):
        self.clear()
        if previous_box is None or previous_box.get("dead", False):
            return

        track_id = previous_box.get("trackId")
        title = previous_box.get("bossTitle")

        if previous_box.get("cursorBoss", False):
            if not isinstance(title, np.ndarray) or title.size == 0:
                return
            self._title = title.copy()
        elif track_id is None or track_id <= 0:
            return

        self._track_id = track_id
        self._armed_at = now

    @staticmethod
    def _valid_bgr(image):
        return (
            isinstance(image, np.ndarray)
            and image.ndim == 3
            and image.shape[2] == 3
            and image.dtype == np.uint8
            and image.size > 0
        )

    def remember_view(self, frame, anchor, patch, now):
        if not self.waiting or self._title is None or self._view_at is not None:
            return
        if not 0 <= now - self._armed_at < self.PREDICTION_TIMEOUT:
            return
        if not self._valid_bgr(frame) or frame.shape != (576, 960, 3):
            return
        if patch is not None and not self._valid_bgr(patch):
            return
        try:
            ax, ay = map(float, anchor)
        except (TypeError, ValueError):
            return
        if not (79 <= ax <= 882 and 79 <= ay <= 432):
            return
        self._before = frame.copy()
        self._anchor = (ax, ay)
        self._patch = None if patch is None else patch.copy()
        self._view_at = self._armed_at
        self._last_attempt = now

    def predict(self, frame, bar, now, estimate_shift):
        """Return a hover candidate only. The caller must verify the hover."""
        if self._before is None or self._title is None:
            return None
        if not 0 < now - self._view_at < self.PREDICTION_TIMEOUT:
            return None
        if not bar:
            return None
        if bar[0] != "boss" or bar[1] <= 0 or not same_title(bar, self._title):
            self.clear()
            return None
        if self._attempts >= self.MAX_PREDICTIONS:
            return None
        if now <= self._last_attempt:
            return None
        if not self._valid_bgr(frame) or frame.shape != self._before.shape:
            return None
        if np.array_equal(frame, self._before) or (
            self._last_frame is not None and np.array_equal(frame, self._last_frame)
        ):
            return None

        self._last_attempt = now
        self._last_frame = frame.copy()
        self._attempts += 1
        shift = estimate_shift(self._before, frame)
        if shift is None or len(shift) < 2 or not np.isfinite(shift[:2]).all():
            return None
        center = track_after_roll(
            self._before, frame, self._anchor, shift[:2], self._patch
        )
        if center is None:
            return None

        x, y = map(int, center)
        height, width = frame.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return None
        left, top = max(0, x - 24), max(0, y - 24)
        right, bottom = min(width, x + 24), min(height, y + 24)
        return {
            "kind": "motion", "trackId": -92,
            "x": left, "y": top, "w": right - left, "h": bottom - top,
            "aimX": x, "aimY": y,
            "hits": 2, "misses": 0, "state": "ALIVE_CONFIRMED",
            "attackAllowed": True, "confirmed": True,
            "rollPrediction": True, "rollRelock": True,
            "bossTitle": self._title.copy(),
            "marked": False, "frozen": False,
        }

    def rolled_again(self, bar, now):
        if not self.waiting or not 0 <= now-self._armed_at < self.TIMEOUT:
            self.clear()
            return False
        if self._title is None or not bar:
            return False
        if bar[0] != "boss" or bar[1] <= 0 or not same_title(bar,self._title):
            self.clear()
            return False
        self._clear_view()
        self._armed_at = now
        return True

    def prioritize(self, boxes, bar, now):
        if self._armed_at is None:
            return None

        elapsed = now - self._armed_at
        boss = self._title is not None
        if elapsed < 0 or (elapsed >= self.TIMEOUT and not boss):
            self.clear()
            return None

        if boss:
            if bar is None:
                if elapsed >= self.TIMEOUT:
                    self.clear()
                return None
            if bar[0] != "boss" or bar[1] <= 0 or not same_title(bar, self._title):
                self.clear()
                return None
            self._armed_at = now

        preferred = None
        best_rank = 0

        for box in boxes:
            track_id = box.get("trackId")
            title = box.get("bossTitle")
            has_title = isinstance(title, np.ndarray) and title.size > 0

            if boss:
                if title is not None and (
                    not has_title or not same_title(bar, title)
                ):
                    continue
            elif track_id != self._track_id or track_id is None or track_id <= 0:
                continue

            if box.get("dead", False):
                if not boss or has_title or (
                    self._track_id is not None
                    and self._track_id > 0
                    and track_id == self._track_id
                ):
                    self.clear()
                    return None
                continue

            if (
                box.get("source") == "boss_hold"
                or box.get("kind") == "boss_hold"
                or box.get("boss_hold", False)
                or box.get("misses", 0) != 0
                or not box.get("attackAllowed", True)
                or box.get("aimX") is None
                or box.get("aimY") is None
            ):
                continue

            if not boss:
                rank = 1
            elif box.get("markLocked", False):
                rank = 5
            elif box.get("outlineVerified", False):
                rank = 4
            elif has_title and box.get("rollPrediction", False):
                rank = 3
            elif has_title and box.get("confirmed", False):
                rank = 2
            elif box.get("largeBody", False) and box.get("hits", 0) >= 2:
                rank = 1
            else:
                continue

            if rank > best_rank:
                preferred = box
                best_rank = rank

        if preferred is None:
            return None

        result = preferred.copy()
        result["rollRelock"] = True
        if boss:
            result["bossTitle"] = self._title.copy()
        return result
