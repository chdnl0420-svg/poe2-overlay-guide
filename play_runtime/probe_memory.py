import cv2
import numpy as np
from collections import deque
from types import SimpleNamespace


class ProbeMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = None
        self.rejected = deque(maxlen=24)

    @staticmethod
    def _gray(frame):
        return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _aim(box):
        return box.get("aimX", box["x"]), box.get("aimY", box["y"])

    @staticmethod
    def _eligible(box):
        return (
            box.get("kind") in ("motion", "boss_hold")
            and not any(box.get(k) for k in (
                "hp_bar", "hp", "frozen", "damageConfirmed", "markLocked"
            ))
        )

    @staticmethod
    def _near(x, y, box):
        bx, by = ProbeMemory._aim(box)
        return (x - bx) ** 2 + (y - by) ** 2 <= 30 ** 2

    def _expire(self, now):
        while self.rejected and self.rejected[0][0] <= now:
            self.rejected.popleft()

    @staticmethod
    def _match(gray, patch, x, y):
        x, y = round(x), round(y)
        h, w = gray.shape
        left, top = max(0, x - 44), max(0, y - 44)
        roi = gray[top:y + 44, left:x + 44]
        if min(roi.shape) < 44 or patch.std() <= 8:
            return False
        scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        for j, i in zip(*np.where(scores > .85)):
            dx, dy = left + i + 22 - x, top + j + 22 - y
            if dx * dx + dy * dy > 22 ** 2:
                continue
            current = roi[j:j + 44, i:i + 44]
            if current.std() <= 8:
                continue
            diff = cv2.absdiff(current[14:30, 14:30], patch[14:30, 14:30])
            if np.median(diff) < 12:
                return True
        return False

    def begin(self, frame, box, now):
        if self.pending is not None or not self._eligible(box):
            return False
        x, y = self._aim(box)
        ix, iy = round(x), round(y)
        h, w = frame.shape[:2]
        if not (22 <= ix <= w - 22 and 22 <= iy <= h - 22):
            return False
        patch = self._gray(frame[iy - 22:iy + 22, ix - 22:ix + 22]).copy()
        self.pending = SimpleNamespace(
            patch=patch, x=x, y=y,
            trackId=box.get("trackId", -1), deadline=now + .9
        )
        return True

    def update(self, frame, boxes, shift, now, confirmed_id=None):
        self._expire(now)
        p = self.pending
        if p is None:
            return
        p.x += shift[0]
        p.y += shift[1]
        if p.trackId >= 0 and confirmed_id == p.trackId:
            self.pending = None
            return
        for b in boxes:
            same = p.trackId >= 0 and b.get("trackId") == p.trackId
            near = self._near(p.x, p.y, b)
            if (
                near and (b.get("kind") == "hp_bar" or b.get("hp_bar") or b.get("hp"))
                or (same or near) and (
                    b.get("frozen") or b.get("damageConfirmed")
                    or b.get("markLocked") and b.get("fresh", True)
                )
            ):
                self.pending = None
                return
        if now < p.deadline:
            return
        self.pending = None
        if self._match(self._gray(frame), p.patch, p.x, p.y):
            self.rejected.append((now + 120, p.patch))

    def blocks(self, frame, box, now):
        self._expire(now)
        if not self._eligible(box):
            return False
        p = self.pending
        if p is not None and self._near(p.x, p.y, box):
            return True
        if not self.rejected:
            return False
        gray = self._gray(frame)
        x, y = self._aim(box)
        if any(self._match(gray, patch, x, y) for _, patch in self.rejected):
            return True
        x,y=round(x),round(y)
        patch=gray[y-22:y+22,x-22:x+22]
        return patch.shape==(44,44) and similar_rejected(patch,[r[1] for r in self.rejected])


def similar_rejected(patch, refs):
    def features(a):
        b = cv2.GaussianBlur(a.astype(np.float32), (5, 5), 1.2)
        v = cv2.resize(b, (12, 12), interpolation=cv2.INTER_AREA)
        v -= v.mean()
        g = np.stack([cv2.Sobel(b, cv2.CV_32F, x, 1-x) for x in (0, 1)])
        if v.std() < 2 or np.sqrt(np.mean(g*g)) < 4:
            return None
        return v / np.linalg.norm(v), g / np.linalg.norm(g)

    target = features(patch[2:42, 2:42])
    if target is None:
        return False
    for ref in refs:
        sample=patch[2:42,2:42].astype(np.float32)
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(ref.astype(np.float32),sample,cv2.TM_CCOEFF_NORMED))
        if score < .55:
            continue
        tile=ref[y:y+40,x:x+40]
        if np.median(np.abs(sample[12:28,12:28]-tile[12:28,12:28]))>32:
            continue
        f=features(tile)
        if f is not None and np.sum(target[0]*f[0]) >= .80 and np.sum(target[1]*f[1]) >= .80:
            return True
    return False
