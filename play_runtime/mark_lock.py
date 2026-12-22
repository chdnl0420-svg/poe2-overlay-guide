import cv2
import numpy as np
import math
from .boss_motion import same_title


class MarkLock:
    def __init__(self):
        self.reset()

    def reset(self):
        self.title = self.pre = self.point = self.last_frame = None
        self.dx = self.dy = self.hits = 0
        self.locked = False

    @staticmethod
    def _mask(frame):
        b, g, r = cv2.split(frame[:, :, :3].astype(np.int16))
        hsv = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, (42, 110, 140), (78, 255, 255)) & (
            ((g - r >= 28) & (g - b >= 35)).astype(np.uint8) * 255)

    def begin(self, frame, bar, box, now):
        self.reset()
        if not bar or bar[0] != "boss" or bar[2] is None or not box:
            return
        self.pre, self.title = self._mask(frame), bar[2].copy()
        self.ax, self.ay = box["aimX"], box["aimY"]
        self.track = box.get("trackId")
        self.w, self.h = box["w"], box["h"]
        self.rx, self.ry = box["x"] - self.ax, box["y"] - self.ay
        self.start = self.seen = now

    def _find(self, mask, cx, cy, sx, sy):
        H, W = mask.shape
        x, y = max(0, round(cx - sx - 16)), max(0, round(cy - sy - 16))
        roi = mask[y:min(H, round(cy + sy + 17)), x:min(W, round(cx + sx + 17))]
        if not roi.size:
            return []
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(roi, np.ones((3, 3), np.uint8)), connectivity=8)
        found = []
        for i, (l, t, w, h, area) in enumerate(stats[1:], 1):
            if not (6 <= w <= 36 and 6 <= h <= 36 and .5 <= w / h <= 2):
                continue
            yy, xx = np.where((labels[t:t+h, l:l+w] == i) & (roi[t:t+h, l:l+w] > 0))
            if not 12 <= len(xx) <= 320 or not .09 <= len(xx) / (w * h) <= .68:
                continue
            xx, yy = xx + x + l, yy + y + t
            px, py = round(float(xx.mean())), round(float(yy.mean()))
            if abs(px - cx) > sx or abs(py - cy) > sy:
                continue
            ox, oy = xx - round(self.dx), yy - round(self.dy)
            if ox.min() < 0 or oy.min() < 0 or ox.max() >= W or oy.max() >= H:
                continue
            if np.count_nonzero(self.pre[oy, ox]) >= len(xx) * .35:
                continue
            found.append((px, py))
        return found

    def update(self, frame, bar, shift, now, forbidden, boxes):
        if self.title is None:
            return None
        if (not bar or bar[0] != "boss" or bar[2] is None or not same_title(bar,self.title)
                or now - self.start >= 8 or frame.shape[:2] != self.pre.shape
                or now - self.seen > (.42 if self.locked else 1.5)):
            return self.reset()
        sx, sy = shift if shift is not None else (0, 0)
        self.dx += sx
        self.dy += sy
        self.ax += sx
        self.ay += sy
        if self.point is not None:
            self.point = (self.point[0] + sx, self.point[1] + sy)
        H, W = frame.shape[:2]
        def safe(x, y):
            return (0 <= x < W and 0 <= y < H and
                    not forbidden[int(y),int(x)])
        mask = self._mask(frame)
        region = (*self.point, 65, 65) if self.point else (self.ax, self.ay - 60, 50, 70)
        points = [p for p in self._find(mask, *region) if safe(*p)]
        if len(points) != 1:
            if not self.locked:
                self.point, self.hits = None, 0
            return None
        p = points[0]
        if self.point and math.dist(p, self.point) > (65 if self.locked else 22):
            return None
        torso = next((b for b in boxes if self.track is not None and
                      b.get("trackId") == self.track and not b.get("misses", 0)), None)
        ax, ay = self.ax, self.ay
        if self.point:
            ax, ay = p[0] + self.offset[0], p[1] + self.offset[1]
        if torso and math.dist((torso["aimX"], torso["aimY"]), (ax, ay)) <= 50:
            ax, ay = torso["aimX"], torso["aimY"]
        if not safe(ax, ay) or abs(p[0] - ax) > 50 or not -130 <= p[1] - ay <= 10:
            return None
        if not self.locked and any(b.get("kind") == "hp_bar" and b is not torso and
                math.dist(p, (b["aimX"], b["aimY"])) < math.dist(p, (ax, ay)) for b in boxes):
            return None
        if self.last_frame == now:
            return None
        self.last_frame = now
        self.point, self.offset = p, (ax - p[0], ay - p[1])
        self.ax, self.ay, self.seen = ax, ay, now
        self.hits += 1
        self.locked = self.hits >= 2
        if self.locked:
            return dict(x=round(ax+self.rx), y=round(ay+self.ry), w=self.w, h=self.h,
                        aimX=round(ax), aimY=round(ay), markPoint=p, kind="motion",
                        bossTitle=self.title.copy(), confirmed=True, marked=True, markLocked=True,
                        attackAllowed=True, hits=self.hits, trackId=self.track, misses=0,
                        state="ALIVE_CONFIRMED")

    def verify(self, frame, bar, box):
        return bool(self.locked and bar and bar[0]=="boss" and bar[2] is not None and box and box.get("markPoint")
                    and frame.shape[:2] == self.pre.shape and same_title(bar,self.title)
                    and len(self._find(self._mask(frame), *box["markPoint"], 12, 12)) == 1)
