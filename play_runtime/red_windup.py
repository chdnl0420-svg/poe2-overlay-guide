import cv2
import numpy as np


from .boss_motion import same_title


def glowing_boss(frame, bar):
    if not isinstance(bar, tuple) or len(bar) < 2 or bar[0] != "boss":
        return None

    try:
        if not float(bar[1]) > 0:
            return None
    except (TypeError, ValueError, OverflowError):
        return None

    if (
        not isinstance(frame, np.ndarray)
        or frame.shape != (576, 960, 3)
        or frame.dtype != np.uint8
    ):
        return None

    x0, y0 = 90, 85
    roi = frame[y0:435, x0:851]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 100, 80), (11, 255, 255)),
        cv2.inRange(hsv, (169, 100, 80), (179, 255, 255)),
    )

    r = roi[:, :, 2]
    g = roi[:, :, 1]
    red[cv2.subtract(r, g) <= 40] = 0

    if cv2.countNonZero(red) < 1700:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)

    if cv2.countNonZero(clean) < 1500:
        return None

    density = cv2.boxFilter(clean,cv2.CV_32F,(76,80),borderType=cv2.BORDER_CONSTANT)
    _,peak,_,(px,py) = cv2.minMaxLoc(density)
    if not 0.25 <= peak/255 <= .86:
        return None
    region = np.s_[max(0,py-75):py+76,max(0,px-80):px+81]
    ys,xs = np.nonzero(clean[region])
    if xs.size < 1850 or np.ptp(xs)<52 or np.ptp(ys)<55:
        return None
    vertical = cv2.morphologyEx(clean[region], cv2.MORPH_OPEN, np.ones((12, 1), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(vertical) < 120:
        return None
    strength = r[region][ys,xs]
    if strength.std()<15 or (strength>=185).sum()<180:
        return None
    return px+x0,py+y0


class RedWindup:
    def __init__(self):
        self.title = None
        self.prev = None
        self.last = -float("inf")
        self.kernel = np.ones((5, 5), np.uint8)

    def update(self, frame, bar, box, now):
        self.cover = None
        self.location = None
        if not bar or bar[0] != "boss" or bar[2] is None:
            self.prev = None
            return None
        if self.title is None or not same_title(bar, self.title):
            self.title, self.prev, self.last = bar[2], None, -float("inf")
        point=glowing_boss(frame,bar)
        if point:
            self.location=point
            x,y=point
            roi=frame[y-40:y+40,x-38:x+38]
            self.cover=round(100*float((cv2.subtract(roi[:,:,2],roi[:,:,1])>40).mean()),2)
            self.prev=None
            if now-self.last>=1.2:
                self.last=now
                return point
            return None
        if not box:
            return None
        locked = box.get("markLocked")
        motion = box.get("kind")
        if motion == "boss_hold" and not locked:
            return None
        if not (locked or box.get("bossTitle") is not None or
                (motion == "motion" and box.get("largeBody"))):
            return None
        if box.get("aimX") is None or box.get("aimY") is None:
            return None
        x, y = int(box["aimX"]), int(box["aimY"])
        h, w = frame.shape[:2]
        if x < 55 or y < 54 or x + 55 > w or y + 54 > h:
            return None
        roi = frame[y-54:y+54, x-55:x+55]
        hue, sat, val = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
        delta = roi[:, :, 2].astype(np.int16) - roi[:, :, 1]
        red = ((hue <= 9) | (hue >= 169)) & (sat >= 130)
        mask = (red & (val >= 120) & (delta >= 55)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        body = mask[18:90, 21:89].copy()
        cover = 100.0 * body.mean()
        self.cover = float(cover)
        ring = (int(mask.sum()) - int(body.sum())) / (mask.size - body.size)
        prev = self.prev
        self.prev = (now, x, y, cover, body)
        if prev is None or now - self.last < 1.2:
            return None
        t, px, py, base, old = prev
        if not 0 < now - t <= .6 or (x-px)**2 + (y-py)**2 > 14**2:
            return None
        if cover < 12 or cover - base < 8 or ring > .12:
            return None
        fresh = body & (1 - old)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fresh, 8)
        for i in range(1, n):
            _, _, bw, bh, area = stats[i]
            if area < 400 or bw < 24 or bh < 22 or bw > 3 * bh:
                continue
            blob = labels == i
            if blob[22:50, 20:48].sum() < 150:
                continue
            if min(blob[:, :34].sum(), blob[:, 34:].sum()) < 100:
                continue
            if blob[:34].sum() < 130:
                continue
            self.last = now
            return x, y
        return None
