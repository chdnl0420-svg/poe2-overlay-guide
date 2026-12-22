"""Hover proposals only. Caller must verify the cursor before attacking and clear on zone changes."""
import cv2
import numpy as np

from .boss_motion import same_title
from .roll_tracker import appearance_score


def _supported(frame, bar):
    return (isinstance(frame, np.ndarray) and frame.shape == (576, 960, 3)
            and frame.dtype == np.uint8 and isinstance(bar, (tuple, list))
            and len(bar) >= 3 and bar[0] == "boss"
            and isinstance(bar[1], (int, float, np.number)) and bar[1] > 0
            and isinstance(bar[2], np.ndarray) and same_title(bar, bar[2]))


def _half(image):
    return cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def _field(image):
    b, g, r = cv2.split(image.astype(np.int16))
    lines = ((b > 100) & (b-r > 40) & (b-g > 15)) | ((r > 180) & (3*g < r) & (3*b < r))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray, cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8))


def _body_histogram(patch):
    color = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    if cv2.meanStdDev(color)[1][0, 0] < 5:
        return None
    hist = cv2.calcHist([color], [0, 1, 2], None, [8, 16, 16], [0, 256]*3)
    return hist / patch.shape[0] / patch.shape[1]


def _outline_center(frame, valid, samples):
    # Keep single-pixel strokes intact. Only compare small patches at ring centers.
    b, g, r = cv2.split(frame)
    excess = cv2.addWeighted(r, 1, cv2.max(b, g), -1.55, 0)
    red = cv2.inRange(excess, 42, 255) & cv2.inRange(r, 115, 255)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    references = None
    match = None
    for contour in contours:
        left, top, w, h = cv2.boundingRect(contour)
        if not (30 <= w <= 180 and 32 <= h <= 200 and .35 < w/h < 2):
            continue
        i, j = (2*left+w)//4, (2*top+h)//4
        if not valid[j, i]:
            continue
        x, y = 2*i, 2*j
        if cv2.pointPolygonTest(contour, (x, y), True) < 10:
            continue
        ink = cv2.countNonZero(red[top:top+h, left:left+w])
        if not .9*(w+h) <= ink <= min(8*(w+h), .32*w*h):
            continue
        if references is None:
            references = [hist for hist in map(_body_histogram, samples) if hist is not None]
        body = _body_histogram(frame[y-30:y+30, x-30:x+30])
        if body is None or not any(cv2.compareHist(body, ref, cv2.HISTCMP_INTERSECT) >= .76
                                   for ref in references):
            continue
        if match is not None:
            return None
        match = x, y
    return match


class BodySearch:
    def __init__(self):
        self.clear()

    def clear(self):
        self.title = self.anchor = self.previous = None
        self.samples = []
        self.failed = []
        self.offset = np.zeros(2)

    def confirm(self, frame, bar, point, now):
        if not _supported(frame, bar):
            self.clear()
            return
        if not same_title(bar, self.title):
            self.clear()
        x, y = map(round, point)
        if not (70 <= x <= 890 and 80 <= y <= 432) or (x-480)**2 + (y-288)**2 <= 64**2:
            return
        patch = frame[y-30:y+30, x-30:x+30].copy()
        if not self.samples:
            self.title = bar[2].copy()
        if all(cv2.norm(patch, p, cv2.NORM_L1) / patch.size > 12 for p in self.samples):
            self.samples = (self.samples + [patch])[-3:]
        self.anchor = np.array([x, y], float)
        self.previous = _field(_half(frame))
        self.last = now
        self.offset.fill(0)
        self.failed.clear()

    def reject(self, point, now):
        self.failed = self.failed[-7:] + [(np.array(point, float), now + 1.5)]

    def predict(self, frame, bar, shift, now, forbidden):
        if self.title is None:
            return None
        if (not _supported(frame, bar) or not same_title(bar, self.title)
                or np.shape(shift) != (2,) or not np.isfinite(shift).all()
                or np.any(np.abs(shift) > (370, 250))):
            self.clear()
            return None
        self.anchor += shift
        self.offset += shift
        self.failed = [(p + shift, end) for p, end in self.failed if end > now]
        if now - self.last < .12 or (forbidden is not None and np.shape(forbidden) != (576, 960)):
            return None

        image = _half(frame)
        gray, lines = _field(image)
        dx, dy = np.rint(self.offset / 2).astype(int)
        old, old_lines = self.previous
        self.previous, self.last = (gray, lines), now
        self.offset.fill(0)
        yy, xx = np.ogrid[:288, :480]

        def playable(x, y):
            return ((x >= 35) & (x <= 445) & (y >= 40) & (y <= 216)
                    & ((x-240)**2 + (y-144)**2 > 32**2)
                    & ((y > 54) | (abs(x-240) > 60)))

        valid = playable(xx, yy) & playable(xx-dx, yy-dy)
        valid &= (lines | np.roll(old_lines, (dy, dx), (0, 1))) == 0
        if forbidden is not None:
            valid &= forbidden[::2, ::2] == 0
        delta = cv2.absdiff(gray, np.roll(old, (dy, dx), (0, 1)))
        moving = ((delta > 24) & valid).astype(np.float32)
        coverage = cv2.blur(moving, (16, 16))
        texture = cv2.absdiff(gray, cv2.blur(gray, (5, 5)))
        distance = np.hypot(xx-self.anchor[0]/2, yy-self.anchor[1]/2)
        for (x, y), _ in self.failed:
            valid &= (xx-x/2)**2 + (yy-y/2)**2 > 27**2
        ok = valid & (distance < 112) & (coverage > .19)
        ok &= cv2.blur(moving, (7, 7)) > .18
        ok &= coverage > cv2.blur(moving, (60, 60)) * 1.35
        ok &= cv2.blur(((texture > 5) & valid).astype(np.float32), (14, 14)) > .16
        peak = 0
        if ok.any():
            appearance = np.maximum.reduce([appearance_score(image, _half(p)) for p in self.samples])
            score = appearance**4 * np.minimum(coverage, .65) * np.exp(-distance/150)
            score[~ok | (appearance < .53)] = 0
            _, peak, _, (i, j) = cv2.minMaxLoc(score)
        if peak:
            if np.any((score >= .88*peak) & ((xx-i)**2 + (yy-j)**2 > 36**2)):
                return None
            x, y = 2*i, 2*j
        else:
            center = _outline_center(frame, valid, self.samples)
            if center is None:
                return None
            x, y = center
        return dict(kind="motion", trackId=-95, x=x-30, y=y-30, w=60, h=60,
                    aimX=x, aimY=y, confirmed=bool(peak), hits=2 if peak else 0,
                    attackAllowed=bool(peak), misses=0,
                    state="ALIVE_CONFIRMED" if peak else "CANDIDATE", bossTitle=self.title.copy(),
                    bodySearch=True, frozen=False, marked=False)
