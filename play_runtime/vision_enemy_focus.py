import cv2
import numpy as np

from .vision_score_scene import _glyph


_FROZEN_ICON = _glyph(15, "30 678 1678 1e7e 1ef6 1ef6 1ee6 1ce6 1ce0 18f8 1cfc 1cf8 ce0 1fc0 f00")
_BRACCUS_TITLE = _glyph(34, "c0 200242820 2002469e3 200248820 238000880 200000800 200000000") > 0


def _braccus_body(frame, name):
    if name.shape != (15, 126):
        return None
    matched = np.count_nonzero(name[5:12, 47:81] & _BRACCUS_TITLE)
    if 2 * matched < .84 * (np.count_nonzero(name) + _BRACCUS_TITLE.sum()):
        return None
    world = frame[76:471, 100:790]
    hsv = cv2.cvtColor(world, cv2.COLOR_BGR2HSV)
    cloth = cv2.inRange(hsv, (137, 55, 60), (171, 255, 255))
    trim = cv2.inRange(hsv, (11, 70, 100), (35, 255, 255))
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(cloth)
    candidates, fragments = [], []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (12 <= w <= 75 and 10 <= h <= 96 and 78 <= area <= 2450 and .23*w*h < area < .92*w*h):
            continue
        if x < 7 or y < 7 or x+w+7 > world.shape[1] or y+h+7 > world.shape[0]:
            continue
        cx, cy = centers[label]
        point = complex(100+cx, 76+cy)
        if abs(complex((point.real-480)/44, (point.imag-221)/48)) < 1:
            continue
        box = np.s_[y-7:y+h+7, x-7:x+w+7]
        shape = (labels[box] == label).astype(np.uint8)
        rim = cv2.dilate(shape, np.ones((15, 15), np.uint8)) > shape
        gold = np.count_nonzero(trim[box][rim])
        if (15 <= w <= 74 and 17 <= h <= 86 and area >= 195 and area > .32*w*h and gold >= 12):
            candidates.append(point)
            if len(candidates) > 1:
                return None
        elif gold >= 8:
            fragments.append(point)
    if candidates:
        return candidates[0]
    return fragments[0] if len(fragments) == 1 else None


def _rare_name(frame):
    title = cv2.cvtColor(frame[15:24, 424:536], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(title, (14, 66, 87), (30, 219, 255))
    ys, xs = np.nonzero(gold)
    return (len(xs) >= 22 and len(np.unique(ys)) >= 4 and len(np.unique(xs)) >= 12
            and xs.min() < 54 and xs.max() > 57)


def _frozen_icon(frame):
    hud = frame[29:112, 409:557].astype(np.int16)
    blue, green, red = hud.transpose(2, 0, 1)
    ice = ((blue > 115) & (green > 95) & (blue > red + 42)).astype(np.uint8) * 255
    scores = cv2.matchTemplate(ice[:-8], _FROZEN_ICON, cv2.TM_CCOEFF_NORMED)
    for y, x in zip(*np.where(scores > .72)):
        number = hud[y+16:y+23, x:x+15]
        light = (number.min(axis=2) > 91) & (np.ptp(number, axis=2) < 40)
        ys, xs = np.nonzero(light)
        if (4 <= len(xs) <= 20 and xs.min() >= 4 and xs.max() <= 10
                and np.ptp(xs) <= 4 and np.ptp(ys) >= 3):
            return True
    return False


class EnemyFocus:
    def __init__(self):
        self.bar = None
        self.header = None
        self.until = 0.
        self.last_seen = None
        self.was_rare = False
        self.boss_point = None
        self.boss_frozen = False
        self._boss_body = self._boss_world = self._ice_header = None
        self._boss_motion_until = 0.

    def observe(self, frame, bars, cursor, shift, now, header):
        boss = rare = frozen = False
        if header is not None:
            (x, y, height), _, width = header
            boss = 0 <= x < 80 and 8 <= y < 17 and 10 <= height <= 20 and width >= 20
            rare = not boss and _rare_name(frame)
            frozen = _frozen_icon(frame)
        signals = ("boss_visible",) if boss else ()
        fresh = self.last_seen is not None and 0 < now-self.last_seen <= .75
        self.boss_frozen = bool(boss and frozen and fresh and self._ice_header is not None
                                and self._ice_header.shape == header[1].shape
                                and np.count_nonzero(self._ice_header != header[1]) < max(6, header[1].sum()*.18))
        self._ice_header = header[1].copy() if boss and frozen else None
        if self.boss_frozen:
            signals += ("boss_frozen",)
        recently_tracked = self.boss_point is not None and now <= self._boss_motion_until
        self.boss_point = None
        body = _braccus_body(frame, header[1]) if boss else None
        world = None
        if body is not None:
            gray = cv2.cvtColor(frame[76:471, 100:790], cv2.COLOR_BGR2GRAY)
            world = cv2.resize(gray, (173, 99), interpolation=cv2.INTER_AREA)
            if fresh and self._boss_body is not None:
                movement = abs(body-self._boss_body+shift)
                matrix = np.float32([[1, 0, -shift.real/4], [0, 1, -shift.imag/4]])
                aligned = cv2.warpAffine(self._boss_world, matrix, (173, 99))
                texture = cv2.absdiff(world[8:-8, 8:-8], world[8:-8, 7:-9]) > 9
                error = cv2.absdiff(world, aligned)[8:-8, 8:-8][texture]
                if ((2 < movement < 58 or (movement <= 2 and recently_tracked))
                        and error.size >= 200 and np.count_nonzero(error < 12) > .60 * error.size):
                    self.boss_point = (round(body.real), round(body.imag))
                    if movement > 2:
                        self._boss_motion_until = now + .65
        self._boss_body, self._boss_world = body, world
        bars = tuple(bar for bar in bars if bar[2] > 0)
        selected = None
        if rare or frozen:
            if cursor is None:
                if len(bars) == 1:
                    selected = bars[0]
            else:
                close = [bar for bar in bars if abs(cursor[0]-bar[0]) < 14 and 8 <= cursor[1]-bar[1] <= 42]
                if len(close) == 1:
                    selected = close[0]
        if selected is not None:
            self.until = now + .65
            self.header = header[0], header[1].copy()
        elif self.bar is not None and self.last_seen < now <= self.until:
            same_header = (header is not None and self.header[0] == header[0]
                           and self.header[1].shape == header[1].shape
                           and np.count_nonzero(self.header[1] != header[1]) < max(6, header[1].sum() * .18))
            if (header is None and self.was_rare) or (same_header and cursor is None and (rare or frozen)):
                expected = complex(*self.bar[:2]) - shift
                nearby = [bar for bar in bars if abs(complex(*bar[:2]) - expected) <= 15]
                if len(nearby) == 1 and nearby[0][2] <= self.bar[2] + 3:
                    selected = nearby[0]
                    rare = rare or header is None
        self.bar = selected
        self.was_rare = selected is not None and rare
        self.last_seen = now
        if selected is not None:
            if rare:
                signals += ("rare_focus",)
            if frozen:
                signals += ("frozen_focus",)
        return selected, signals
