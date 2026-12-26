import math

import cv2
import numpy as np

from .vision_hideout_rl import (
    FIELD_ZONE_KINDS, HUB_ZONE_KINDS, PROTECTED_START_COL,
    detect_depositable_inventory_slots_bgr, detect_stash_inventory_open_bgr,
)
from .vision_portal_rl import DEFAULT_VERIFY_TIMEOUT_SEC, detect_nearby_portal_bgr


def _valid(frame, now):
    return (type(frame) is np.ndarray and frame.shape == (576, 960, 3)
            and frame.dtype == np.uint8 and type(now) in (int, float)
            and 0 <= now < 1e15)


def _personal_title(frame):
    header = frame[41:65, 106:245]
    gold = cv2.inRange(cv2.cvtColor(header, cv2.COLOR_BGR2HSV), (10, 35, 155), (36, 255, 255))
    if gold.mean() < 130:
        return False
    ink = (header[:, :, 2] < 150).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(ink[4:20, 16:-16])
    if not (28 <= w <= 52 and h >= 9 and abs(x + w / 2 - 53) < 8):
        return False
    glyphs = cv2.resize(ink[4+y:4+y+h, 16+x:16+x+w].astype(np.float32), (37, 11), interpolation=cv2.INTER_AREA)
    signature = np.array([[float(c == "#") for c in row] for row in (
        ".##......#........#..#...#######..#..",
        ".#########........#..#.....####...#..",
        ".##......#.....#..#..###..#...##..###",
        ".##......#.....#..#..#....#....#.##..",
        ".##......#.....#..##.#....##..#...#..",
        "..########..######...#......##....#..",
        ".....#...............#.....########..",
        ".....#........##.....#.....#.....##..",
        "###########...##...........#.....##..",
        "..............##....#......#......#..",
        "...............########....########..",
    )], dtype=np.float32)
    return cv2.matchTemplate(glyphs, signature, cv2.TM_CCOEFF_NORMED).item() > .55


def _blocks(frame):
    return cv2.resize(frame, (120, 72), interpolation=cv2.INTER_AREA).astype(np.int16)


def _cell(frame, x, y):
    patch = frame[y-9:y+9, x-8:x+8]
    return np.concatenate((patch.mean((0, 1)), patch.std((0, 1))))


def _stash(frame):
    if not detect_stash_inventory_open_bgr(frame) or not _personal_title(frame):
        return None
    inventory = [_cell(frame, int(600+(c+.5)*307/12), int(273+(r+.5)*161/5))
                 for c in range(12) for r in range(5)]
    stash = [_cell(frame, 50+24*c, int(92+(r+.5)*345/12))
             for c in range(12) for r in range(12)]
    return set(detect_depositable_inventory_slots_bgr(frame)), np.array(inventory + stash)


def _empty(cell):
    return max(cell[:3]) < 40 and max(cell[3:]) < 9


def _portal_scene(frame):
    if detect_stash_inventory_open_bgr(frame):
        return False
    for x in (175, 307, 480, 784):
        hsv = cv2.cvtColor(frame[43:60, x-50:x+50], cv2.COLOR_BGR2HSV)
        if cv2.inRange(hsv, (10, 35, 172), (36, 255, 255)).mean() > 85:
            return False
    return frame[80:430, :190].std() > 5 and frame[80:430, 770:].std() > 5


class AuxEvidence:
    def __init__(self):
        self.reset()

    def reset(self):
        self.action = self.before = self.cells = self.slots = self.candidate = None
        self.slot = self.index = self.started = self.last = None

    def acknowledge(self, action, frame_bgr, *, now_mono, slot=None):
        self.reset()
        if not _valid(frame_bgr, now_mono) or type(action) is not str:
            return {}
        if action == "ctrl_click_stash":
            if (type(slot) not in (tuple, list) or len(slot) != 2
                    or not all(type(v) in (int, float) and 0 < v < 1 for v in slot)):
                return {}
            x, y = slot
            col = int((x*960-600)*12/307)
            row = int((y*576-273)*5/161)
            if not (0 <= col < PROTECTED_START_COL and 0 <= row < 5):
                return {}
            snapshot = _stash(frame_bgr)
            if not snapshot or tuple(slot) not in snapshot[0]:
                return {}
            self.index = col*5+row
            self.slots, self.cells = snapshot
            self.slot = tuple(slot)
        elif action in ("open_portal", "click_activate"):
            if not _portal_scene(frame_bgr) or detect_nearby_portal_bgr(frame_bgr) is not None:
                return {}
        else:
            return {}
        self.action = action
        self.started = self.last = now_mono
        self.before = _blocks(frame_bgr)
        return {}

    def observe(self, frame_bgr, *, now_mono, zone_kind):
        zones = FIELD_ZONE_KINDS if self.action == "open_portal" else HUB_ZONE_KINDS
        if (not self.action or not _valid(frame_bgr, now_mono)
                or type(zone_kind) is not str or zone_kind not in zones
                or now_mono <= self.last or now_mono-self.started >= DEFAULT_VERIFY_TIMEOUT_SEC):
            self.reset()
            return {}
        self.last = now_mono
        current = _blocks(frame_bgr)
        diff = np.abs(current-self.before).max(axis=2)
        if self.action == "ctrl_click_stash":
            result = self._transfer(frame_bgr, diff)
        else:
            result = self._portal(frame_bgr, diff)
        if result is None:
            return {}
        self.reset()
        return result

    def _transfer(self, frame, diff):
        snapshot = _stash(frame)
        if not snapshot:
            return {}
        slots, cells = snapshot
        changed = np.flatnonzero(np.abs(cells-self.cells).max(axis=1) > 12)
        if not len(changed) and slots == self.slots and diff.max() < 15:
            return None
        if (len(changed) != 2 or changed[0] != self.index or changed[1] < 60
                or slots != self.slots - {self.slot}):
            return {}
        dest = changed[1]
        icon = self.cells[self.index]
        if (not _empty(cells[self.index]) or not _empty(self.cells[dest])
                or max(icon[3:]) < 18 or max(abs(icon-cells[dest])) > 12):
            return {}
        for i, left, top, width, height in (
            (self.index, 600, 273, 307/12, 161/5), (dest-60, 38, 92, 24, 345/12)
        ):
            col, row = divmod(i, 5 if left == 600 else 12)
            x, y = left+col*width, top+row*height
            diff[int(y/8):math.ceil((y+height)/8), int(x/8):math.ceil((x+width)/8)] = 0
        if diff.max() > 15 or diff.mean() > 2:
            return {}
        return {"deposited_slot": self.slot}

    def _portal(self, frame, diff):
        if not _portal_scene(frame):
            return {}
        hit = detect_nearby_portal_bgr(frame)
        if hit is None:
            return {} if self.candidate or diff.max() > 20 else None
        if not (.22 <= hit.cx <= .78 and .16 <= hit.cy <= .68
                and .75 <= hit.confidence <= 1 and 500 <= hit.area <= 16000):
            return {}
        x, y = round(hit.cx*120), round(hit.cy*72)
        box = np.s_[y-10:y+11, x-9:x+10]
        if (diff[box] > 30).sum() < 8:
            return {}
        diff[box] = 0
        if diff.mean() > 3 or (diff > 20).sum() > 12:
            return {}
        if self.candidate is None:
            self.candidate = x, y, self.last, hit.area
            return None
        px, py, at, area = self.candidate
        if math.hypot(x-px, y-py) > 2 or self.last-at > 1.5:
            return {}
        if self.last-at < .1 or abs(hit.area-area) < area * .02:
            return None
        return {"new_portal_confirmed": True}
