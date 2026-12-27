from functools import lru_cache
from pathlib import Path
import math
import re

import cv2
import numpy as np


CONFIG = Path.home() / "Documents/My Games/Path of Exile 2/poe2_production_Config.ini"
MOUSE = {"LMB": "left", "MMB": "middle", "RMB": "right", "X1": "x1", "X2": "x2"}
CENTERS = ((770, 518), (796, 518), (823, 518), (717, 552), (743, 552), (769, 552), (796, 552), (823, 552))
# Recorder HUD geometry in the same 960 x 576 reference coordinates.
RECORDER_CENTERS = ((771, 520), (798, 520), (825, 520),
                    (717, 555), (744, 555), (771, 555), (798, 555), (825, 555))
# Wide/borderless (e.g. 2560x1351 -> 960x576) right-anchored skill bar centers.
WIDE_CENTERS = ((791, 518), (816, 518), (841, 518),
                (742, 552), (767, 552), (791, 552), (816, 552), (841, 552))
INTERVAL = {"retreat": 2., "mark": 6., "buff": 6., "area": 0.9, "deploy": 3., "primary": .06, "channel": 2., "travel": 3.}


def movement_bindings(text):
    values = {}
    section = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
            continue
        key, sep, value = line.partition("=")
        field = section, key.strip()
        if sep and section in ("[GENERAL]", "[WASD_ACTION_KEYS]"):
            values[field] = value.strip() if field not in values else None
    invalid = ("unsupported", {})
    mode = values.get(("[GENERAL]", "user_input_mode"))
    selected = values.get(("[GENERAL]", "last_selected_KBM_input_mode"))
    mouse_modes = ("mouse", "keyboard", "kbm", "click_to_move", "mouse_and_keyboard")
    if mode in mouse_modes and selected in mouse_modes:
        return "mouse", {}
    if mode != "wasd" or selected != "wasd":
        return invalid
    keys = {}
    for direction in ("up", "left", "down", "right"):
        code = values.get(("[WASD_ACTION_KEYS]", "move_" + direction))
        if not code or not re.fullmatch("[0-9]{2}", code) or not 65 <= int(code) <= 90:
            return invalid
        keys[direction] = chr(int(code))
    return ("wasd", keys) if len(set(keys.values())) == 4 else invalid


def valid_key(key):
    return key in MOUSE or bool(re.fullmatch(r"(?:Ctrl\+|Shift\+)?(?:[A-Z0-9]|F(?:[1-9]|1[0-2]))", key))


def dodge_binding(text):
    section="WASD_ACTION_KEYS" if "last_selected_KBM_input_mode=wasd" in text else "ACTION_KEYS"
    active=False
    for line in text.splitlines():
        if line.startswith("["):
            active=line.strip()=="["+section+"]"
        if active and line.startswith("use_dodge_roll="):
            code=line.partition("=")[2].strip()
            if code=="32":
                return "Space"
            if code.isdigit() and 65<=int(code)<=90:
                return chr(int(code))
            return None
    return None


def bindings(text):
    section = "WASD_ACTION_KEYS" if "last_selected_KBM_input_mode=wasd" in text else "ACTION_KEYS"
    keys = {}
    active = False
    for line in text.splitlines():
        if line.startswith("["):
            active = line.strip() == "[" + section + "]"
        if not active:
            continue
        m = re.fullmatch(r"use_bound_skill([1-9]|1[0-3])=(\d+)(?: (\d+))?", line.strip())
        if not m:
            continue
        slot, code, mod = int(m[1]), int(m[2]), int(m[3] or 0)
        key = {1: "LMB", 2: "RMB", 4: "MMB", 5: "X1", 6: "X2"}.get(code)
        if not key:
            if 65 <= code <= 90 or 48 <= code <= 57:
                key = chr(code)
            elif 112 <= code <= 123:
                key = "F" + str(code-111)
            else:
                continue
        if mod not in (0, 1, 2) or (slot >= 9 and mod != 2):
            continue
        key = {0: "", 1: "Shift+", 2: "Ctrl+"}[mod] + key
        if valid_key(key):
            keys[slot] = key
    return keys


@lru_cache(maxsize=1)
def projection():
    return np.random.default_rng(42).standard_normal((12*12*3, 768), dtype=np.float32)


def fingerprints(patches):
    m = np.float32([cv2.resize(p, (12, 12), interpolation=cv2.INTER_AREA) for p in patches])
    m -= m.mean(axis=(1, 2), keepdims=True)
    m = m.reshape(len(patches), -1)
    return np.packbits(np.einsum("ik,kj->ij", m, projection()) > 0, axis=1)


@lru_cache(maxsize=1)
def catalog():
    with np.load(Path(__file__).with_name("skill_features.npz"), allow_pickle=False) as data:
        names = data["name"].tolist()
        meta = dict(zip(names, zip(data["label"].tolist(), data["role"].tolist())))
        return names, meta, data["bits"], data["mean"]


_WEAPON_Q = np.frombuffer(bytes.fromhex(
    "34e3e56421bebc4707c654010c2207eb11ba9110c13489e63b37e6f244be729c"
    "1d2b2ca0fd25566fff441a9102638477d017edc429d5a880083ce278e0847588"
    "d4e122ceece5d9894c2c379c74bb32d52fc49a1e4a275046b2568c5cb8192c1e"
), dtype=np.uint8)


def weapon_q(frame):
    if getattr(frame,"shape",None) != (576,960,3):
        return False
    icon = frame[546:566,733:753]
    return bool(icon.mean()>45 and cv2.norm(fingerprints([icon])[0],_WEAPON_Q,cv2.NORM_HAMMING) <= 65)


def identify(frame, slot):
    h, w = frame.shape[:2]
    position = slot-1 if slot < 9 else slot-6
    bx, by = CENTERS[position]
    scale = h/576
    x, y = round(w-(960-bx)*scale), round(by*scale)
    size = round(22*scale)
    if size < 12 or min(x, y, w-x, h-y) < size//2+3:
        return None
    core = frame[y-size//3:y+size//3, x-size//3:x+size//3]
    wbx, wby = WIDE_CENTERS[position]
    wx, wy = round(w-(960-wbx)*scale), round(wby*scale)
    w_valid = min(wx, wy, w-wx, h-wy) >= size//2+3
    w_core = frame[wy-size//3:wy+size//3, wx-size//3:wx+size//3] if w_valid else None
    if (core.std() < 13 or core.max() < 85) and (
        w_core is None or w_core.std() < 13 or w_core.max() < 85
    ):
        return None
    crops = []
    for n in (size-1, size, size+1):
        left, top = round(x-n/2), round(y-n/2)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                crops.append(frame[top+dy:top+dy+n, left+dx:left+dx+n])
    names, meta, templates, means = catalog()

    def distances(patches):
        return cv2.batchDistance(fingerprints(patches), templates, cv2.CV_32S,
                                 normType=cv2.NORM_HAMMING, K=2)

    registered = ((791, 521), (815, 521), (838, 521), (743, 556),
                  (767, 556), (790, 556), (815, 556), (838, 556))

    def add_center(center, radii):
        bx, by = center
        cx, cy = round(w-(960-bx)*scale), round(by*scale)
        margin = min(cx, cy, w-cx, h-cy)
        for r in sorted({round(radius*scale) for radius in radii}):
            if r <= margin:
                crops.append(frame[cy-r:cy+r, cx-r:cx+r])

    add_center(RECORDER_CENTERS[position], range(9, 14))
    split = len(crops)
    if w_valid:
        for n in sorted({max(12, round(sz*scale)) for sz in (18, 20, 22)}):
            left, top = round(wx-n/2), round(wy-n/2)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    crops.append(frame[top+dy:top+dy+n, left+dx:left+dx+n])
        add_center(registered[position], (9, 10, 11))
    end = len(crops)
    if position not in (0, 3):
        add_center(registered[position-1], (9, 10, 11))
        add_center(WIDE_CENTERS[position-1], (9, 10, 11))
    boundary = len(crops)
    if position not in (2, 7):
        add_center(CENTERS[position+1], (10, 11))
        add_center(RECORDER_CENTERS[position+1], range(9, 14))

    dist, idx = distances(crops)
    adjacent_standard = dist[end:boundary, 0]
    adjacent_wide = dist[boundary:, 0]
    dist, idx = dist[:end], idx[:end]
    i = int(dist[:, 0].argmin())
    best = int(idx[i, 0])
    if dist[i, 0] > 148:
        return None
    adjacent = adjacent_standard if i < split else adjacent_wide
    if adjacent.size and adjacent.min() + 18 <= dist[i, 0]:
        return None
    rival_mask = idx != best
    rival_min = int(dist[rival_mask].min())
    min_gap = 18
    if rival_min - int(dist[i, 0]) < 18:
        rival_flat = int(np.argmin(np.where(rival_mask, dist, 10**9)))
        rival_idx = int(idx.reshape(-1)[rival_flat])
        attack_roles = ("primary", "area", "channel")
        best_role = meta.get(names[best], ("", ""))[1]
        rival_role = meta.get(names[rival_idx], ("", ""))[1]
        if best_role in attack_roles and rival_role in attack_roles:
            min_gap = 10
    if rival_min - int(dist[i, 0]) < min_gap:
        return None
    if crops[i].mean() < means[best]*.73:
        return None
    return names[best]


class SkillBar:
    def __init__(self, config=CONFIG):
        self.config = config
        self.keys = {}
        self.slots = {}
        self.ready = set()
        self.until = {}
        self.input_mode, self.move_keys = "unsupported", {}
        self.stamp = None
        self.dodge_key=None
        self.dodge_mode="unknown"
        self.dodge_interval=2.2
        self.next_dodge_check=0
        self.last_scan = self.last_secondary = -math.inf
        self.follow_up = 0.
        self.meta = catalog()[1]

    def reload_keys(self):
        try:
            stamp = self.config.stat().st_mtime_ns
            if stamp == self.stamp:
                return
            text=self.config.read_text(encoding="utf-8-sig", errors="replace")
            self.input_mode, self.move_keys = movement_bindings(text)
            keys=bindings(text)
            self.dodge_key=dodge_binding(text)
        except OSError:
            self.input_mode, self.move_keys = "unsupported", {}
            stamp, keys = None, {}
            self.dodge_key=None
        self.stamp, self.keys = stamp, keys
        self.ready.clear()
        self.slots.clear()
        self.last_scan = self.last_secondary = -math.inf

    def load_dodge(self,path,now):
        from .state import read
        if now<self.next_dodge_check:
            return
        self.next_dodge_check=now+1
        profile=read(path)
        self.dodge_mode=profile.get("mode","unknown")
        self.dodge_interval=2.2
        if self.dodge_mode=="roll":
            # Input debounce during the roll animation, not a skill cooldown.
            self.dodge_interval=.7
        elif self.dodge_mode=="shadowstep":
            interval=profile.get("interval")
            self.dodge_interval=interval if isinstance(interval,(float,int)) and 4<=interval<=6 else 6.

    def dodge_ready(self,now,last):
        return bool(self.dodge_key) and now-last>=self.dodge_interval

    def scan(self, image, now, secondary=False):
        if not secondary:
            self.reload_keys()
            if now-self.last_scan < .25:
                return
            self.last_scan = now
        else:
            self.last_secondary = now
        for slot, key in self.keys.items():
            if (slot >= 9) != secondary:
                continue
            name = identify(image, slot)
            if name:
                self.slots[key] = name
                self.ready.add(key)
            else:
                self.ready.discard(key)
                self.slots.pop(key, None)

    def confirm(self, image, key):
        self.reload_keys()
        slot = next((n for n,k in self.keys.items() if k == key), None)
        if slot is None or key not in self.ready or identify(image, slot) != self.slots.get(key):
            self.ready.discard(key)
            return False
        return True

    def status(self):
        return {k: {"name": self.meta[n][0], "role": self.meta[n][1], "ready": k in self.ready}
                for k, n in self.slots.items()}

    def role(self, key):
        return self.meta[self.slots[key]][1] if key in self.slots else None

    def travel(self, now):
        return next((k for k,v in self.slots.items() if k in self.ready and self.role(k) == "travel"
                     and now >= self.until.get(v, 0)), None)

    def used(self, key, now):
        name = self.slots[key]
        role = self.meta[name][1]
        self.until[name] = now+INTERVAL[role]
        if role == "buff":
            self.follow_up = now+2
        elif role in ("primary", "area", "channel"):
            self.follow_up = 0.

    def choose(self, now, distance, enemies, hp, mp, established, can_retreat, frozen=False, marked=False, allow_mark=True):
        available = {}
        for key, name in self.slots.items():
            if key in self.ready and now >= self.until.get(name, 0):
                available.setdefault(self.meta[name][1], key)
        if can_retreat and "retreat" in available:
            return available["retreat"]
        primary = available.get("primary")
        area = available.get("area")
        direct = (area if enemies >= 3 else None) or primary or area
        if frozen and not can_retreat and hp >= .38 and mp >= .18:
            if self.follow_up > now and "channel" in available:
                return available["channel"]
            roles = ("buff", "channel") if (marked or not allow_mark) else ("mark", "buff", "channel")
            for role in roles:
                if role in available:
                    return available[role]
            fallback_keys = ("W", "E") if (marked or not allow_mark) else ("Q", "W", "E")
            for key in fallback_keys:
                name = self.slots.get(key)
                if name and key in self.ready and now >= self.until.get(name, 0):
                    role = self.meta.get(name, (None, None))[1]
                    if role in INTERVAL and role not in ("retreat", "travel", "primary"):
                        if (marked or not allow_mark) and role == "mark":
                            continue
                        return key
            return direct
        if not can_retreat and hp >= .40 and mp >= .18:
            if self.follow_up > now and "channel" in available:
                return available["channel"]
            if allow_mark and not marked and "mark" in available:
                return available["mark"]
            duel = enemies == 1 and distance >= .13 and hp >= .76 and mp >= .4
            if "deploy" in available and established and hp >= .55 and mp >= .27 and (distance >= .22 or duel):
                return available["deploy"]
        return direct
