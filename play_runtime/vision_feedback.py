"""Passive feedback from guard-approved live frames. No worker access."""
from collections import deque
import json
import queue
import threading
import uuid

import cv2
import numpy as np


def executed(action, params, bindings):
    if action == "walk_pulse":
        return ["move_" + d for d in params["direction"].split("+")]
    if action == "press_key":
        key = params["keys"]
        return [bindings[32 if key == "Space" else ord(key)]]
    if action == "click" and params["button"] == "right":
        return ["mouse_right"]
    return []


def _bar(frame):
    # Require one anchored, solid HUD bar and a distinctive stable name above it.
    hsv = cv2.cvtColor(frame[:81, 269:691], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 110, 45), (10, 255, 255))
    red |= cv2.inRange(hsv, (166, 110, 45), (180, 255, 255))
    stats = cv2.connectedComponentsWithStats(red)[2][1:]
    bars = [(x, y, w, h) for x, y, w, h, area in stats
            if y >= 17 and w >= 77 and 3 <= h <= 23 and area >= .8*w*h]
    if not bars:
        return None
    if len(bars) != 1:
        raise ValueError("ambiguous bars")
    x, y, w, h = bars[0]
    name = hsv[y-17:y-1, 90:332, 2] > 175
    if not 50 <= name.sum() <= 1100 or x >= 200:
        raise ValueError("unknown target")
    return (x, y, h), name, int(w)


def _same(a, b):
    if a is None or b is None:
        return a is b
    return (a[0] == b[0] and np.count_nonzero(a[1] ^ b[1]) <= .05*a[1].sum()
            and b[2] <= a[2] + 2)


class Feedback:
    def __init__(self, root, bot):
        self.base = root / "vision_feedback"
        self.folder = self.base / uuid.uuid4().hex
        self.bot = bot
        self.events = queue.Queue(12)
        self.done = threading.Event()
        self.epoch = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def offer(self, frame, t, end=None, actions=(), cursor=None):
        # demo._crop allocates an independent resized frame on each capture.
        if not self.done.is_set():
            try:
                self.events.put_nowait((self.epoch, frame, t, end, actions, cursor))
            except queue.Full:
                self.epoch += 1

    def close(self):
        self.done.set()
        self.thread.join(.5)

    def _run(self):
        try:
            self._collect()
        except Exception:
            # Disk/measurement failures must never interfere with play.
            pass
        finally:
            self.done.set()

    def _collect(self):
        used = sum(p.stat().st_size + 4096 for p in self.base.rglob("*"))
        pending = deque(maxlen=8)
        index = segment = length = 0
        last = previous = -1
        generation = None
        while index < 240 and used < 256 * 1024**2:
            try:
                epoch, frame, t, end, actions, cursor = self.events.get(timeout=.025)
            except queue.Empty:
                if self.done.is_set() and self.events.empty():
                    return
                continue
            if epoch != generation or t <= previous:
                pending.clear()
            generation, previous = epoch, t
            try:
                hp = float(self.bot.estimate_hp_mp_ratio_bgr(frame)[0])
                if not .02 < hp <= 1:
                    raise ValueError
                bar = _bar(frame)
            except Exception:
                pending.clear()
                continue
            if pending and not _same(pending[-1][3], bar):
                pending.clear()
            while pending and t - pending[0][1] >= .25:
                start, sent, old_hp, target, pixels, keys, point = pending.popleft()
                if t - sent > 1 or not _same(target, bar):
                    continue
                loss = max(0., old_hp - hp)
                damage = 0.
                if target and any(k == "mouse_right" or k.startswith("skill_") for k in keys):
                    damage = max(0, target[2] - bar[2]) / 422
                reward = damage - loss
                if abs(reward) < .025:
                    continue
                if start - last > .5 or length >= 12:
                    segment += 1
                    length = 0
                path = f"frames/frame_{index:08d}.jpg"
                row = dict(frame=path, segment=segment, t=start, actions=sorted(keys),
                           cursor=point, reward=reward)
                line = (json.dumps(row, allow_nan=False) + "\n").encode()
                masked = pixels.copy()
                masked[245:, :435] = 0
                ok, jpg = cv2.imencode(".jpg", masked, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    continue
                used += jpg.nbytes + len(line) + 16384
                if used > 256 * 1024**2 or index >= 240:
                    return
                (self.folder / "frames").mkdir(parents=True, exist_ok=True)
                (self.folder / path).write_bytes(jpg.tobytes())
                with (self.folder / "manifest.jsonl").open("ab") as stream:
                    stream.write(line)
                index += 1
                length += 1
                last = start
            if actions and end is not None and 0 <= end - t <= .45:
                pending.append((t, end, hp, bar, frame, actions, cursor))
