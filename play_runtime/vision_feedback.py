"""Passive feedback from guard-approved live frames. No worker access."""
from collections import deque
import json
import queue
import threading
import time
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


class Feedback:
    legacy = False
    limit = 32

    def __init__(self, root, bot):
        self.base = root / "vision_feedback"
        self.stage = root / "vision_pending"
        self.marker = root / "vision_auto.enabled"
        self.consent = root / "vision_judge.enabled"
        self.enabled = self._allowed()
        self._rotate()
        self.bot = bot
        self.events = queue.Queue(12)
        self.done = threading.Event()
        self.epoch = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _allowed(self):
        return self.marker.is_file() and self.consent.is_file()

    def _rotate(self):
        if getattr(self, "count", 0):

            (self.folder / "closed.flag").touch()

        name = uuid.uuid4().hex
        self.folder = self.stage / ("legacy_" + name) if self.legacy else self.stage / name
        self.count = 0
        self.opened = time.monotonic()

    def offer(self, frame, t, end=None, actions=(), cursor=None):
        # demo._crop allocates an independent resized frame on each capture.
        if self.enabled and not self.done.is_set():
            try:
                self.events.put_nowait((self.epoch, frame, t, end, actions, cursor))
            except queue.Full:
                self.epoch += 1

    def close(self):
        self.done.set()
        self.thread.join(2 if self.legacy else .5)

    def _run(self):
        try:
            self._collect()
            self._rotate()
        except Exception:
            # A partial write must leave the entire batch unclosed.
            pass
        finally:
            self.done.set()

    def prepare(self, frame, actions, cursor):
        from .demo_recording import _check_screen
        _check_screen(self.bot, frame)
        return frame, actions, cursor

    @staticmethod
    def _jpeg(frame):
        masked = frame.copy()
        masked[240:, :448] = 0
        ok, jpg = cv2.imencode(".jpg", masked, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return jpg.tobytes()

    def _collect(self):
        roots = (self.base, self.stage, self.stage.parent / ".legacy_pending")
        used = sum(p.stat().st_size + 4096 for root in roots for p in root.rglob("*"))
        pending = deque(maxlen=8)
        index = segment = length = 0
        last = previous = -1
        generation = started = None
        while (self.legacy or index < 240) and used < 256 * 1024**2:
            if started is not None:
                time.sleep(max(.02, 9*(time.monotonic()-started)))
                started = None
            enabled = self._allowed()
            if enabled != self.enabled or (self.count and time.monotonic()-self.opened >= 60):
                self.enabled = enabled
                self.epoch += 1
                self._rotate()
                pending.clear()
                segment += 1
            try:
                epoch, frame, t, end, actions, cursor = self.events.get(timeout=.025)
            except queue.Empty:
                if self.done.is_set() and self.events.empty():
                    return
                continue
            if not enabled or epoch != self.epoch or not self._allowed():
                pending.clear()
                continue
            if epoch != generation or not 0 < t - previous <= .6:
                pending.clear()
                segment += 1
            generation, previous = epoch, t
            if not pending and not actions:
                continue
            try:
                if self.legacy:
                    started = time.monotonic()
                frame, actions, cursor = self.prepare(frame, actions, cursor)
                if frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
                    raise ValueError
                if actions and (end is None or not 0 <= end - t <= .45):
                    raise ValueError
            except Exception:
                pending.clear()
                segment += 1
                continue
            # Use capture time for the manifest and acknowledgement for delay.
            while pending and t - pending[0][1] >= .25:
                start, sent, pixels, keys, point = pending.popleft()
                if t - sent > 1:
                    continue
                if not 0 < start - last <= .5 or length >= 12:
                    segment += 1
                    length = 0
                path = f"frames/frame_{index:08d}.jpg"
                after = f"frames/after_{index:08d}.jpg"
                row = dict(frame=path, after=after, segment=segment, t=start,
                           actions=sorted(keys), cursor=point)
                line = (json.dumps(row, allow_nan=False) + "\n").encode()
                pre, post = self._jpeg(pixels), self._jpeg(frame)
                used += len(pre) + len(post) + len(line) + 24576
                if used > 256 * 1024**2 or (not self.legacy and index >= 240):
                    return
                if epoch != self.epoch or not self._allowed():
                    pending.clear()
                    break
                if not self.count:
                    self.opened = time.monotonic()
                (self.folder / "frames").mkdir(parents=True, exist_ok=True)
                (self.folder / path).write_bytes(pre)
                (self.folder / after).write_bytes(post)
                with (self.folder / "manifest.jsonl").open("ab") as stream:
                    stream.write(line)
                index += 1
                length += 1
                last = start
                self.count += 1
                if self.count >= self.limit:
                    self._rotate()
            if self.legacy and actions:
                pending.clear()
            if actions:
                pending.append((t, end, frame, actions, cursor))
