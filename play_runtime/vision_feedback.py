"""Passive feedback from guard-approved live frames. No worker access."""
from collections import Counter, deque
import json
import hashlib
import shutil
import queue
import threading
import time
import uuid

import cv2
import numpy as np

_CAP = 256 * 1024**2
_RESERVE = 512 * 1024**2


def right_slot():
    from . import skill_bar
    try:
        text = skill_bar.CONFIG.read_text(encoding="utf-8-sig")
        slots = [n for n, key in skill_bar.bindings(text).items() if key == "RMB"]
        return slots[0] if len(slots) == 1 else None
    except (OSError, ValueError):
        return None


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
        self.continuity = 0
        self.stats = Counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _allowed(self):
        return self.marker.is_file() and self.consent.is_file()

    def _rotate(self):
        if getattr(self, "count", 0):

            marker = self.folder / "closed.tmp"
            with marker.open("x", encoding="ascii") as stream:
                json.dump(self.hashes, stream)
            marker.replace(self.folder / "closed.flag")

        name = uuid.uuid4().hex
        self.folder = self.stage / ("legacy_" + name) if self.legacy else self.stage / name
        self.count = 0
        self.hashes = {}
        self.opened = time.monotonic()

    def offer(self, frame, t, end=None, actions=(), cursor=None, *, boundary=False):
        # demo._crop allocates an independent resized frame on each capture.
        if self.enabled and not self.done.is_set():
            try:
                self.events.put_nowait((self.epoch, self.continuity, frame, t, end, actions, cursor, boundary))
                self.stats["offered"] += 1
            except queue.Full:
                self.stats["queue_full"] += 1
                self.epoch += 1

    def close(self):
        self.done.set()
        self.thread.join(2 if self.legacy else .5)

    def _run(self):
        try:
            self._collect()
            self._rotate()
        except Exception as exc:
            # A partial write must leave the entire batch unclosed.
            self.stats["fatal_" + type(exc).__name__] += 1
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

    def _room(self, size):
        try:
            if shutil.disk_usage(self.stage.parent).free < _RESERVE + size:
                return False
            if getattr(self, "_used", _CAP) + size > _CAP:
                self._used = sum(p.stat().st_size for p in self.stage.glob("*/frames/*.jpg")
                                 if self._transient(p.parent.parent))
            return self._used + size <= _CAP
        except OSError:
            return False

    @staticmethod
    def _transient(folder):
        # Historical closed batches have no ownership hashes and stay archived.
        marker = folder / "closed.flag"
        return not marker.exists() or marker.stat().st_size > 0

    def _collect(self):
        pending = deque(maxlen=8)
        index = segment = length = 0
        last = previous = -1
        generation = started = None
        while True:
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
                epoch, continuity, frame, t, end, actions, cursor, boundary = self.events.get(timeout=.025)
            except queue.Empty:
                if self.done.is_set() and self.events.empty():
                    return
                continue
            if not enabled or epoch != self.epoch or not self._allowed():
                pending.clear()
                continue
            if (epoch, continuity) != generation or not 0 < t - previous <= (1.45 if self.legacy else .6):
                pending.clear()
                segment += 1
            generation, previous = (epoch, continuity), t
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
            except Exception as exc:
                reason = str(exc) if str(exc) in ("unsafe_screen", "geometry", "bindings", "unverified") else type(exc).__name__
                self.stats["prepare_" + reason] += 1
                pending.clear()
                segment += 1
                continue
            # Use capture time for the manifest and acknowledgement for delay.
            delay = .08 if self.legacy and boundary and not actions else .25
            while pending and t - pending[0][1] >= delay:
                start, sent, pixels, keys, point, slot = pending.popleft()
                if t - sent > 1:
                    continue
                if not 0 < start - last <= .5 or length >= 12:
                    segment += 1
                    length = 0
                path = f"frames/frame_{index:08d}.jpg"
                after = f"frames/after_{index:08d}.jpg"
                row = dict(frame=path, after=after, segment=segment, t=start,
                           actions=sorted(keys), cursor=point)
                if "mouse_right" in keys:
                    row["right_slot"] = slot
                line = (json.dumps(row, allow_nan=False) + "\n").encode()
                pre, post = self._jpeg(pixels), self._jpeg(frame)
                size = len(pre) + len(post) + len(line) + 24576
                if not self._room(size):
                    self.stats["disk_limit"] += 1
                    self.enabled = False
                    self.epoch += 1
                    pending.clear()
                    self._rotate()
                    while not self.done.wait(2):
                        if self._room(size):
                            break
                    else:
                        return
                    break
                if epoch != self.epoch or not self._allowed():
                    pending.clear()
                    break
                if not self.count:
                    self.opened = time.monotonic()
                if not self.count:
                    (self.folder / "frames").mkdir(parents=True)
                for name, data in ((path, pre), (after, post)):
                    with (self.folder / name).open("xb") as stream:
                        stream.write(data)
                    self.hashes[name[7:]] = hashlib.sha256(data).hexdigest()
                with (self.folder / "manifest.jsonl").open("ab") as stream:
                    stream.write(line)
                self._used += size
                index += 1
                length += 1
                last = start
                self.count += 1
                self.stats["pairs"] += 1
                if self.count >= self.limit:
                    self._rotate()
            if self.legacy and actions:
                pending.clear()
            if actions and self.enabled:
                slot = right_slot() if "mouse_right" in actions else None
                pending.append((t, end, frame, actions, cursor, slot))
