"""Passive feedback from guard-approved live frames. No worker access."""
from collections import Counter, deque
import hashlib
import json
import math
import queue
import re
import shutil
import threading
import time
import uuid

import cv2
import numpy as np

_CAP = 256 * 1024**2
_RESERVE = 512 * 1024**2
_OPPORTUNITIES = ("idle_attack", "idle_evade", "idle_move")
_ACTION = re.compile(r"move|attack|dodge|move_(up|down|left|right)|mouse_(left|middle|right|x1|x2)|skill_[0-9]{1,2}")


def right_slot():
    from . import skill_bar
    try:
        text = skill_bar.CONFIG.read_text(encoding="utf-8-sig")
        slots = [n for n, key in skill_bar.bindings(text).items() if key == "RMB"]
        return slots[0] if len(slots) == 1 else None
    except (OSError, ValueError):
        return None


_HOLD_DIRECTIONS = frozenset({"up", "down", "left", "right"})


def _hold_labels(params, bindings):
    if not isinstance(params, dict):
        return []
    labels = []
    direction = params.get("direction", "")
    if isinstance(direction, str) and direction:
        parts = direction.split("+")
        if (
            len(set(parts)) == len(parts)
            and set(parts) <= _HOLD_DIRECTIONS
            and not ({"up", "down"} <= set(parts))
            and not ({"left", "right"} <= set(parts))
        ):
            for part in parts:
                labels.append("move_" + part)
    attack = params.get("attack", "")
    if attack == "right":
        labels.append("mouse_right")
    elif isinstance(attack, str) and attack.startswith("channel:") and len(attack) == 9:
        ch = attack[8]
        if ("A" <= ch <= "Z" and ch not in "WASDXIC") or ("0" <= ch <= "9"):
            if isinstance(bindings, dict):
                label = bindings.get(ord(ch))
                if isinstance(label, str) and _ACTION.fullmatch(label):
                    labels.append(label)
    return labels


def _is_hold_keep(params, labels, result, previous, keep):
    if keep is True:
        return True
    if isinstance(params, dict) and params.get("keep") is True:
        return True
    if isinstance(result, dict):
        if result.get("ok") is False:
            return True
        if result.get("keep") is True or result.get("changed") is False or result.get("unchanged") is True:
            return True
    if previous is None:
        return False
    if isinstance(previous, dict):
        return (
            previous.get("direction", "") == params.get("direction", "")
            and previous.get("attack", "") == params.get("attack", "")
        )
    if isinstance(previous, tuple) and len(previous) == 2 and all(isinstance(x, str) for x in previous):
        if not any(x and _ACTION.fullmatch(x) for x in previous):
            return previous == (params.get("direction", ""), params.get("attack", ""))
    if isinstance(previous, (set, frozenset, list, tuple)):
        return set(labels) == set(previous)
    return False


def executed(action, params, bindings, *, result=None, previous=None, keep=False):
    if action == "walk_pulse":
        return ["move_" + d for d in params["direction"].split("+")]
    if action == "press_key":
        key = params["keys"]
        return [bindings[32 if key == "Space" else ord(key)]]
    if action == "click" and params["button"] == "right":
        return ["mouse_right"]
    if action == "vision_release":
        return []
    if action == "vision_hold":
        if not isinstance(params, dict):
            return []
        labels = _hold_labels(params, bindings)
        if _is_hold_keep(params, labels, result, previous, keep):
            return []
        return labels
    return []


class Feedback:
    legacy = False
    limit = 32
    opportunity_budget = 16
    opportunity_cooldown = 2.0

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
        self._opp_lock = threading.Lock()
        self._opp_used = 0
        self._opp_last = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _allowed(self):
        return self.marker.is_file()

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
                self.events.put_nowait((self.epoch, self.continuity, frame, t, end, actions, cursor, boundary, None))
                self.stats["offered"] += 1
            except queue.Full:
                self.stats["queue_full"] += 1
                self.epoch += 1

    def offer_opportunity(self, frame, t, kind):
        if self.legacy or not self.enabled or self.done.is_set() or not self._allowed():
            return False
        if (type(kind) is not str or kind not in _OPPORTUNITIES
                or type(t) not in (int, float) or not math.isfinite(t) or t < 0
                or not isinstance(frame, np.ndarray)
                or frame.shape != (576, 960, 3) or frame.dtype != np.uint8):
            self.stats["opportunity_rejected"] += 1
            return False
        with self._opp_lock:
            if self._opp_used >= self.opportunity_budget:
                self.stats["opportunity_budget"] += 1
                return False
            if self._opp_last is not None and not (t - self._opp_last >= self.opportunity_cooldown):
                self.stats["opportunity_throttled"] += 1
                return False
            if self.events.qsize() >= max(1, self.events.maxsize - 2):
                self.stats["opportunity_queue_full"] += 1
                return False
            try:
                self.events.put_nowait((self.epoch, self.continuity, frame.copy(), t, None, (), None, False, kind))
            except queue.Full:
                self.stats["opportunity_queue_full"] += 1
                return False
            self._opp_used += 1
            self._opp_last = t
            self.stats["offered"] += 1
            self.stats["opportunity_offered"] += 1
            return True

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
                epoch, continuity, frame, t, end, actions, cursor, boundary, opportunity = self.events.get(timeout=.025)
            except queue.Empty:
                if self.done.is_set() and self.events.empty():
                    return
                continue
            if not enabled or epoch != self.epoch or not self._allowed():
                pending.clear()
                continue
            gap = t - previous
            max_gap = 1.45 if self.legacy else .6
            continuous = ((epoch, continuity) == generation and
                          ((0 <= gap <= max_gap) if opportunity is not None else (0 < gap <= max_gap)))
            if not continuous:
                pending.clear()
                segment += 1
            generation, previous = (epoch, continuity), t
            if not pending and not actions and opportunity is None:
                continue
            try:
                if self.legacy:
                    started = time.monotonic()
                frame, actions, cursor = self.prepare(frame, actions, cursor)
                if frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
                    raise ValueError
                if opportunity is not None:
                    if (type(opportunity) is not str or opportunity not in _OPPORTUNITIES
                            or actions or cursor is not None or end is not None):
                        raise ValueError
                elif actions:
                    if (end is None or not 0 <= end - t <= .45
                            or not isinstance(actions, (list, tuple))
                            or not all(isinstance(k, str) and _ACTION.fullmatch(k) for k in actions)):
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
                start, sent, pixels, keys, point, slot, opp = pending.popleft()
                if t - sent > 1:
                    continue
                if not 0 < start - last <= .5 or length >= 12:
                    segment += 1
                    length = 0
                path = f"frames/frame_{index:08d}.jpg"
                after = f"frames/after_{index:08d}.jpg"
                if opp is not None:
                    row = dict(frame=path, after=after, segment=segment, t=start,
                               actions=[], cursor=None, opportunity=opp)
                else:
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
                if opp is not None:
                    self.stats["opportunity_pairs"] += 1
                if self.count >= self.limit:
                    self._rotate()
            if self.legacy and actions:
                pending.clear()
            if actions and self.enabled:
                if pending:
                    pending = deque((item for item in pending if item[6] is None), maxlen=8)
                slot = right_slot() if "mouse_right" in actions else None
                pending.append((t, end, frame, actions, cursor, slot, None))
            elif opportunity is not None and self.enabled:
                if not any(item[6] is None for item in pending):
                    pending.append((t, t, frame, (), None, None, opportunity))
