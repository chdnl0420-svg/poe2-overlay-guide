from collections import deque
from contextlib import ExitStack
import threading
import time

from .state import log_event


class FieldScan:
    def __init__(self, capture, detect, motion, stopped, clock=time.monotonic, *,
                 native=None, cache=None, validate=None):
        self.native = native
        self.cache = cache
        self._preview = ExitStack()
        self._pin = None
        self.validate = validate
        self._continuous = native is not None
        self.capture = capture
        self.detect = detect
        self.motion = motion
        self.stopped = stopped
        self.clock = clock
        self._cv = threading.Condition()
        self._thread = None
        self._analysis_thread = None
        self._pending = None
        self._generation = 0
        self._dropped = 0
        self._capture_start = float("-inf")
        self._last_capture = None
        self._closed = False
        self._demand = float("-inf")
        self._latest = None
        self._captured = None
        self._recent = deque(maxlen=20)

    def _done(self):
        return self._closed or self.stopped()

    def recent_combat(self, since, until):
        with self._cv:
            return tuple(
                (ts, frame)
                for ts, frame in self._recent
                if since <= ts <= until
            )


    def attack_frame(self, previous_id):
        with self._cv:
            if self._captured is None or self._done():
                return None
            stamp, (shot, img, hsv, reason) = self._captured
            if self.clock() - stamp > 0.12 or shot["frameId"] <= previous_id:
                return None
            return dict(shot), img, hsv, reason


    def next_attack_frame(self, previous_id, timeout=.055, *, after=None):
        deadline = time.monotonic() + timeout
        with self._cv:
            while not self._done():
                frame = self.attack_frame(previous_id)
                if frame is not None and (after is None or self._capture_start >= after):
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(remaining)
        return None


    def take(self):
        with self._cv:
            now = self.clock()
            if not self._continuous and now - self._demand > 1.6:
                self._invalidate()
            self._demand = now
            deadline = time.monotonic() + 1.8
            if not self._done() and self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="field-scan", daemon=True
                )
                self._analysis_thread = threading.Thread(
                    target=self._analyze, name="field-analysis", daemon=True
                )
                self._analysis_thread.start()
                self._thread.start()
            self._cv.notify_all()
            while not self._done():
                if self._latest is not None:
                    stamp, frame = self._latest
                    self._latest = None
                    if self.clock() - stamp <= 0.16:
                        path = frame[0].get("path")
                        if path and self._pin:
                            self._preview.close()
                            self._preview.enter_context(self._pin(path))
                        return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cv.wait(min(remaining, 0.1))
        return self._error_frame()

    def _invalidate(self):
        # Under _cv. In-flight work from a previous play interval cannot publish.
        self._generation += 1
        self._latest = self._captured = self._last_capture = None
        if self._pending is not None:
            self._dropped += 1
            self._pending = None
        self._cv.notify_all()

    @staticmethod
    def _error_frame():
        return dict(ok=False, error="HTTP_ERROR"), None, None, "LOADING_SAFE_PAUSE"

    def _run(self):
        with ExitStack() as resources:
            frames = cache = None
            try:
                if self.native is not None:
                    try:
                        frames = self.native()
                        if frames.start() is False:
                            raise RuntimeError("WGC startup failed")
                    except Exception as exc:
                        if frames is not None:
                            frames.close()
                        frames = None
                        self._continuous = False
                        log_event("agent", "native_capture_fallback", reason=str(exc))
                    else:
                        resources.callback(frames.close)
                        cache = self.cache()
                        resources.callback(cache.close)
                        resources.callback(self._preview.close)
                        self._pin = getattr(cache, "pin", None)
                        if cache.start() is False:
                            raise RuntimeError("preview cache startup failed")
                fatal = self._consume(frames, cache)
                if fatal:
                    with self._cv:
                        self._continuous = False
                        self._invalidate()
                        self._recent.clear()
                        self._pin = None
                    resources.close()
                    log_event("agent", "native_capture_fallback", reason=fatal)
                    self._consume(None, None)
            except Exception as exc:
                log_event("agent", "field_scan_error", reason=str(exc))
            finally:
                with self._cv:
                    self._closed = True
                    self._invalidate()

    def _consume(self, frames, cache):
        previous_id = previous_count = barrier = None
        last_error = None
        next_scan = 0.0
        while True:
            with self._cv:
                while not self._done():
                    now = self.clock()
                    if not self._continuous and now - self._demand > 1.6:
                        if self._last_capture is not None or self._latest is not None:
                            self._invalidate()
                        self._cv.wait(.1)
                    elif now < next_scan:
                        self._cv.wait(min(next_scan - now, .1))
                    else:
                        break
                if self._done():
                    return
                generation = self._generation
            started = self.clock()
            try:
                if frames is None:
                    shot, img, hsv, reason = self.capture()
                    stamp = self.clock()
                    wall = time.time()
                else:
                    pair = frames.read(timeout=.3, after=barrier)
                    raw, img = pair if isinstance(pair, tuple) else (pair, None)
                    if self._done():
                        return
                    shot = dict(raw or {"ok": False, "error": "CAPTURE_TIMEOUT"})
                    if shot.get("nativeFatal") and not shot.get("ok"):
                        return shot.get("error") or "WGC fatal error"
                    shot.setdefault("captureBackend", "WGC")
                    stamp = shot.get("scanTime", self.clock())
                    wall = shot.get("capturedAt", time.time())
                    if shot.get("ok"):
                        if previous_id is not None and shot["frameId"] <= previous_id:
                            next_scan = self.clock() + .008
                            continue
                        last_error = None
                        previous_id = shot["frameId"]
                        started = barrier = shot["captureStart"]
                        count = shot["captureCount"]
                        if previous_count is not None:
                            self._dropped += max(0, count - previous_count - 1)
                        previous_count = count
                        original = img
                        shot, img, hsv, reason = self.validate(shot, img)
                        preview = img is not None or reason == "UI_OPEN_SAFE_PAUSE"
                        if preview and not cache.publish(shot, original):
                            raise RuntimeError("preview publish failed")
                    else:
                        if shot.get("error") != last_error:
                            last_error = shot.get("error")
                            log_event("agent", "native_capture_error", reason=str(last_error))
                        img, hsv, reason = None, None, "LOADING_SAFE_PAUSE"
                valid = shot.get("ok") and img is not None and hsv is not None and not reason
            except Exception as exc:
                stamp = self.clock()
                shot, img, hsv, reason = self._error_frame()
                valid = False
                log_event("agent", "field_scan_error", reason=str(exc))
            if frames is not None:
                next_scan = 0 if shot.get("ok") else self.clock() + .12
            else:
                next_scan = started + 1 / 24 if valid else stamp + .12
            with self._cv:
                if self._done():
                    return
                if generation != self._generation or (not self._continuous and stamp - self._demand > 1.6):
                    continue
                last = self._last_capture
                if not valid:
                    self._invalidate()
                    if not shot.get("ok") or img is None:
                        self._latest = stamp, (dict(shot), img, hsv, reason)
                        continue
                elif self._pending is not None:
                    self._dropped += 1
                self._last_capture = stamp
                shot = dict(shot, droppedFrames=self._dropped)
                if frames is None:
                    shot.update(capturedAt=wall, scanTime=stamp,
                                captureBackend="worker",
                                captureMs=(stamp - started) * 1000,
                                captureIntervalMs=0 if last is None else (stamp - last) * 1000)
                frame = shot, img, hsv, reason
                self._capture_start = started
                self._captured = (stamp, frame) if shot.get("frameId") else None
                if not valid:
                    self._latest = stamp, (dict(shot), img, hsv, reason)
                    continue
                self._recent.append((wall, img))
                self._pending = generation, started, stamp, frame
                self._cv.notify_all()

    def _analyze(self):
        before = last = previous_generation = None
        count = 0
        while True:
            with self._cv:
                while self._pending is None and not self._done():
                    self._cv.wait(.1)
                if self._done():
                    return
                generation, started, stamp, frame = self._pending
                self._pending = None
            if previous_generation != generation:
                before = last = None
                previous_generation = generation
            shot, img, hsv, reason = frame
            analysis_start = self.clock()
            try:
                hp = self.detect(img, hsv)
                candidates, boxes = (), []
                if before is not None and before.shape == img.shape:
                    candidates, boxes = self.motion(before, img)
                finished = self.clock()
                result = dict(
                    shot, _fresh_hp=hp,
                    _fresh_motion=boxes if isinstance(boxes, list) else [],
                    motionCount=len(candidates), scanCount=count + 1,
                    scanIntervalMs=0 if last is None else (stamp - last) * 1000,
                    scanMs=(finished - started) * 1000,
                    analysisMs=(finished - analysis_start) * 1000,
                )
            except Exception as exc:
                with self._cv:
                    if not self._done() and generation == self._generation:
                        self._invalidate()
                        self._latest = self.clock(), self._error_frame()
                log_event("agent", "field_scan_error", reason=str(exc))
                continue

            with self._cv:
                if self._done():
                    return
                if generation != self._generation or (not self._continuous and finished - self._demand > 1.6):
                    continue
                before, last = img, stamp
                count += 1
                result["droppedFrames"] = self._dropped
                self._latest = stamp, (result, img, hsv, reason)
                self._cv.notify_all()

    def close(self):
        with self._cv:
            self._closed = True
            self._invalidate()
        for thread in (self._thread, self._analysis_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(1.5 if self._continuous else .25)
