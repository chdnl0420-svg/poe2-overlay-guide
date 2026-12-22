import threading
import time

from .state import log_event


class FieldScan:
    def __init__(self, capture, detect, motion, stopped, clock=time.monotonic):
        self.capture = capture
        self.detect = detect
        self.motion = motion
        self.stopped = stopped
        self.clock = clock
        self._cv = threading.Condition()
        self._thread = None
        self._closed = False
        self._demand = float("-inf")
        self._latest = None

    def _done(self):
        return self._closed or self.stopped()

    def take(self):
        with self._cv:
            self._demand = self.clock()
            deadline = time.monotonic() + 1.8
            if not self._done() and self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="field-scan", daemon=True
                )
                self._thread.start()
            self._cv.notify_all()
            while not self._done():
                if self._latest is not None:
                    stamp, frame = self._latest
                    self._latest = None
                    if self.clock() - stamp <= 0.16:
                        return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cv.wait(min(remaining, 0.1))
        return dict(ok=False, error="HTTP_ERROR"), None, None, "LOADING_SAFE_PAUSE"

    def _run(self):
        before = last = None
        count = 0
        next_scan = 0.0
        try:
            while True:
                with self._cv:
                    while not self._done():
                        now = self.clock()
                        if now - self._demand > 1.6:
                            before = last = self._latest = None
                            self._cv.wait(0.1)
                        elif now < next_scan:
                            self._cv.wait(min(next_scan - now, 0.1))
                        else:
                            break
                    if self._done():
                        return

                started = self.clock()
                try:
                    shot, img, hsv, reason = self.capture()
                    stamp = self.clock()
                    if not shot.get("ok") or img is None or hsv is None or reason:
                        before = last = None
                        next_scan = stamp + 0.12
                    else:
                        hp = self.detect(img, hsv)
                        candidates = ()
                        motion_boxes = []
                        if before is not None and before.shape == img.shape:
                            candidates, motion_boxes = self.motion(before, img)
                        before = img
                        count += 1
                        shot = dict(shot)
                        shot.update(
                            _fresh_hp=hp,
                            _fresh_motion=motion_boxes if isinstance(motion_boxes,list) else [],
                            motionCount=len(candidates),
                            scanTime=stamp,
                            scanCount=count,
                            scanIntervalMs=0 if last is None else (stamp - last) * 1000,
                            scanMs=(self.clock() - started) * 1000,
                        )
                        last = stamp
                        next_scan = started + 1 / 12

                    with self._cv:
                        if self._done():
                            return
                        self._latest = stamp, (shot, img, hsv, reason)
                        self._cv.notify_all()
                except Exception as exc:
                    before = last = None
                    with self._cv:
                        self._latest = None
                    log_event("agent", "field_scan_error", reason=str(exc))
                    next_scan = self.clock() + 0.12
        finally:
            with self._cv:
                self._cv.notify_all()

    def close(self):
        with self._cv:
            self._closed = True
            self._latest = None
            self._cv.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
