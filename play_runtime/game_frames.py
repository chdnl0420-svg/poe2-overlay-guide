"""One blocking WGC session at a time, with a single replaceable frame."""
import ctypes
import base64
import itertools
from ctypes import wintypes
from collections import deque
import os
import threading
import time

import cv2

# Scanner shutdown has a bounded join. A replacement must not start another
# controller while the previous blocking start() is still unwinding.
_controller = threading.Lock()


def _capture(hwnd):
    from windows_capture import WindowsCapture
    return WindowsCapture(window_hwnd=hwnd, cursor_capture=False,
                          draw_border=False, minimum_update_interval=16)


def _wake(thread):
    if thread is None or not thread.is_alive():
        return
    tid = getattr(thread, "native_id", None)
    if not tid:
        return
    try:
        ctypes.windll.user32.PostThreadMessageW(tid, 0x0012, 0, 0)
    except Exception:
        pass


def _rect(hwnd):
    user = ctypes.windll.user32
    handle = wintypes.HWND(hwnd)
    user.GetAncestor.restype = wintypes.HWND
    user.GetForegroundWindow.restype = wintypes.HWND
    rect = wintypes.RECT()
    if (user.GetForegroundWindow() != hwnd or user.GetAncestor(handle, 2) != hwnd
            or user.IsIconic(handle) or not user.IsWindowVisible(handle)
            or not user.GetWindowRect(handle, ctypes.byref(rect))):
        return None
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def _bounds(hwnd):
    rect = wintypes.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd), 9, ctypes.byref(rect), ctypes.sizeof(rect)):
        raise ValueError("No extended frame bounds")
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def _cursor():
    point = wintypes.POINT()
    if not ctypes.windll.user32.GetPhysicalCursorPos(ctypes.byref(point)):
        raise OSError("Cursor unavailable")
    return point.x, point.y


def _pixels(hwnd, rect, buffer, *, native=False):
    x, y, width, height = rect
    if width <= 0 or height <= 0:
        raise ValueError("Empty window")
    if buffer.shape[:2] != (height, width):
        left, top, w, h = _bounds(hwnd)
        dx, dy = left - x, top - y
        padding = dy, height - h - dy, dx, width - w - dx
        if min(padding) < 0 or buffer.shape[:2] != (h, w):
            raise ValueError("Unverified capture geometry")
        buffer = cv2.copyMakeBorder(buffer, *padding, cv2.BORDER_CONSTANT)
    if native:
        # Own the pixels after the WGC callback releases its buffer.
        return cv2.cvtColor(buffer, cv2.COLOR_BGRA2BGR)
    size = 960, max(1, round(height * 960 / width))
    return cv2.cvtColor(cv2.resize(buffer, size, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGRA2BGR)


class GameFrames:
    current = None

    def __init__(self, foreground, next_id, native=False):
        self._native = native
        self.foreground = foreground
        self.next_id = next_id
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = self._latest = self._session = self._target = None
        self._times = deque()
        self._count = 0
        self._interval = self._cost = 0.
        self._last_wake = 0.
        self._error = None
        self._fatal = None

    def start(self):
        with self._changed:
            if self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name="GameFrames")
                self._thread.start()
        return self

    def _active(self, hwnd):
        if hwnd and not self._stop.is_set() and self.foreground() == hwnd:
            return _rect(hwnd)

    def _clear(self, error=None):
        with self._changed:
            self._latest = None
            self._error = error
            self._changed.notify_all()

    def _run(self):
        while not self._stop.is_set():
            try:
                hwnd = self.foreground()
                if self._active(hwnd) and _controller.acquire(timeout=.1):
                    try:
                        if self._active(hwnd):
                            GameFrames.current = self
                            self._stream(hwnd)
                    finally:
                        GameFrames.current = None
                        _controller.release()
                    if not self._stop.is_set():
                        self._stop.wait(.15)
            except Exception as exc:
                message = str(exc)
                if ("InnerNativeWindowsCapture::start" in message
                        or "Failed to create dispatcher queue controller" in message):
                    # Never retry a failed dispatcher on the same owner thread.
                    with self._changed:
                        self._fatal = message
                        self._clear(message)
                    return
                self._clear(message)
            self._stop.wait(.05)

    def _stream(self, hwnd):
        capture = _capture(hwnd)
        last = None
        session = object()
        stopped = threading.Event()
        stop_lock = threading.Lock()

        def stop_once(control):
            with stop_lock:
                if stopped.is_set():
                    return
                stopped.set()
            try:
                control.stop()
            except Exception:
                pass

        @capture.event
        def on_frame_arrived(frame, control):
            nonlocal last
            if self._stop.is_set() or stopped.is_set():
                stop_once(control)
                return
            try:
                start, wall = time.monotonic(), time.time()
                rect = self._active(hwnd)
                if not rect or self._session is not session:
                    stop_once(control)
                    self._clear()
                    return
                if last is not None and frame.timespan <= last:
                    return
                last = frame.timespan
                cx, cy = _cursor()
                image = _pixels(hwnd, rect, frame.frame_buffer, native=self._native)
                if self._active(hwnd) != rect:
                    stop_once(control)
                    self._clear()
                    return
                done = time.monotonic()
                with self._changed:
                    if self._session is not session or self._stop.is_set():
                        stop_once(control)
                        return
                    ident = int(self.next_id())
                    self._interval = (done - self._times[-1]) * 1000 if self._times else 0.
                    self._cost = (done - start) * 1000
                    self._times.append(done)
                    self._count += 1
                    self._error = None
                    x, y, w, h = rect
                    shot = dict(self.metrics(), ok=True, gameHwnd=hwnd, frameId=ident,
                                scanTime=done, captureStart=start, capturedAt=wall,
                                cropX=x, cropY=y, cropWidth=w, cropHeight=h,
                                imageWidth=image.shape[1], imageHeight=image.shape[0],
                                cropFallback=False, cursorX=cx, cursorY=cy)
                    self._latest = shot, image, rect
                    self._changed.notify_all()
            except Exception as exc:
                self._clear(str(exc))
                stop_once(control)

        @capture.event
        def on_closed():
            stopped.set()
            with self._changed:
                if self._session is session:
                    self._session = None
                    self._target = None
                    self._clear(self._error)

        with self._changed:
            if self._stop.is_set():
                return
            self._session = session
            self._target = hwnd
            self._times.clear()
        try:
            capture.start()
        finally:
            on_closed()

    def metrics(self):
        with self._changed:
            times = self._times
            cutoff = time.monotonic() - 1
            while times and times[0] < cutoff:
                times.popleft()
            span = times[-1] - times[0] if times else 0
            return dict(captureCount=self._count, captureMs=self._cost,
                        captureIntervalMs=self._interval,
                        captureFps=(len(times) - 1) / span if span else 0.)

    def read(self, timeout=.3, after=None):
        """Return the latest fresh sample. Pass a monotonic barrier for a new capture."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while not self._stop.is_set() and not self._fatal:
                if self._target and not self._active(self._target):
                    self._latest = None
                    now_m = time.monotonic()
                    if now_m - self._last_wake >= .25:
                        self._last_wake = now_m
                        _wake(self._thread)
                    break
                if self._latest:
                    shot, image, rect = self._latest
                    if self._active(shot["gameHwnd"]) != rect:
                        self._latest = None
                        break
                    start = shot["captureStart"]
                    if time.monotonic() - start <= .16 and (after is None or start > after):
                        return shot.copy(), image
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._changed.wait(remaining)
            return dict(self.metrics(), ok=False, nativeFatal=bool(self._fatal),
                        error=self._fatal or self._error or "NO_FRESH_FRAME"), None

    def close(self):
        with self._changed:
            self._stop.set()
            self._clear()
            thread = self._thread
            if self._session:
                _wake(thread)
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.5)


def current_client_frame(*, source=None, target=None, after=None):
    from . import demo_recording as demo
    target = target or demo._foreground_game()
    if not target or not demo._target(target):
        raise RuntimeError("POE2 게임 창이 맨 앞에 있지 않습니다.")
    rect = demo._client(target[0])
    source = source or GameFrames.current
    owned = source is None
    if owned:
        source = GameFrames(lambda: target[0] if demo._target(target) else 0, itertools.count(1).__next__, True)
        source.start()
    try:
        shot, pixels = source.read(timeout=.8, after=after)
        stamp = shot.get("captureStart")
        if (shot.get("ok") is not True or shot.get("gameHwnd") != target[0] or shot.get("cropFallback") is not False
                or shot.get("emergencyStopped") or pixels is None or type(stamp) not in (float, int)
                or not 0 <= time.monotonic() - stamp < .2 or (after is not None and stamp <= after)
                or not demo._target(target) or demo._client(target[0]) != rect):
            raise RuntimeError("게임 창에서 새 화면을 확인할 수 없습니다.")
        return demo.client_view(shot, pixels, rect, native=source._native).copy(), rect, stamp
    finally:
        if owned:
            source.close()


def game_preview():
    from . import demo_recording as demo
    target = demo._foreground_game()
    if target is None:
        return {"error": "맨 앞에서 실행 중인 POE2 화면이 없습니다."}
    frame, rect, stamp = current_client_frame(target=target)
    private, _ = demo.mask_chat_only_bgr(frame, copy=True, fail_closed=True)
    height, width = private.shape[:2]
    private[round(height * .4):round(height * .86), :round(width * .4)] = 0
    if width > 1920:
        private = cv2.resize(private, (1920, round(height * 1920 / width)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", private, [cv2.IMWRITE_JPEG_QUALITY, 89])
    age = time.monotonic() - stamp
    if (not ok or data.size > 2_000_000 or not 0 <= age < 1.5
            or not demo._target(target) or demo._client(target[0]) != rect):
        return {"error": "캡처 도중 게임 화면이 달라졌습니다."}
    return dict(captured_at=time.time() - age, image=dict(type="image", mimeType="image/jpeg",
                data=base64.b64encode(data).decode("ascii")))


def is_game_process_alive():
    if os.name != "nt":
        return False
    try:
        import psutil
        for proc in psutil.process_iter(["name"]):
            name = (proc.info.get("name") or "").lower()
            if name.startswith("pathofexile") and name.endswith(".exe"):
                return True
    except Exception:
        return False
    return False
