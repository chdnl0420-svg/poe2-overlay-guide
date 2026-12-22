"""Local human demonstrations. Only call start from an explicit Record click."""
import ctypes
from ctypes import wintypes
import itertools
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from .game_frames import GameFrames


class _End(Exception):
    pass


def _flags(paths):
    result = []
    for path in paths:
        try:
            s = path.stat()
            result.append((s.st_ino, s.st_mtime_ns, s.st_size))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def _target(bot):
    import psutil
    hwnd = bot.foreground_game_hwnd()
    if not hwnd:
        return None
    pid = wintypes.DWORD()
    user = ctypes.windll.user32
    if not user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid)):
        return None
    process = psutil.Process(pid.value)
    if process.name().lower() in ("pathofexile_kg.exe", "pathofexile.exe", "pathofexilesteam.exe"):
        return hwnd, pid.value, process.create_time()


def _client(hwnd):
    user = ctypes.windll.user32
    handle = wintypes.HWND(hwnd)
    rect, point = wintypes.RECT(), wintypes.POINT()
    if not (user.GetClientRect(handle, ctypes.byref(rect))
            and user.ClientToScreen(handle, ctypes.byref(point))):
        raise _End("geometry")
    return point.x, point.y, rect.right, rect.bottom


def _crop(shot, image, rect):
    x, y, w, h = rect
    dx, dy = x - shot["cropX"], y - shot["cropY"]
    cw, ch = shot["cropWidth"], shot["cropHeight"]
    if min(dx, dy) < 0 or w < 320 or h < 200 or dx+w > cw or dy+h > ch:
        raise _End("geometry")
    ih, iw = image.shape[:2]
    region = image[(dy*ih+ch-1)//ch:(dy+h)*ih//ch,
                   (dx*iw+cw-1)//cw:(dx+w)*iw//cw]
    u, v = (shot["cursorX"]-x)/w, (shot["cursorY"]-y)/h
    cursor = [u, v] if 0 <= u < 1 and 0 <= v < 1 else None
    return cv2.resize(region, (960, 576)), cursor


def _bindings(text):
    from . import skill_bar
    mode, moves = skill_bar.movement_bindings(text)
    if mode == "unsupported":
        raise RuntimeError("Unsupported movement settings")
    keys = {ord(key): "move_"+direction for direction, key in moves.items()}
    keys.update({1: "mouse_left", 2: "mouse_right", 4: "mouse_middle",
                 5: "mouse_x1", 6: "mouse_x2"})
    dodge = skill_bar.dodge_binding(text)
    if dodge:
        keys.setdefault(32 if dodge == "Space" else ord(dodge), "dodge")
    for slot, key in skill_bar.bindings(text).items():
        if len(key) == 1:
            keys.setdefault(ord(key), f"skill_{slot}")
    return keys


def _chat(frame):
    # Long horizontal borders or a dark chat entry bar above the globes.
    gray = cv2.cvtColor(frame[285:472, 16:348], cv2.COLOR_BGR2GRAY)
    edges = np.abs(np.diff(gray.astype(np.int16), axis=0))
    return bool(((edges > 18).mean(axis=1) > .72).any()
                or ((gray < 26).mean(axis=1) > .93).sum() >= 14)


def _check_screen(bot, frame):
    from .poe2_checkpoint import death_banner
    if (_chat(frame) or bot.detect_any_ui_panel_open_bgr(frame)
            or not bot.is_active_ingame_hud_bgr(frame) or death_banner(frame)
            or not bot.estimate_hp_mp_ratio_bgr(frame)[0] > .02):
        raise _End("unsafe_screen")


def _down(code):
    return bool(ctypes.windll.user32.GetAsyncKeyState(code) & 0x8000)


def _guard():
    # Safety vetoes only. Never include these in the action stream.
    if any(_down(k) for k in (27, 13, 191, 17, 18, 91, 92)):
        raise _End("menu_or_edit")


class DemoRecorder:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._state = dict(running=False, session=None, frames=0, events=0, reason="")

    def status(self):
        with self._lock:
            return self._state.copy()

    def start(self):
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Already recording")
            try:
                from . import poe2_local_reflex_bot as bot
                from .skill_bar import CONFIG
                paths = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)
                baseline = _flags(paths)
                keys = _bindings(CONFIG.read_text(encoding="utf-8-sig", errors="replace"))
                self._stop.clear()
                self._state.update(running=True, session=None, frames=0, events=0,
                                   reason="waiting_for_game")
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                args=(bot, paths, baseline, keys))
                self._thread.start()
            except Exception as exc:
                self._thread = None
                self._state.update(running=False, reason="start_failed")
                raise RuntimeError("Cannot initialize game recording") from exc

    def stop(self):
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join()

    def _run(self, bot, paths, baseline, keys):
        source = None
        reason = "capture_failed"
        try:
            deadline = time.monotonic() + 15
            while not self._stop.is_set():
                if _flags(paths) != baseline:
                    raise _End("stop_flag")
                target = _target(bot)
                if target:
                    break
                if time.monotonic() >= deadline:
                    raise _End("no_game")
                self._stop.wait(.05)
            else:
                raise _End("stopped")

            lost = threading.Event()

            def foreground():
                if self._stop.is_set() or lost.is_set():
                    return 0
                try:
                    if _target(bot) == target:
                        return target[0]
                except Exception:
                    pass
                lost.set()
                return 0

            def check():
                if self._stop.is_set():
                    raise _End("stopped")
                if not foreground():
                    raise _End("focus_lost")
                if _flags(paths) != baseline:
                    raise _End("stop_flag")
                _guard()

            check()
            source = GameFrames(foreground, itertools.count(1).__next__)
            source.start()
            self._record(source, target[0], bot, keys, check)
        except _End as exc:
            reason = str(exc)
        except Exception:
            reason = "capture_failed"
        finally:
            try:
                if source:
                    source.close()
            finally:
                with self._lock:
                    self._state.update(running=False, reason=reason)

    def _record(self, source, hwnd, bot, keys, check):
        folder = self.root / "sessions" / uuid.uuid4().hex
        previous = set()
        after = None
        index = 0
        due = time.monotonic()
        while True:
            check()
            rect = _client(hwnd)
            shot, image = source.read(timeout=.3 if index else 1., after=after)
            check()
            if (not shot.get("ok") or shot.get("gameHwnd") != hwnd or shot.get("emergencyStopped")
                    or shot.get("cropFallback") is not False or rect != _client(hwnd)):
                raise _End("invalid_capture")
            after = shot["captureStart"]
            frame, cursor = _crop(shot, image, rect)
            _check_screen(bot, frame)
            check()
            actions = {name for code, name in keys.items() if _down(code)}
            t = time.monotonic()
            edges = [dict(t=t, action=name, event="down" if name in actions else "up",
                          cursor=cursor) for name in sorted(previous ^ actions)]
            frame[245:, :435] = 0
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise _End("encode_failed")
            check()
            if not index:
                (folder / "frames").mkdir(parents=True)
            path = f"frames/frame_{index:08d}.jpg"
            (folder / path).write_bytes(jpg.tobytes())
            row = dict(frame=path, t=t, actions=sorted(actions), cursor=cursor)
            with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
                for edge in edges:
                    stream.write(json.dumps(edge)+"\n")
            with (folder / "manifest.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row)+"\n")
            previous = actions
            index += 1
            with self._lock:
                self._state.update(session=folder.name, reason="", frames=index,
                                   events=self._state["events"] + len(edges))
            due = max(due + 1/14, time.monotonic())
            while time.monotonic() < due:
                self._stop.wait(min(.015, max(0, due-time.monotonic())))
                check()
