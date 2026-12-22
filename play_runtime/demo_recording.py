"""Local human demonstrations. Resume only an explicitly started session."""
import ctypes
from ctypes import wintypes
import itertools
import json
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from .game_frames import GameFrames
from .learning_history import RecordingClock


class _End(Exception):
    pass


_MESSAGES = {
    "target_changed": "게임이 종료되거나 창이 변경되었습니다. 다시 녹화를 시작하세요.",
    "no_game": "POE2를 실행하고 캐릭터로 접속한 뒤 다시 시작하세요.",
    "focus_failed": "게임 전환 실패 · 가이드와 게임의 실행 권한을 맞추고 다시 시작하세요.",
    "focus_lost": "게임 창 복귀를 기다립니다.",
    "bindings": "게임의 이동 방식과 키 설정을 저장한 뒤 다시 시도하세요.",
    "frame_timeout": "게임 화면 수신 지연 · 게임 창을 복원하고 다시 시작하세요.",
    "unsafe_screen": "채팅과 메뉴를 닫고 생명력이 보이는 플레이 화면에서 다시 시작하세요.",
    "menu_or_edit": "메뉴·채팅을 닫고 키를 놓으면 자동 재개됩니다.",
    "stop_flag": "중지 요청으로 녹화를 종료했습니다.",
    "stopped": "녹화를 종료했습니다.",
    "save": "녹화 폴더의 쓰기 권한과 남은 공간을 확인하세요.",
    "imports": "녹화 구성 요소를 불러오지 못했습니다. 앱 설치를 확인하세요.",
}


def _activate(controller, user, current):
    import psutil
    target = controller.game_target()
    if not target:
        raise _End("no_game")
    hwnd, pid = target
    created = psutil.Process(pid).create_time()
    user.GetForegroundWindow.restype = wintypes.HWND
    foreground = user.GetForegroundWindow()
    owner = wintypes.DWORD()
    user.GetWindowThreadProcessId(wintypes.HWND(foreground), ctypes.byref(owner))
    if foreground != hwnd and owner.value != os.getpid():
        raise _End("focus_failed")
    _guard()
    controller.FocusRecovery.restore(user, current, wintypes.HWND(hwnd))
    return hwnd, pid, created


def _flags(paths):
    result = []
    for path in paths:
        try:
            s = path.stat()
            result.append((s.st_ino, s.st_mtime_ns, s.st_size))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def _verify(target):
    import psutil
    hwnd, pid, created = target
    owner = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(owner))
    try:
        if owner.value != pid or psutil.Process(pid).create_time() != created:
            raise _End("target_changed")
    except psutil.Error:
        raise _End("target_changed")


def _target(target):
    user = ctypes.windll.user32
    hwnd = user.GetForegroundWindow()
    if hwnd == target[0] and user.IsWindowVisible(wintypes.HWND(hwnd)) and not user.IsIconic(wintypes.HWND(hwnd)):
        _verify(target)
        return target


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
        raise _End("bindings")
    keys = {ord(key): "move_"+direction for direction, key in moves.items()}
    keys.update({1: "mouse_left", 2: "mouse_right", 4: "mouse_middle",
                 5: "mouse_x1", 6: "mouse_x2"})
    dodge = skill_bar.dodge_binding(text)
    if dodge:
        keys.setdefault(32 if dodge == "Space" else ord(dodge), "dodge")
    for slot, key in skill_bar.bindings(text).items():
        if len(key) == 1:
            keys.setdefault(ord(key), f"skill_{slot}")
        elif key.startswith("F") and key[1:].isdigit():
            keys.setdefault(111 + int(key[1:]), f"skill_{slot}")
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
    state = ctypes.windll.user32.GetAsyncKeyState
    state.restype = ctypes.c_short
    return bool(state(code) & 0x8000)


def _guard():
    # Safety vetoes only. Never include these in the action stream.
    if any(_down(k) for k in (27, 13, 191, 17, 18, 91, 92)):
        raise _End("menu_or_edit")


def _load_bindings():
    from .skill_bar import CONFIG
    config = CONFIG
    if not config.is_file():
        documents = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) == 0:
            config = Path(documents.value).joinpath(*CONFIG.parts[-3:])
    return _bindings(config.read_text(encoding="utf-8-sig", errors="replace"))


def _foreground_game():
    import psutil
    from .controller import game_target
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    game = game_target()
    if game:
        hwnd, pid = game
        try:
            return _target((hwnd, pid, psutil.Process(pid).create_time()))
        except (psutil.Error, _End):
            return None


class DemoRecorder:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._intent = self.root / 'resume_recording.json'
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._state = dict(running=False, session=None, frames=0, events=0, reason="")

    def status(self):
        with self._lock:
            return self._state.copy()

    def _publish(self, stage, reason="", error="", running=False):
        message = _MESSAGES.get(reason, _MESSAGES.get(stage, "게임 창과 화면 캡처 권한을 확인하고 다시 시작하세요."))
        if stage == "paused" and running:
            hint = {
                "focus_lost": "원래 게임 창으로 돌아오세요.",
                "menu_or_edit": "메뉴·채팅을 닫고 키를 놓으세요.",
                "frame_timeout": "게임 창을 복원하고 화면 수신을 기다리세요.",
                "unsafe_screen": "채팅·메뉴를 닫고 로딩이 끝날 때까지 기다리세요.",
            }.get(reason, "게임 화면에서 키와 마우스 버튼을 놓으세요.")
            message = "녹화 일시정지 · " + hint + " 입력이 없으면 자동 재개됩니다."
        elif running and stage == "waiting":
            message = "녹화 재개 대기 · POE2를 전면에 열어 주세요."
        elif running:
            message = "녹화 중" if stage == "recording" else "게임 화면 연결 중"
        if error:
            message += f" ({error})"
        self._state.update(stage=stage, reason=reason, error=error, running=running, message=message)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / "recorder_status.json"
            data = {k: self._state[k] for k in ("stage", "reason", "error", "running", "frames", "events", "message")}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf8")
            tmp.replace(path)
        except OSError:
            pass

    def pending(self):
        return self._intent.is_file()

    def _remember(self, baseline):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._intent.with_suffix(".tmp")
        tmp.write_text(json.dumps({"flags": baseline}), encoding="utf8")
        tmp.replace(self._intent)

    def start(self, *, resume=False):
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("이미 녹화 중입니다.")
            self._state.update(session=None, last_frame_t=None, frames=0, events=0, recorded_seconds=0.0,
                               recording_folders=())
            stage = "imports"
            try:
                from . import controller
                from . import poe2_local_reflex_bot as bot
                stage = "stop_flags"
                paths = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)
                baseline = _flags(paths)
                if resume:
                    saved = json.loads(self._intent.read_text(encoding="utf8"))
                    if saved != {"flags": json.loads(json.dumps(baseline))}:
                        raise _End("stop_flag")
                stage = "bindings"
                keys = _load_bindings()
                stage = "focus"
                target = None if resume else _activate(controller, ctypes.windll.user32, ctypes.windll.kernel32.GetCurrentThreadId())
                self._stop.clear()
                if resume:
                    stage = "waiting"
                self._publish(stage, running=True)
                # Do not publish intent until the worker has started. Hold it
                # behind the start lock until the atomic write succeeds.
                def run():
                    with self._lock:
                        if self._thread is not threading.current_thread():
                            return
                    self._run(bot, paths, baseline, None if resume else keys, target)

                self._thread = threading.Thread(target=run, daemon=True)
                self._thread.start()
                if not resume:
                    self._remember(baseline)
            except Exception as exc:
                self._thread = None
                self._intent.unlink(missing_ok=True)
                self._publish(stage, str(exc) if isinstance(exc, _End) else "start_failed",
                              "" if isinstance(exc, _End) else type(exc).__name__)
                raise RuntimeError(self._state["message"]) from exc

    def cancel(self):
        with self._lock:
            self._intent.unlink(missing_ok=True)
            self._stop.set()

    def stop(self):
        self.cancel()
        self.shutdown()

    def shutdown(self):
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread and thread is not threading.current_thread():
            thread.join()

    def _run(self, bot, paths, baseline, keys, target):
        reason = "capture_failed"
        error = ""
        self._stage = "focus"
        try:
            while True:
                try:
                    self._capture(bot, paths, baseline, keys, target)
                    break
                except _End as exc:
                    if str(exc) != "target_changed" or not self.pending():
                        raise
                    if _flags(paths) != baseline:
                        raise _End("stop_flag")
                    with self._lock:
                        if self._stop.is_set():
                            raise _End("stopped")
                        target = keys = None
                        self._stage = "waiting"
                        self._state.update(target=None, session=None, last_frame_t=None)
                        self._publish(self._stage, running=True)
        except _End as exc:
            reason = str(exc)
            if reason in ("stop_flag", "invalid_capture"):
                self.cancel()
        except Exception as exc:
            error = type(exc).__name__
        finally:
            with self._lock:
                if reason != "stopped" or _flags(paths) != baseline:
                    self._intent.unlink(missing_ok=True)
                self._publish(self._stage, reason, error)

    def _capture(self, bot, paths, baseline, keys, target):
        source = None
        try:
            deadline = time.monotonic() + 3
            while not self._stop.is_set():
                if _flags(paths) != baseline:
                    raise _End("stop_flag")
                if target is None:
                    target = _foreground_game()
                    if target is None:
                        self._stop.wait(.1)
                        continue
                    if keys is None:
                        self._stage = "bindings"
                        keys = _load_bindings()
                    break
                _verify(target)
                if _target(target) == target:
                    break
                if time.monotonic() >= deadline:
                    raise _End("focus_failed")
                self._stop.wait(.05)
            else:
                raise _End("stopped")

            lost = threading.Event()

            def foreground():
                if self._stop.is_set() or lost.is_set():
                    return 0
                try:
                    if _target(target) == target:
                        return target[0]
                except Exception:
                    pass
                lost.set()
                return 0

            def check():
                if self._stop.is_set():
                    raise _End("stopped")
                _verify(target)
                if _flags(paths) != baseline:
                    raise _End("stop_flag")
                if not foreground():
                    raise _End("focus_lost")
                _guard()

            self._stage = "capture"
            with self._lock:
                self._state["target"] = target
                self._publish(self._stage, running=True)
            next_id = itertools.count(1).__next__
            retry_at = 0.0
            delay = .5

            def read_frame(after):
                nonlocal source, retry_at, delay
                if source is None:
                    while (remaining := retry_at - time.monotonic()) > 0:
                        self._stop.wait(min(.05, remaining))
                        check()
                    check()
                    source = GameFrames(foreground, next_id)
                    source.start()
                shot, image = source.read(timeout=.3, after=after)
                if shot.get("emergencyStopped"):
                    raise _End("invalid_capture")
                if shot.get("nativeFatal"):
                    # WGC dispatcher creation can stay broken on this owner thread.
                    source.close()
                    source = None
                    retry_at = time.monotonic() + delay
                    delay = min(4.0, delay * 2)
                    check()
                    raise _End("frame_timeout")
                if shot.get("ok"):
                    delay = .5
                return shot, image

            self._record(read_frame, target[0], bot, keys, check, lost)
        finally:
            if source is not None:
                source.close()

    def _record(self, read_frame, hwnd, bot, keys, check, lost):
        folder = None
        previous = set()
        after = None
        stable = 0
        index = self._state["frames"]
        elapsed = self._state.get("recorded_seconds", 0.0)
        recording_folders = self._state.get("recording_folders", ())
        segment = len(recording_folders)
        clock = RecordingClock()
        paused = ""
        due = time.monotonic()
        while True:
            try:
                while time.monotonic() < due:
                    self._stop.wait(min(.015, max(0, due-time.monotonic())))
                    check()
                self._stage = "capture"
                check()
                rect = _client(hwnd)
                shot, image = read_frame(after)
                if not shot.get("ok") and shot.get("error") == "NO_FRESH_FRAME":
                    check()
                    raise _End("frame_timeout")
                if (not shot.get("ok") or shot.get("gameHwnd") != hwnd
                        or shot.get("cropFallback") is not False):
                    raise _End("invalid_capture")
                check()
                if rect != _client(hwnd):
                    raise _End("geometry")
                after = shot["captureStart"]
                frame, cursor = _crop(shot, image, rect)
                self._stage = "screen"
                _check_screen(bot, frame)
                check()
                actions = {name for code, name in keys.items() if code != 27 and _down(code)}
                if paused:
                    check()
                    stable = 0 if actions else stable + 1
                    if stable < 3:
                        if paused != "idle":
                            paused = "idle"
                            with self._lock:
                                self._publish("paused", paused, running=True)
                        due = time.monotonic() + 1/14
                        continue
                t = time.monotonic()
                edges = [dict(segment=segment, t=t, action=name, event="down" if name in actions else "up",
                              cursor=cursor) for name in sorted(previous ^ actions)]
                frame[245:, :435] = 0
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise _End("encode_failed")
                check()
            except _End as exc:
                cause = str(exc)
                if cause == "geometry":
                    cause = "frame_timeout"
                if cause not in ("focus_lost", "unsafe_screen", "menu_or_edit", "frame_timeout"):
                    raise
                previous.clear()
                if folder is not None:
                    segment += 1
                folder = None
                stable = 0
                if paused != cause:
                    paused = cause
                    with self._lock:
                        self._publish("paused", cause, running=True)
                lost.clear()
                after = time.monotonic()
                self._stop.wait(.1)
                due = time.monotonic()
                continue

            self._stage = "save"
            # Training pairs are scoped to one session directory.
            if folder is None:
                folder = self.root / "sessions" / uuid.uuid4().hex
                (folder / "frames").mkdir(parents=True)
                recording_folders += (folder.name,)
            path = f"frames/frame_{index:08d}.jpg"
            (folder / path).write_bytes(jpg.tobytes())
            row = dict(segment=segment, frame=path, t=t, actions=sorted(actions), cursor=cursor)
            with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
                for edge in edges:
                    stream.write(json.dumps(edge)+"\n")
            with (folder / "manifest.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row)+"\n")
            clock.append(segment, t)
            previous = actions
            index += 1
            with self._lock:
                self._state.update(session=folder.name, reason="", frames=index,
                                   recorded_seconds=elapsed + clock.seconds, last_frame_t=t,
                                   recording_folders=recording_folders,
                                   events=self._state["events"] + len(edges))
                if paused or self._state["stage"] != "recording" or index % 14 == 0:
                    self._publish("recording", running=True)
            due = max(due + 1/14, time.monotonic())
            paused = ""
