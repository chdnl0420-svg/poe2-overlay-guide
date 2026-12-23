"""One explicit screen-policy session. Never start the legacy play loop."""
import configparser
import hashlib
import re
from contextlib import ExitStack
import itertools
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Callable

from . import demo_recording as demo

_lock = threading.Lock()


class _Stop(Exception):
    pass


def _require(ok):
    if not ok:
        raise _Stop("안전 조건을 확인할 수 없어 중지했습니다.")


def _bridge():
    from . import vision_bridge
    return vision_bridge


def _capture_ok(shot, hwnd, after):
    _require(shot.get("ok") is True and shot.get("gameHwnd") == hwnd
             and shot.get("cropFallback") is False and not shot.get("nativeFatal")
             and not shot.get("emergencyStopped")
             and (after is None or shot["captureStart"] > after)
             and 0 <= time.monotonic() - shot["captureStart"] <= .16)


def _predict(predictor, frame):
    pixels = frame.copy()
    pixels[245:, :435] = 0
    return predictor.predict(pixels)


def _healthy(read, path, pid, stamp="ts"):
    data = read(path)
    now = time.time()
    return (data.get("pid") == pid and data.get("running") is True
            and 0 <= now - data.get(stamp, 0) < 1.25
            and 0 <= now - path.stat().st_mtime < 1.25)


def _file_snapshot(paths):
    items = []
    for path in paths:
        try:
            if not path.is_file():
                items.append(None)
                continue
            stat = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    digest.update(chunk)
            items.append((stat.st_ino, stat.st_mtime_ns, stat.st_size, digest.hexdigest()))
        except OSError:
            return None
    return tuple(items)


def run(
    root: Path,
    cancel: threading.Event,
    status: Callable[[str], None],
    *,
    preview: bool,
    practice: bool = False,
    expected_files=None,
) -> str:
    if not _lock.acquire(False):
        return "가이드 AI가 이미 실행 중입니다."
    try:
        if cancel.is_set():
            return "가이드 AI를 중지했습니다."
        if type(preview) is not bool or type(practice) is not bool:
            return "잘못된 실행 모드입니다."
        if preview and practice:
            return "미리보기와 연습 플레이는 동시에 실행할 수 없습니다."
        folder = root.parent / "vision-policy"
        if not (folder / "candidate.pt").is_file():
            return "학습된 후보 모델이 없습니다."
        bridge = _bridge()
        files = (folder / "candidate.pt", folder / "metrics.json")
        baseline = demo._flags(files)
        if expected_files is not None and _file_snapshot(files) != expected_files:
            return "모델 파일이 변경되어 시작할 수 없습니다."
        if not preview:
            if practice:
                if bridge.model_ready(folder) is True:
                    return "검증을 통과한 모델은 일반 AI 플레이로 실행하세요."
                if bridge.practice_ready(folder) is not True:
                    return "연습 플레이할 유효한 후보 모델이 필요합니다."
            elif bridge.model_ready(folder) is not True:
                return "검증을 통과해 승인된 모델이 필요합니다."
        if demo._flags(files) != baseline or (
                expected_files is not None and _file_snapshot(files) != expected_files):
            return "모델 파일이 변경되어 시작할 수 없습니다."
        with ExitStack() as stack:
            _play(stack, root, cancel, status, preview, bridge, files, baseline, practice=practice)
        return "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
    except _Stop as exc:
        return str(exc)
    except demo._End as exc:
        return "가이드 AI 중지  " + demo._MESSAGES.get(str(exc), "게임 화면 확인 실패")
    except Exception as exc:
        return f"가이드 AI 중지  {type(exc).__name__}"
    finally:
        _lock.release()


def _finish_health(bot, read):
    for path in (bot.STREAM_STATUS_FILE, bot.STATUS_FILE):
        data = read(path)
        if data.get("pid") == os.getpid() and data.get("mode") == "vision":
            bot.write_json_safe(path, dict(data, running=False))


def _shutdown(session, bot, read):
    try:
        session.stop(reason="vision_end")
    finally:
        try:
            session.close_children()
        finally:
            proc = session.worker
            if proc and proc.poll() is None:
                if read(bot.WORKER_FILE).get("pid") == proc.pid:
                    bot.call_worker("shutdown")
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def _play_bindings(text):
    from . import skill_bar
    mode, moves = skill_bar.movement_bindings(text)
    _require(mode == "wasd" and moves == dict(up="W", left="A", down="S", right="D"))
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    parser.read_string(text)
    active = parser["WASD_ACTION_KEYS"]
    bindings = {ord(key): "move_"+direction for direction, key in moves.items()}
    slots = {}
    owners = {}
    for name, raw in active.items():
        match = re.fullmatch(r"([0-9]+)(?:[ 	]+([0-9]+))?", raw)
        _require(match is not None)
        code = int(match[1])
        if int(match[2] or 0):
            continue
        owners.setdefault(code, []).append(name)
        skill = re.fullmatch(r"use_bound_skill([1-8])", name)
        if name == "use_bound_skill1" and code == 1:
            # Normal WASD interaction has no attack icon to classify.
            bindings[1] = "mouse_left"
        elif skill and (code == 2 or 48 <= code <= 57 or 65 <= code <= 90):
            slot = int(skill[1])
            action = "mouse_right" if code == 2 else f"skill_{slot}"
            slots[action] = slot
            bindings[code] = action
        elif name == "use_dodge_roll" and (code == 32 or 65 <= code <= 90):
            bindings[code] = "dodge"
    for code in bindings:
        shared_space = (code == 32 and set(owners[code]) == {"use_dodge_roll", "close_panels"}
                        and active["use_dodge_roll"] == active["close_panels"] == "32")
        _require(len(owners[code]) == 1 or shared_space)
    return bindings, slots


def _hands_off():
    _require(not any(demo._down(k) for k in (1, 2, 4, 5, 6, 16, 17, 18, 91, 92,
                                             *range(160, 166))))


def _cursor_position():
    import ctypes
    from ctypes.wintypes import POINT
    point = POINT()
    _require(ctypes.windll.user32.GetCursorPos(ctypes.byref(point)))
    return point.x, point.y


def _dispatch(call, lost, action, params):
    try:
        _require(not lost.is_set() and action in ("mouse_curve", "press_key", "walk_pulse", "click"))
        _hands_off()
        if action == "click":
            _require(set(params) == {"button", "x", "y", "aimed", "holdMs"}
                     and params["button"] in ("left", "right") and params["aimed"] is True
                     and params["holdMs"] == 40 and type(params["x"]) is type(params["y"]) is int
                     and _cursor_position() == (params["x"], params["y"]))
        _require(not lost.is_set())
        result = call(action, params)
        _require(result.get("ok") is True and not result.get("error")
                 and not result.get("emergencyStopped") and not result.get("nativeFatal"))
        return result
    except Exception:
        # VisionActions catches transport exceptions and returns False even on cooldown.
        lost.set()
        raise


def _clear_aim(bot, frame, point):
    # The default forbidden mask includes camp NPCs and zone portal exits.
    zones = bot.build_interaction_zones_bgr(frame)
    x, y = point
    for mask in (zones.forbidden, zones.waypoint_mask):
        _require(mask.shape == frame.shape[:2])
        patch = mask[y-12:y+13, x-12:x+13]
        _require(patch.shape == (25, 25) and not patch.any())
    _require(bot.ground_label_at(frame, point) is False
             and bot.waypoint_destination(frame, point) is False)


def _confirmed(previous, point):
    return previous is not None and sum((a-b)**2 for a, b in zip(previous, point)) <= 16**2


class _ClickGate:
    def __init__(self):
        self.left_held = False
        self.reset_pair()

    def reset_pair(self):
        self.previous = None

    def accept(self, button, aim):
        previous = self.previous
        self.previous = (button, aim) if button else None
        if button != "mouse_left":
            self.left_held = False
        if not button:
            return True
        if not previous or previous[0] != button or not _confirmed(previous[1], aim):
            return False
        if self.left_held:
            return False
        self.left_held = button == "mouse_left"
        return True


def _verify_attacks(frame, keys, slots):
    from . import skill_bar
    for action in keys:
        if action in slots:
            name = skill_bar.identify(frame, slots[action])
            _require(name == "Escape_Shot" or
                     name and skill_bar.catalog()[1][name][1] in ("primary", "area", "channel"))


def _play(stack, root, cancel, status, preview, bridge, files, baseline, *, practice=False):
    import psutil
    from . import controller, skill_bar
    from . import poe2_local_reflex_bot as bot

    read = controller.read
    config = skill_bar.CONFIG
    settings = demo._flags((config,))
    if not preview:
        bindings, slots = _play_bindings(config.read_text(encoding="utf-8-sig"))
    flags = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)
    initial = demo._flags(flags)
    conflicts = (root / "resume_recording.json", controller.ROOT / "resume_play.flag",
                 controller.ROOT / "panel_hold.flag", bot.PAUSE_FLAG)
    external = Path.home() / ".gemini/antigravity/computer-use/reflex_bot_status.json"
    session = None
    lost = threading.Event()

    def check():
        if cancel.is_set() or lost.is_set():
            raise _Stop("가이드 AI를 중지했습니다.")
        demo._guard()
        if not preview:
            _hands_off()
        _require(demo._flags(flags) == initial and demo._flags(files) == baseline
                 and demo._flags((config,)) == settings and not any(p.exists() for p in conflicts))
        for path in (external, bot.STATUS_FILE, bot.STREAM_STATUS_FILE):
            data = read(path)
            if data.get("running") and data.get("pid") != os.getpid():
                _require(data.get("pid") and not psutil.pid_exists(data["pid"]))
        worker_pid = read(bot.WORKER_FILE).get("pid")
        if session is None:
            _require(not worker_pid or not psutil.pid_exists(worker_pid))
        else:
            _require(not session.cancelled.is_set() and not session.stop_event.is_set()
                     and session.worker.poll() is None and worker_pid == session.worker.pid
                     and overlay.poll() is None)

    def watch_keys():
        while not finished.wait(.025):
            try:
                demo._guard()
            except Exception:
                lost.set()
                return

    check()
    finished = threading.Event()
    stack.callback(finished.set)
    threading.Thread(target=watch_keys, daemon=True).start()
    predictor = bridge.Predictor(files[0].parent)
    stack.callback(predictor.close)
    predictor.reset()
    check()
    if preview:
        status("미리보기 중입니다. 게임 창으로 전환하세요.")
        deadline = time.monotonic() + 10
        while not (target := demo._foreground_game()):
            check()
            _require(time.monotonic() < deadline)
            cancel.wait(.05)
    else:
        target = demo._foreground_game()
        _require(target)
    hwnd, pid, _ = target

    def foreground():
        if not cancel.is_set() and not lost.is_set() and demo._target(target) == target:
            return hwnd
        lost.set()
        return 0

    def guard():
        check()
        _require(foreground() and controller.game_target() == (hwnd, pid))

    guard()
    if not preview:
        from .vision_actions import VisionActions, _point, _plan
        from .vision_feedback import Feedback, executed
        from .legacy_safety import load_veto
        panel_veto = load_veto()
        actions = VisionActions()
        # Only consume unchanged, empty stop markers from a completed session.
        _require(all(item is None or item[2] == 0 for item in initial))
        for path, previous in zip(flags, initial):
            if previous is not None:
                _require(previous[2] == 0 and demo._flags((path,))[0] == previous)
                path.unlink()
        initial = (None,) * len(flags)
        guard()
        feedback = Feedback(root, bot)
        from .vision_live_training import LiveTrainer
        live_trainer = LiveTrainer(root, cancel)
        stack.callback(live_trainer.finish)
        stack.callback(feedback.close)
        session = controller.Session(queue.Queue())
        stack.callback(_shutdown, session, bot, read)
        threading.Thread(target=session.watch_escape, daemon=True).start()
        _require(session.start_worker(hwnd, pid))
        info = bot.call_worker("status")
        _require(not info.get("error") and not info.get("nativeFatal"))
        _require(info.get("ok") is True and info.get("pid") == session.worker.pid
                 and info.get("emergencyStopped") is False)
        user_seq = (info["userInputSeq"], info["userMouseTouchSeq"])
        _require(all(type(n) is int and n >= 0 for n in user_seq))
        overlay = session.spawn(controller.command("overlay"))
        session.children.append(overlay)
        stack.callback(actions.release, bot.call_worker)
        deadline = time.monotonic() + 5
        while not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid):
            guard()
            _require(time.monotonic() < deadline)
            cancel.wait(.05)

    def check_input():
        info = bot.call_worker("status", timeout=.2)
        _require(not info.get("error") and not info.get("nativeFatal"))
        _require(info.get("ok") is True and info.get("pid") == session.worker.pid
                 and info.get("emergencyStopped") is False)
        seq = (info["userInputSeq"], info["userMouseTouchSeq"])
        _require(all(type(n) is int and n >= 0 for n in seq) and seq == user_seq)

    source = demo.GameFrames(foreground, itertools.count(1).__next__)
    stack.callback(source.close)
    if not preview:
        stack.callback(_finish_health, bot, read)
    source.start()
    after = None
    clicks = _ClickGate()
    while not cancel.is_set():
        guard()
        rect = demo._client(hwnd)
        shot, image = source.read(timeout=.3, after=after)
        _capture_ok(shot, hwnd, after)
        after = shot["captureStart"]
        frame, _ = demo._crop(shot, image, rect)
        _require(frame.shape == (576, 960, 3) and frame.dtype == "uint8")
        demo._check_screen(bot, frame)
        guard()
        _require(rect == demo._client(hwnd))
        sample = dict(pid=os.getpid(), running=True, mode="vision", frameId=shot["frameId"])
        if not preview:
            check_input()
            if 0 <= time.monotonic() - after <= .16:
                feedback.offer(frame, after)
            _require(bot.write_json_safe(bot.STREAM_STATUS_FILE, dict(sample, ts=time.time())))
        prediction = _predict(predictor, frame)
        guard()
        _require(0 <= time.monotonic() - after < .4 and rect == demo._client(hwnd))
        label = "미리보기" if preview else "연습 AI" if practice else "가이드 AI"
        status(f"{label}  {prediction['keys']}  {prediction['cursor']}  {prediction['confidence']:.0%}")
        if preview:
            continue
        guard()
        _require(time.monotonic() - after < .4)
        _require(bot.write_json_safe(bot.STATUS_FILE, sample))
        shot["client"] = rect

        target_pixel = _point(prediction, shot, frame)
        keys = prediction["keys"]
        if target_pixel and keys == []:
            clicks.accept(None, None)
            continue
        if not target_pixel or not _plan(keys, bindings, target_pixel):
            clicks.reset_pair()
            continue
        left, top, width, height = rect
        aim = (round((target_pixel["x"] - left) * 960 / width),
               round((target_pixel["y"] - top) * 576 / height))
        button = next((k for k in keys if k in ("mouse_left", "mouse_right")), None)
        if not clicks.accept(button, aim):
            continue

        latest = after
        sent = []
        followups = []
        before = None
        last_screen = None
        completed = None

        def allow():
            nonlocal latest, last_screen
            try:
                guard()
                latest = max(latest, time.monotonic())
                current, pixels = source.read(timeout=.12, after=latest)
                _capture_ok(current, hwnd, latest)
                latest = current["captureStart"]
                screen, _ = demo._crop(current, pixels, rect)
                _require(screen.shape == (576, 960, 3) and screen.dtype == "uint8")
                demo._check_screen(bot, screen)
                if panel_veto is not None:
                    _require(not panel_veto(screen))
                _clear_aim(bot, screen, aim)
                _verify_attacks(screen, prediction["keys"], slots)
                _require(_healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid))
                for path, stamp in ((bot.STATUS_FILE, "updatedAt"), (bot.STREAM_STATUS_FILE, "ts")):
                    _require(_healthy(read, path, os.getpid(), stamp)
                             and read(path).get("frameId") == shot["frameId"])
                guard()
                check_input()
                _capture_ok(current, hwnd, None)
                _require(rect == demo._client(hwnd) and 0 <= time.monotonic() - after < .4)
                last_screen = (screen, latest)
                return True
            except Exception:
                lost.set()
                raise

        def worker(action, params):
            nonlocal before, completed
            if action == "click":
                _require(rect == demo._client(hwnd))
                guard()
            result = _dispatch(bot.call_worker, lost, action, params)
            labels = (["mouse_left"] if action == "click" and params["button"] == "left"
                      else executed(action, params, bindings))
            if labels:
                completed = time.monotonic()
                if before is None:
                    before = last_screen
                else:
                    followups.append(last_screen)
                sent.extend(labels)
            return result

        success = actions.step(prediction, shot=shot, frame=frame, bindings=bindings,
                               allow=allow, worker=worker)
        guard()
        if success and sent and before is not None:
            cursor = [(target_pixel["x"] - left) / width, (target_pixel["y"] - top) / height]
            feedback.offer(*before, completed, sent, cursor)
            for observation in followups:
                feedback.offer(*observation)
        after = latest
