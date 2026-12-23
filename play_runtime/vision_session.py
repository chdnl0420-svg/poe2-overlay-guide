"""One explicit screen-policy session. Never start the legacy play loop."""
import configparser
import ctypes
from contextlib import ExitStack
from datetime import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
from typing import Callable

from . import demo_recording as demo

_lock = threading.Lock()
_current_diag = threading.local()
_MOUSE_KEYS = (1, 2, 4, 5, 6)
_MODIFIER_KEYS = (16, 17, 18, 91, 92, *range(160, 166))
_DIAG_FILENAME = "vision_session_status.json"
_FAILURE_CATEGORIES = ("focus", "bindings", "worker", "overlay", "guard")
_END_META = {
    "no_game": ("focus", "POE2를 실행하고 캐릭터로 접속한 뒤 다시 시작하세요."),
    "focus_failed": ("focus", "게임 전환에 실패했습니다. 가이드와 게임의 실행 권한을 맞추고 다시 시작하세요."),
    "focus_lost": ("focus", "게임 창 포커스가 해제되어 중지했습니다."),
    "target_changed": ("focus", "게임이 종료되거나 창이 변경되어 중지했습니다."),
    "bindings": ("bindings", "게임의 WASD 이동 방식과 키 설정을 확인한 뒤 다시 시도하세요."),
    "menu_or_edit": ("guard", "메뉴, 채팅 또는 보호 키 입력이 감지되어 중지했습니다."),
    "unsafe_screen": ("guard", "채팅과 메뉴를 닫고 생명력이 보이는 플레이 화면에서 다시 시작하세요."),
    "stop_flag": ("guard", "중지 플래그가 감지되어 중지했습니다."),
    "geometry": ("guard", "게임 창 크기를 확인할 수 없어 중지했습니다."),
    "frame_timeout": ("guard", "게임 화면 수신이 지연되어 중지했습니다."),
}


class _Stop(Exception):
    def __init__(
        self,
        message="안전 조건을 확인할 수 없어 중지했습니다.",
        *,
        code="guard",
        category="guard",
        detail="",
    ):
        super().__init__(message)
        self.code = code
        self.category = category
        self.detail = detail


def _require(
    ok,
    message="안전 조건을 확인할 수 없어 중지했습니다.",
    *,
    code="guard",
    category="guard",
    detail="",
):
    if not ok:
        raise _Stop(message, code=code, category=category, detail=detail)


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class _SessionDiag:
    def __init__(self, root: Path, *, preview: bool, practice: bool):
        self.path = Path(root) / _DIAG_FILENAME
        self.mode = "preview" if preview else ("practice" if practice else "regular")
        self.mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")
        self.running = True
        self.current_stage = "preflight"
        self.current_label = "사전 점검"
        self.stages = []
        self.reason_code = ""
        self.reason = ""
        self.detail = ""
        self.failure_category = ""
        self.failures = {name: 0 for name in _FAILURE_CATEGORIES}
        self.inputs = {"total": 0, "frames": 0, "predictions": 0, "actions": {}}
        self.started_at = _now_iso()
        self.updated_at = self.started_at
        self.ended_at = ""
        self.finalized = False
        self._last_flush = 0.0
        self._lock = threading.Lock()
        self.stage("preflight", "사전 점검")

    def _find_stage(self, name):
        for item in self.stages:
            if item["stage"] == name:
                return item
        return None

    def stage(self, name, label, detail=""):
        with self._lock:
            self.current_stage = name
            self.current_label = label
            entry = self._find_stage(name)
            now = _now_iso()
            if entry is None:
                self.stages.append(
                    {"stage": name, "label": label, "status": "started", "at": now, "detail": detail}
                )
            else:
                entry.update(label=label, status="started", at=now, detail=detail)
            self.updated_at = now
            self._write_locked(force=True)

    def stage_ok(self, name, detail=""):
        with self._lock:
            entry = self._find_stage(name)
            now = _now_iso()
            if entry is not None:
                entry["status"] = "ok"
                entry["at"] = now
                if detail:
                    entry["detail"] = detail
            self.updated_at = now
            self._write_locked(force=True)

    def record_frame(self):
        with self._lock:
            self.inputs["frames"] += 1
            self._maybe_flush_locked()

    def record_prediction(self):
        with self._lock:
            self.inputs["predictions"] += 1
            self._maybe_flush_locked()

    def record_input(self, action):
        with self._lock:
            self.inputs["total"] += 1
            actions = self.inputs["actions"]
            actions[action] = actions.get(action, 0) + 1
            self._maybe_flush_locked()

    def fail(self, code, reason, *, category="guard", detail=""):
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.reason_code = code
            self.reason = reason
            self.detail = detail
            if category in self.failures:
                self.failures[category] += 1
                self.failure_category = category
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] == "started":
                entry["status"] = "failed"
                entry["at"] = now
                if detail:
                    entry["detail"] = detail
            self.updated_at = now
            self.ended_at = now
            self._write_locked(force=True)

    def finish(self, code, reason, *, detail=""):
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.reason_code = code
            self.reason = reason
            self.detail = detail
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] == "started":
                entry["status"] = "cancelled" if code == "cancelled" else "ok"
                entry["at"] = now
            self.updated_at = now
            self.ended_at = now
            self._write_locked(force=True)

    def _maybe_flush_locked(self):
        now_mono = time.monotonic()
        if now_mono - self._last_flush >= 1.0:
            self.updated_at = _now_iso()
            self._write_locked(force=False)

    def _write_locked(self, *, force):
        payload = {
            "mode": self.mode,
            "mode_label": self.mode_label,
            "running": self.running,
            "stage": self.current_stage,
            "stage_label": self.current_label,
            "stages": self.stages[-12:],
            "reason_code": self.reason_code,
            "reason": self.reason,
            "detail": self.detail,
            "failure_category": self.failure_category,
            "failures": dict(self.failures),
            "inputs": {
                "total": self.inputs["total"],
                "frames": self.inputs["frames"],
                "predictions": self.inputs["predictions"],
                "actions": dict(self.inputs["actions"]),
            },
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
        }
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            self._last_flush = time.monotonic()
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _bridge():
    from . import vision_bridge
    return vision_bridge


def _capture_ok(shot, hwnd, after):
    _require(
        shot.get("ok") is True and shot.get("gameHwnd") == hwnd
        and shot.get("cropFallback") is False and not shot.get("nativeFatal")
        and not shot.get("emergencyStopped")
        and (after is None or shot["captureStart"] > after)
        and 0 <= time.monotonic() - shot["captureStart"] <= .16,
        "게임 화면 캡처 검증에 실패해 중지했습니다.",
        code="capture_failed",
        category="guard",
    )


def _predict(predictor, frame):
    pixels = frame.copy()
    pixels[245:, :435] = 0
    return predictor.predict(pixels)


def _healthy(read, path, pid, stamp="ts"):
    data = read(path)
    now = time.time()
    if not (data.get("pid") == pid and data.get("running") is True
            and 0 <= now - data.get(stamp, 0) < 1.25):
        return False
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return 0 <= now - mtime < 1.25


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


def _config_path(skill_bar):
    config = skill_bar.CONFIG
    if config.is_file() or os.name != "nt":
        return config
    try:
        documents = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) == 0:
            alt = Path(documents.value).joinpath(*config.parts[-3:])
            if alt.is_file():
                return alt
    except Exception:
        pass
    return config


def _activate_game(controller):
    return demo._activate(
        controller,
        ctypes.windll.user32,
        ctypes.windll.kernel32.GetCurrentThreadId(),
    )


def _mouse_down():
    return any(demo._down(k) for k in _MOUSE_KEYS)


def _modifier_down():
    return any(demo._down(k) for k in _MODIFIER_KEYS)


def _end_message_and_category(exc):
    code = str(exc)
    if code in _END_META:
        category, message = _END_META[code]
        return code, category, message
    return code or "screen_error", "guard", demo._MESSAGES.get(code, "게임 화면 확인 실패")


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
    diag = None
    try:
        root_path = Path(root)
        valid_mode = type(preview) is bool and type(practice) is bool
        diag = _SessionDiag(
            root_path,
            preview=preview if type(preview) is bool else False,
            practice=practice if type(practice) is bool else False,
        )
        if cancel.is_set():
            msg = "연습 AI를 중지했습니다." if practice is True else "가이드 AI를 중지했습니다."
            diag.finish("cancelled", msg)
            return msg
        if not valid_mode:
            msg = "잘못된 실행 모드입니다."
            diag.fail("invalid_mode", msg, category="guard")
            return msg
        if preview and practice:
            msg = "미리보기와 연습 플레이는 동시에 실행할 수 없습니다."
            diag.fail("invalid_mode", msg, category="guard")
            return msg
        folder = root_path.parent / "vision-policy"
        if not (folder / "candidate.pt").is_file():
            msg = "학습된 후보 모델이 없습니다."
            diag.fail("missing_model", msg, category="guard")
            return msg
        bridge = _bridge()
        files = (folder / "candidate.pt", folder / "metrics.json")
        baseline = demo._flags(files)
        if expected_files is not None and _file_snapshot(files) != expected_files:
            msg = "모델 파일이 변경되어 시작할 수 없습니다."
            diag.fail("model_changed", msg, category="guard")
            return msg
        if not preview:
            if practice:
                if bridge.model_ready(folder) is True:
                    msg = "검증을 통과한 모델은 일반 AI 플레이로 실행하세요."
                    diag.fail("model_already_ready", msg, category="guard")
                    return msg
                if bridge.practice_ready(folder) is not True:
                    msg = "연습 플레이할 유효한 후보 모델이 필요합니다."
                    diag.fail("practice_not_ready", msg, category="guard")
                    return msg
            elif bridge.model_ready(folder) is not True:
                msg = "검증을 통과해 승인된 모델이 필요합니다."
                diag.fail("model_not_ready", msg, category="guard")
                return msg
        if demo._flags(files) != baseline or (
                expected_files is not None and _file_snapshot(files) != expected_files):
            msg = "모델 파일이 변경되어 시작할 수 없습니다."
            diag.fail("model_changed", msg, category="guard")
            return msg
        diag.stage_ok("preflight")
        _current_diag.value = diag
        try:
            with ExitStack() as stack:
                _play(stack, root_path, cancel, status, preview, bridge, files, baseline, practice=practice)
        finally:
            _current_diag.value = None
        msg = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
        if not diag.finalized:
            diag.finish("stopped", msg)
        return msg
    except _Stop as exc:
        msg = str(exc)
        if diag is not None and not diag.finalized:
            if exc.category:
                diag.fail(exc.code, msg, category=exc.category, detail=exc.detail)
            else:
                diag.finish(exc.code, msg, detail=exc.detail)
        return msg
    except demo._End as exc:
        code, category, detail_msg = _end_message_and_category(exc)
        prefix = "연습 AI 중지  " if practice is True else "가이드 AI 중지  "
        msg = prefix + detail_msg
        if diag is not None and not diag.finalized:
            diag.fail(code, msg, category=category, detail=getattr(exc, "detail", ""))
        return msg
    except Exception as exc:
        prefix = "연습 AI 중지  " if practice is True else "가이드 AI 중지  "
        msg = f"{prefix}{type(exc).__name__}"
        if diag is not None and not diag.finalized:
            diag.fail("exception", msg, category="guard", detail=type(exc).__name__)
        return msg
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
    _require(
        mode == "wasd" and moves == dict(up="W", left="A", down="S", right="D"),
        "WASD 이동 키 설정이 확인되지 않아 중지했습니다.",
        code="bindings_wasd",
        category="bindings",
    )
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    try:
        parser.read_string(text)
        active = parser["WASD_ACTION_KEYS"]
    except (configparser.Error, KeyError):
        raise _Stop("WASD 키 설정 항목을 읽지 못해 중지했습니다.", code="bindings_parse", category="bindings")
    bindings = {ord(key): "move_"+direction for direction, key in moves.items()}
    slots = {}
    owners = {}
    for name, raw in active.items():
        match = re.fullmatch(r"([0-9]+)(?:[ 	]+([0-9]+))?", raw)
        _require(match is not None, "키 설정 형식이 올바르지 않아 중지했습니다.", code="bindings_format", category="bindings")
        code = int(match[1])
        if int(match[2] or 0):
            continue
        owners.setdefault(code, []).append(name)
        skill = re.fullmatch(r"use_bound_skill([1-8])", name)
        if name == "use_bound_skill1" and code == 1:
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
        _require(
            len(owners[code]) == 1 or shared_space,
            "중복 할당된 키 충돌이 감지되어 중지했습니다.",
            code="bindings_conflict",
            category="bindings",
        )
    return bindings, slots


def _hands_off():
    _require(
        not any(demo._down(k) for k in (*_MOUSE_KEYS, *_MODIFIER_KEYS)),
        "사용자 키보드 또는 마우스 입력이 감지되어 중지했습니다.",
        code="hands_off",
        category="guard",
    )


def _cursor_position():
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
                 and not result.get("emergencyStopped") and not result.get("nativeFatal"),
                 "입력 워커 호출에 실패해 중지했습니다.",
                 code="worker_dispatch",
                 category="worker")
        return result
    except Exception:
        lost.set()
        raise


def _clear_aim(bot, frame, point):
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

    root_path = Path(root)
    diag = getattr(_current_diag, "value", None)
    if diag is None:
        diag = _SessionDiag(root_path, preview=preview, practice=practice)
        diag.stage_ok("preflight")

    read = controller.read
    session = None
    overlay = None
    lost = threading.Event()
    lost_info = [None]
    stop_label = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."

    def record_lost(message, code, category, detail=""):
        if lost_info[0] is None:
            lost_info[0] = (message, code, category, detail)
        lost.set()

    try:
        diag.stage("bindings", "키 설정 확인")
        config = _config_path(skill_bar)
        settings = demo._flags((config,))
        if not preview:
            try:
                config_text = config.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                raise _Stop(
                    "POE2 키 설정 파일을 읽을 수 없어 중지했습니다.",
                    code="bindings_missing",
                    category="bindings",
                    detail=config.name,
                )
            bindings, slots = _play_bindings(config_text)
        diag.stage_ok("bindings")

        diag.stage("flags", "중지 플래그 점검")
        flags = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)
        initial = demo._flags(flags)
        conflicts = (root_path / "resume_recording.json", controller.ROOT / "resume_play.flag",
                     controller.ROOT / "panel_hold.flag", bot.PAUSE_FLAG)
        external = Path.home() / ".gemini/antigravity/computer-use/reflex_bot_status.json"

        def check(*, allow_mouse_release=False):
            if cancel.is_set():
                raise _Stop(stop_label, code="cancelled", category="")
            if demo._down(27):
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
            if lost.is_set():
                info = lost_info[0]
                if info is not None:
                    raise _Stop(info[0], code=info[1], category=info[2], detail=info[3])
                raise _Stop(stop_label, code="guard", category="guard")
            try:
                demo._guard()
            except demo._End:
                if demo._down(27):
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
                raise
            if not preview:
                if allow_mouse_release:
                    _require(
                        not _modifier_down(),
                        "보조 키 입력이 감지되어 중지했습니다.",
                        code="modifier_held",
                        category="guard",
                    )
                else:
                    _hands_off()
            _require(
                demo._flags(flags) == initial,
                "중지 플래그가 변경되어 중지했습니다.",
                code="stop_flag_changed",
                category="guard",
            )
            _require(
                demo._flags(files) == baseline,
                "실행 중 모델 파일이 변경되어 중지했습니다.",
                code="model_changed",
                category="guard",
            )
            _require(
                demo._flags((config,)) == settings,
                "게임 키 설정 파일이 변경되어 중지했습니다.",
                code="bindings_changed",
                category="bindings",
            )
            for path in conflicts:
                if path.exists():
                    raise _Stop(
                        "충돌하는 상태 파일이 남아 있어 중지했습니다.",
                        code="conflict_flag",
                        category="guard",
                        detail=path.name,
                    )
            for path in (external, bot.STATUS_FILE, bot.STREAM_STATUS_FILE):
                data = read(path)
                if data.get("running") and data.get("pid") != os.getpid():
                    other_pid = data.get("pid")
                    _require(
                        other_pid and not psutil.pid_exists(other_pid),
                        "다른 자동 플레이 프로세스가 실행 중이어서 중지했습니다.",
                        code="external_running",
                        category="guard",
                        detail=path.name,
                    )
            worker_pid = read(bot.WORKER_FILE).get("pid")
            if session is None:
                _require(
                    not worker_pid or not psutil.pid_exists(worker_pid),
                    "기존 입력 워커가 실행 중이어서 중지했습니다.",
                    code="worker_busy",
                    category="worker",
                )
            else:
                _require(
                    not session.cancelled.is_set() and not session.stop_event.is_set(),
                    "세션 중지 요청이 감지되어 중지했습니다.",
                    code="session_stopped",
                    category="guard",
                )
                _require(
                    session.worker is not None and session.worker.poll() is None and worker_pid == session.worker.pid,
                    "입력 워커가 비정상 종료되어 중지했습니다.",
                    code="worker_dead",
                    category="worker",
                )
                if overlay is not None:
                    _require(
                        overlay.poll() is None,
                        "오버레이 프로세스가 종료되어 중지했습니다.",
                        code="overlay_dead",
                        category="overlay",
                    )

        if not preview:
            for path, item in zip(flags, initial):
                if item is not None and item[2] != 0:
                    raise _Stop(
                        "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                        code="nonempty_stop_flag",
                        category="guard",
                        detail=path.name,
                    )
        check(allow_mouse_release=not preview)
        diag.stage_ok("flags")

        finished = threading.Event()
        stack.callback(finished.set)

        def watch_keys():
            while not finished.wait(.025):
                if cancel.is_set():
                    if session is not None and not session.cancelled.is_set():
                        session.stop(reason="cancel")
                    return
                try:
                    if demo._down(27):
                        record_lost("Esc 키로 중지했습니다.", "escape", "guard")
                        if session is not None and not session.cancelled.is_set():
                            session.stop(reason="escape")
                        return
                    demo._guard()
                except Exception:
                    if demo._down(27):
                        record_lost("Esc 키로 중지했습니다.", "escape", "guard")
                    else:
                        record_lost("입력 보호 키가 감지되어 중지했습니다.", "menu_or_edit", "guard")
                    if session is not None and not session.cancelled.is_set():
                        session.stop(reason="guard")
                    return

        threading.Thread(target=watch_keys, daemon=True).start()

        diag.stage("model", "모델 초기화")
        predictor = bridge.Predictor(files[0].parent)
        stack.callback(predictor.close)
        predictor.reset()
        check(allow_mouse_release=not preview)
        diag.stage_ok("model")

        if preview:
            diag.stage("focus", "미리보기 게임 창 전환 대기")
            status("미리보기 중입니다. 게임 창으로 전환하세요.")
            deadline = time.monotonic() + 10
            while not (target := demo._foreground_game()):
                check()
                _require(
                    time.monotonic() < deadline,
                    "미리보기 게임 창 전환 대기 시간이 초과되었습니다.",
                    code="focus_timeout",
                    category="focus",
                )
                cancel.wait(.05)
            diag.stage_ok("focus")
        else:
            diag.stage("focus", "게임 창 전환 및 마우스 해제 대기")
            target = demo._foreground_game()
            activated = False
            if target is None:
                check(allow_mouse_release=True)
                activated = True
                try:
                    target = _activate_game(controller)
                except psutil.Error:
                    raise demo._End("target_changed")
            hwnd, pid, _ = target
            if demo._target(target) != target or _mouse_down():
                label = "연습 AI" if practice else "가이드 AI"
                status(f"{label} 게임 창 전환과 마우스 해제를 기다립니다.")
            deadline = time.monotonic() + 10
            while True:
                check(allow_mouse_release=True)
                if controller.game_target() != (hwnd, pid):
                    raise demo._End("target_changed")
                if demo._target(target) == target and not _mouse_down():
                    break
                if time.monotonic() >= deadline:
                    if demo._target(target) != target:
                        raise demo._End("focus_failed")
                    raise _Stop(
                        "초기 마우스 입력이 해제되지 않아 시작을 중지했습니다.",
                        code="mouse_held",
                        category="guard",
                    )
                cancel.wait(.05)
            diag.stage_ok("focus", detail="자동 전환" if activated else "이미 활성")

        hwnd, pid, _ = target

        def foreground():
            if not cancel.is_set() and not lost.is_set() and demo._target(target) == target:
                return hwnd
            if not cancel.is_set() and not lost.is_set():
                record_lost("게임 창 포커스가 해제되어 중지했습니다.", "focus_lost", "focus")
            lost.set()
            return 0

        def guard():
            check()
            _require(
                foreground(),
                "게임 창 포커스가 해제되어 중지했습니다.",
                code="focus_lost",
                category="focus",
            )
            _require(
                controller.game_target() == (hwnd, pid),
                "게임 창 대상이 변경되어 중지했습니다.",
                code="target_changed",
                category="focus",
            )

        guard()
        if not preview:
            from .vision_actions import VisionActions, _point, _plan
            from .vision_feedback import Feedback, executed
            from .legacy_safety import load_veto
            panel_veto = load_veto()
            actions = VisionActions()
            _require(
                all(item is None or item[2] == 0 for item in initial),
                "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                code="nonempty_stop_flag",
                category="guard",
            )
            for path, previous in zip(flags, initial):
                if previous is not None:
                    _require(
                        previous[2] == 0 and demo._flags((path,))[0] == previous,
                        "중지 플래그가 변경되어 중지했습니다.",
                        code="stop_flag_changed",
                        category="guard",
                    )
                    path.unlink()
            initial = (None,) * len(flags)
            guard()
            feedback = Feedback(root_path, bot)
            from .vision_live_training import LiveTrainer
            live_trainer = LiveTrainer(root_path, cancel)
            stack.callback(live_trainer.finish)
            stack.callback(feedback.close)

            diag.stage("worker", "입력 워커 시작")
            session = controller.Session(queue.Queue())
            stack.callback(_shutdown, session, bot, read)
            threading.Thread(target=session.watch_escape, daemon=True).start()
            _require(
                session.start_worker(hwnd, pid),
                "입력 워커를 시작하지 못해 중지했습니다.",
                code="worker_start_failed",
                category="worker",
            )
            info = bot.call_worker("status")
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 응답에 오류가 있어 중지했습니다.",
                code="worker_status_error",
                category="worker",
            )
            _require(
                info.get("ok") is True and info.get("pid") == session.worker.pid
                and info.get("emergencyStopped") is False,
                "입력 워커 상태를 확인할 수 없어 중지했습니다.",
                code="worker_status_invalid",
                category="worker",
            )
            user_seq = (info["userInputSeq"], info["userMouseTouchSeq"])
            _require(
                all(type(n) is int and n >= 0 for n in user_seq),
                "입력 워커 입력 순번을 확인할 수 없어 중지했습니다.",
                code="worker_seq_invalid",
                category="worker",
            )
            diag.stage_ok("worker")

            diag.stage("overlay", "오버레이 연결")
            overlay = session.spawn(controller.command("overlay"))
            session.children.append(overlay)
            stack.callback(actions.release, bot.call_worker)
            deadline = time.monotonic() + 5
            while not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid):
                guard()
                _require(
                    time.monotonic() < deadline,
                    "오버레이 하트비트 대기 시간이 초과되어 중지했습니다.",
                    code="overlay_timeout",
                    category="overlay",
                )
                cancel.wait(.05)
            diag.stage_ok("overlay")

        def check_input():
            info = bot.call_worker("status", timeout=.2)
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 확인에 실패해 중지했습니다.",
                code="worker_status_error",
                category="worker",
            )
            _require(
                info.get("ok") is True and info.get("pid") == session.worker.pid
                and info.get("emergencyStopped") is False,
                "입력 워커가 중단되어 중지했습니다.",
                code="worker_stopped",
                category="worker",
            )
            seq = (info["userInputSeq"], info["userMouseTouchSeq"])
            _require(
                all(type(n) is int and n >= 0 for n in seq) and seq == user_seq,
                "사용자 입력이 감지되어 AI를 중지했습니다.",
                code="user_input",
                category="guard",
            )

        diag.stage("running", "플레이 실행")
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
            diag.record_frame()
            sample = dict(pid=os.getpid(), running=True, mode="vision", frameId=shot["frameId"])
            if not preview:
                check_input()
                if 0 <= time.monotonic() - after <= .16:
                    feedback.offer(frame, after)
                _require(bot.write_json_safe(bot.STREAM_STATUS_FILE, dict(sample, ts=time.time())))
            prediction = _predict(predictor, frame)
            diag.record_prediction()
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
                        _require(not panel_veto(screen), "안전 패널 감지로 중지했습니다.", code="panel_veto", category="guard")
                    _clear_aim(bot, screen, aim)
                    _verify_attacks(screen, prediction["keys"], slots)
                    _require(
                        _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid),
                        "오버레이 하트비트가 끊겨 중지했습니다.",
                        code="overlay_unhealthy",
                        category="overlay",
                    )
                    for path, stamp in ((bot.STATUS_FILE, "updatedAt"), (bot.STREAM_STATUS_FILE, "ts")):
                        _require(_healthy(read, path, os.getpid(), stamp)
                                 and read(path).get("frameId") == shot["frameId"])
                    guard()
                    check_input()
                    _capture_ok(current, hwnd, None)
                    _require(rect == demo._client(hwnd) and 0 <= time.monotonic() - after < .4)
                    last_screen = (screen, latest)
                    return True
                except _Stop as exc:
                    record_lost(str(exc), exc.code, exc.category, exc.detail)
                    raise
                except demo._End as exc:
                    code, category, detail_msg = _end_message_and_category(exc)
                    record_lost(detail_msg, code, category, getattr(exc, "detail", ""))
                    raise
                except Exception as exc:
                    record_lost(f"입력 검증 오류로 중지했습니다 ({type(exc).__name__})", "guard_error", "guard")
                    raise

            def worker(action, params):
                nonlocal before, completed
                if action == "click":
                    _require(rect == demo._client(hwnd))
                    guard()
                result = _dispatch(bot.call_worker, lost, action, params)
                diag.record_input(action)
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
        diag.finish("cancelled" if cancel.is_set() else "stopped", stop_label)
    except _Stop as exc:
        if exc.category:
            diag.fail(exc.code, str(exc), category=exc.category, detail=exc.detail)
        else:
            diag.finish(exc.code, str(exc), detail=exc.detail)
        raise
    except demo._End as exc:
        code, category, detail_msg = _end_message_and_category(exc)
        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        diag.fail(code, prefix + detail_msg, category=category, detail=getattr(exc, "detail", ""))
        raise
    except Exception as exc:
        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        diag.fail("exception", f"{prefix}{type(exc).__name__}", category="guard", detail=type(exc).__name__)
        raise
