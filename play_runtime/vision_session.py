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
    "focus_failed": ("focus", "게임 창 활성화를 기다립니다."),
    "focus_lost": ("focus", "게임 창 포커스가 해제되어 대기합니다."),
    "target_changed": ("focus", "게임이 종료되거나 창이 변경되어 중지했습니다."),
    "bindings": ("bindings", "게임의 WASD 이동 방식과 키 설정을 확인한 뒤 다시 시도하세요."),
    "menu_or_edit": ("guard", "메뉴, 채팅 또는 보호 키 입력이 감지되어 대기합니다."),
    "unsafe_screen": ("guard", "로딩, 메뉴 또는 보호 화면이 닫히기를 기다립니다."),
    "stop_flag": ("guard", "중지 플래그가 감지되어 중지했습니다."),
    "geometry": ("focus", "게임 창 크기를 다시 확인합니다."),
    "frame_timeout": ("guard", "게임 화면 수신이 지연되어 복구합니다."),
}
_STICKY_STOP_CODES = frozenset({
    "cancelled",
    "escape",
    "emergency_stop",
    "nonempty_stop_flag",
    "stop_flag_changed",
    "external_running",
    "conflict_flag",
    "session_escape",
})
_FATAL_CODES = frozenset({
    "invalid_mode",
    "missing_model",
    "model_not_ready",
    "practice_not_ready",
    "model_already_ready",
    "model_changed",
    "model_corrupt",
    "model_init_failed",
    "bindings_missing",
    "bindings_wasd",
    "bindings_parse",
    "bindings_format",
    "bindings_conflict",
    "bindings_changed",
    "no_game",
    "target_changed",
    "focus_timeout",
})
_PER_ACTION_VETO_CODES = frozenset({
    "aim_mask_shape",
    "aim_out_of_bounds",
    "aim_forbidden_zone",
    "aim_waypoint_zone",
    "aim_ground_label",
    "aim_waypoint_dest",
    "unverified_attack_slot",
    "prediction_stale",
    "action_stale",
    "aim_changed",
    "cursor_mismatch",
})
_RESTART_SESSION_CODES = frozenset({
    "worker_start_failed",
    "worker_status_error",
    "worker_status_invalid",
    "worker_seq_invalid",
    "worker_stopped",
    "worker_stopped_flag",
    "worker_dead",
    "worker_dispatch",
    "worker_busy",
    "worker_native_fatal",
    "overlay_dead",
    "overlay_timeout",
    "overlay_unhealthy",
    "session_stopped",
})
_WAIT_CODES = frozenset({
    "focus_lost",
    "focus_failed",
    "focus_waiting_unrelated",
    "mouse_held",
    "hands_off",
    "modifier_held",
    "user_input",
    "menu_or_edit",
    "unsafe_screen",
    "panel_veto",
})
_MAX_DIAG_KEYS = 12


class _Stop(Exception):
    def __init__(
        self,
        message="안전 조건을 확인할 수 없어 중지했습니다.",
        *,
        code="guard_unspecified",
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
    code="guard_unspecified",
    category="guard",
    detail="",
):
    if not ok:
        raise _Stop(message, code=code, category=category, detail=detail)


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class _SessionDiag:
    _MAX_DROP_REASONS = 16

    def __init__(self, root: Path, *, preview: bool, practice: bool):
        self.path = Path(root) / _DIAG_FILENAME
        self.mode = "preview" if preview else ("practice" if practice else "regular")
        self.mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")
        self.running = True
        self.state = "starting"
        self.current_stage = "preflight"
        self.current_label = "사전 점검"
        self.stages = []
        self.reason_code = ""
        self.reason = ""
        self.detail = ""
        self.last_reason_code = ""
        self.last_reason = ""
        self.failure_category = ""
        self.failures = {name: 0 for name in _FAILURE_CATEGORIES}
        self.retries = 0
        self.vetoes = {}
        self.recoveries = {}
        self.inputs = {"total": 0, "frames": 0, "predictions": 0, "actions": {}, "drops": {}}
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
            if name == "running":
                self.state = "running"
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

    def record_drop(self, reason):
        cleaned = ""
        if isinstance(reason, str):
            cleaned = re.sub(r"[^a-z0-9_]+", "_", reason.strip().lower()).strip("_")[:32]
        if not cleaned:
            cleaned = "unknown"
        elif any(
            blocked in cleaned
            for blocked in ("aiza", "bearer", "token", "data_image", "base64", "password", "wasd_action_keys")
        ):
            cleaned = "redacted"
        with self._lock:
            drops = self.inputs["drops"]
            if cleaned not in drops and len(drops) >= self._MAX_DROP_REASONS - 1:
                cleaned = "other"
            drops[cleaned] = drops.get(cleaned, 0) + 1
            self._maybe_flush_locked()

    def record_veto(self, code, reason, detail=""):
        with self._lock:
            if code in self.vetoes or len(self.vetoes) < _MAX_DIAG_KEYS:
                self.vetoes[code] = self.vetoes.get(code, 0) + 1
            self.last_reason_code = code
            self.last_reason = reason
            if detail:
                self.detail = detail
            self._maybe_flush_locked()

    def record_recovery(self, code, reason, *, category="guard", detail="", waiting=False):
        with self._lock:
            self.retries += 1
            self.state = "waiting" if waiting else "recovering"
            self.last_reason_code = code
            self.last_reason = reason
            self.detail = detail
            if code in self.recoveries or len(self.recoveries) < _MAX_DIAG_KEYS:
                self.recoveries[code] = self.recoveries.get(code, 0) + 1
            if category in self.failures:
                self.failures[category] += 1
                self.failure_category = category
            now = _now_iso()
            entry = self._find_stage(self.current_stage)
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = self.state
                entry["at"] = now
                entry["detail"] = detail or code
            self.updated_at = now
            self._write_locked(force=True)
            return self.retries

    def mark_running(self):
        with self._lock:
            self.state = "running"
            entry = self._find_stage("running")
            now = _now_iso()
            if entry is not None and entry["status"] in ("waiting", "recovering"):
                entry["status"] = "started"
                entry["at"] = now
            self.updated_at = now
            self._write_locked(force=True)

    def fail(self, code, reason, *, category="guard", detail=""):
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.state = "failed"
            self.reason_code = code
            self.reason = reason
            self.last_reason_code = code
            self.last_reason = reason
            self.detail = detail
            if category in self.failures:
                self.failures[category] += 1
                self.failure_category = category
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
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
            self.state = "stopped"
            self.reason_code = code
            self.reason = reason
            if not self.last_reason_code:
                self.last_reason_code = code
                self.last_reason = reason
            if detail:
                self.detail = detail
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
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
            "state": self.state,
            "stage": self.current_stage,
            "stage_label": self.current_label,
            "stages": self.stages[-12:],
            "reason_code": self.reason_code,
            "reason": self.reason,
            "last_reason_code": self.last_reason_code,
            "last_reason": self.last_reason,
            "detail": self.detail,
            "failure_category": self.failure_category,
            "failures": dict(self.failures),
            "retries": self.retries,
            "vetoes": dict(self.vetoes),
            "recoveries": dict(self.recoveries),
            "inputs": {
                "total": self.inputs["total"],
                "frames": self.inputs["frames"],
                "predictions": self.inputs["predictions"],
                "actions": dict(self.inputs["actions"]),
                "drops": dict(self.inputs["drops"]),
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
    if not isinstance(shot, dict):
        raise _Stop("게임 화면 캡처 응답이 올바르지 않습니다.", code="capture_failed", category="guard")
    if shot.get("emergencyStopped"):
        raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
    if shot.get("nativeFatal"):
        raise _Stop(
            "화면 캡처 드라이버 오류가 발생했습니다.",
            code="capture_native_fatal",
            category="guard",
            detail=str(shot.get("error") or ""),
        )
    if shot.get("ok") is not True:
        err = str(shot.get("error") or "")
        code = "capture_no_frame" if err == "NO_FRESH_FRAME" else "capture_failed"
        raise _Stop(
            "게임 화면 수신이 지연되었습니다.",
            code=code,
            category="guard",
            detail=err,
        )
    if shot.get("gameHwnd") != hwnd:
        raise _Stop("캡처 대상 창이 일치하지 않습니다.", code="capture_hwnd_mismatch", category="focus")
    if shot.get("cropFallback") is not False:
        raise _Stop("게임 화면 영역 캡처에 실패했습니다.", code="capture_crop_fallback", category="guard")
    start = shot.get("captureStart")
    if type(start) not in (int, float):
        raise _Stop("캡처 시각 정보를 확인할 수 없습니다.", code="capture_invalid_stamp", category="guard")
    if after is not None and start <= after:
        raise _Stop("새 게임 프레임을 기다립니다.", code="capture_not_newer", category="guard")
    age = time.monotonic() - start
    if not (0 <= age <= .16):
        raise _Stop("게임 화면 프레임이 지연되었습니다.", code="capture_stale", category="guard")


def _predict(predictor, frame):
    pixels = frame.copy()
    pixels[245:, :435] = 0
    return predictor.predict(pixels)


def _healthy(read, path, pid, stamp="ts"):
    data = read(path)
    now = time.time()
    if not (data.get("pid") == pid and data.get("running") is True
            and -0.1 <= now - data.get(stamp, 0) < 1.25):
        return False
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return -0.1 <= now - mtime < 1.25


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


def _is_window_iconic(hwnd):
    try:
        return bool(ctypes.windll.user32.IsIconic(ctypes.wintypes.HWND(hwnd)))
    except Exception:
        return False


def _app_owns_foreground():
    try:
        user = ctypes.windll.user32
        user.GetForegroundWindow.restype = ctypes.wintypes.HWND
        fg = user.GetForegroundWindow()
        if not fg:
            return False
        owner = ctypes.wintypes.DWORD()
        user.GetWindowThreadProcessId(ctypes.wintypes.HWND(fg), ctypes.byref(owner))
        return owner.value == os.getpid()
    except Exception:
        return False


def _activate_game(controller):
    return demo._activate(
        controller,
        ctypes.windll.user32,
        ctypes.windll.kernel32.GetCurrentThreadId(),
    )


def _restore_after_unminimize(controller, hwnd):
    try:
        return bool(
            controller.FocusRecovery.restore(
                ctypes.windll.user32,
                ctypes.windll.kernel32.GetCurrentThreadId(),
                ctypes.wintypes.HWND(hwnd),
            )
        )
    except Exception:
        return False


def _mouse_down():
    return any(demo._down(k) for k in _MOUSE_KEYS)


def _modifier_down():
    return any(demo._down(k) for k in _MODIFIER_KEYS)


def _flag_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip().upper()
    except OSError:
        return ""


def _write_json_retry(bot, path, data, cancel, *, code, message, category="worker"):
    for delay in (0.0, 0.005, 0.01, 0.02):
        if delay:
            if cancel.is_set():
                raise _Stop("가이드 AI를 중지했습니다.", code="cancelled", category="")
            if demo._down(27):
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
            cancel.wait(delay)
        if bot.write_json_safe(path, data):
            return
    raise _Stop(message, code=code, category=category, detail=Path(path).name)


def _is_cooldown_result(result):
    if not isinstance(result, dict):
        return False
    if result.get("emergencyStopped") or result.get("nativeFatal"):
        return False
    if result.get("cooldown") is True:
        return True
    skipped = str(result.get("skipped") or "").strip().lower()
    err = str(result.get("error") or "").strip().lower()
    return skipped == "cooldown" or err == "cooldown"


def _backoff_delay(streak, *, cap=2.0):
    return min(cap, 0.2 * (2 ** min(5, max(0, streak - 1))))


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
        snapshot = _file_snapshot(files)
        if snapshot is None:
            msg = "모델 파일을 읽을 수 없어 시작할 수 없습니다."
            diag.fail("model_corrupt", msg, category="guard")
            return msg
        if expected_files is not None and snapshot != expected_files:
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
        if demo._flags(files) != baseline or _file_snapshot(files) != snapshot:
            msg = "모델 파일이 변경되어 시작할 수 없습니다."
            diag.fail("model_changed", msg, category="guard")
            return msg
        diag.stage_ok("preflight")
        _current_diag.value = diag
        try:
            with ExitStack() as stack:
                _play(
                    stack,
                    root_path,
                    cancel,
                    status,
                    preview,
                    bridge,
                    files,
                    baseline,
                    practice=practice,
                    expected_snapshot=snapshot,
                    verify_readiness=True,
                )
        finally:
            _current_diag.value = None
        msg = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
        if not diag.finalized:
            diag.finish("cancelled" if cancel.is_set() else "stopped", msg)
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
        "사용자 키보드 또는 마우스 입력이 감지되어 대기합니다.",
        code="hands_off",
        category="guard",
    )


def _cursor_position():
    from ctypes.wintypes import POINT
    point = POINT()
    _require(
        ctypes.windll.user32.GetCursorPos(ctypes.byref(point)),
        "커서 위치를 확인할 수 없습니다.",
        code="cursor_pos_failed",
        category="guard",
    )
    return point.x, point.y


def _dispatch(call, lost, action, params):
    try:
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        _require(
            action in ("mouse_curve", "press_key", "walk_pulse", "click"),
            "허용되지 않은 입력 동작이 차단되었습니다.",
            code="dispatch_invalid_action",
            category="guard",
        )
        _hands_off()
        if action == "click":
            _require(
                set(params) == {"button", "x", "y", "aimed", "holdMs"}
                and params["button"] in ("left", "right")
                and params["aimed"] is True
                and params["holdMs"] == 40
                and type(params["x"]) is type(params["y"]) is int,
                "클릭 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_click",
                category="guard",
            )
            _require(
                _cursor_position() == (params["x"], params["y"]),
                "커서 위치가 조준 좌표와 달라 클릭을 취소했습니다.",
                code="cursor_mismatch",
                category="guard",
            )
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        result = call(action, params)
        if not isinstance(result, dict):
            raise _Stop("입력 워커 응답 형식이 올바르지 않습니다.", code="worker_dispatch", category="worker")
        if result.get("emergencyStopped") or result.get("error") == "EMERGENCY_STOPPED":
            raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
        if result.get("nativeFatal"):
            raise _Stop("입력 워커 내부 오류가 발생했습니다.", code="worker_native_fatal", category="worker")
        if _is_cooldown_result(result):
            return result
        err = str(result.get("error") or "")
        if err == "GAME_NOT_FOREGROUND":
            raise _Stop("게임 창 포커스가 해제되어 대기합니다.", code="focus_lost", category="focus")
        if err == "AIM_CHANGED":
            raise _Stop("조준 위치가 변경되어 클릭을 취소했습니다.", code="aim_changed", category="guard")
        if err == "STOPPED":
            raise _Stop("워커 중지 신호가 감지되었습니다.", code="worker_stopped_flag", category="worker")
        _require(
            result.get("ok") is True and not err,
            "입력 워커 호출에 실패했습니다.",
            code="worker_dispatch",
            category="worker",
            detail=err,
        )
        return result
    except Exception:
        lost.set()
        raise


def _clear_aim(bot, frame, point):
    zones = bot.build_interaction_zones_bgr(frame)
    x, y = point
    for name, mask in (("aim_forbidden_zone", zones.forbidden), ("aim_waypoint_zone", zones.waypoint_mask)):
        _require(
            mask.shape == frame.shape[:2],
            "상호작용 차단 마스크 크기가 일치하지 않습니다.",
            code="aim_mask_shape",
            category="guard",
        )
        patch = mask[y-12:y+13, x-12:x+13]
        _require(
            patch.shape == (25, 25),
            "조준 좌표가 안전 영역 경계에 있어 보류했습니다.",
            code="aim_out_of_bounds",
            category="guard",
        )
        _require(
            not patch.any(),
            "상호작용 보호 구역 조준이 차단되었습니다.",
            code=name,
            category="guard",
        )
    _require(
        bot.ground_label_at(frame, point) is False,
        "바닥 아이템 이름표 조준이 차단되었습니다.",
        code="aim_ground_label",
        category="guard",
    )
    _require(
        bot.waypoint_destination(frame, point) is False,
        "웨이포인트 목적지 조준이 차단되었습니다.",
        code="aim_waypoint_dest",
        category="guard",
    )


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
            _require(
                name == "Escape_Shot" or
                name and skill_bar.catalog()[1][name][1] in ("primary", "area", "channel"),
                "공격 스킬 슬롯을 확인할 수 없어 입력을 보류했습니다.",
                code="unverified_attack_slot",
                category="guard",
                detail=f"{action}:{name or 'unknown'}",
            )


def _play(
    stack,
    root,
    cancel,
    status,
    preview,
    bridge,
    files,
    baseline,
    *,
    practice=False,
    expected_snapshot=None,
    verify_readiness=False,
):
    import psutil
    from . import controller, skill_bar
    from . import poe2_local_reflex_bot as bot

    root_path = Path(root)
    folder = files[0].parent
    diag = getattr(_current_diag, "value", None)
    if diag is None:
        diag = _SessionDiag(root_path, preview=preview, practice=practice)
        diag.stage_ok("preflight")
    if expected_snapshot is None:
        expected_snapshot = _file_snapshot(files)

    read = controller.read
    session = None
    overlay = None
    source = None
    user_seq = None
    actions = None
    panel_veto = None
    feedback = None
    live_trainer = None
    target = None
    startup_activate_done = False
    our_teardown_flags = False

    lost = threading.Event()
    lost_info = [None]
    sticky_stop = [None]
    stop_label = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
    mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")

    def record_lost(message, code, category, detail=""):
        if lost_info[0] is None:
            lost_info[0] = (message, code, category, detail)
        lost.set()

    def record_sticky(message, code, category, detail=""):
        if sticky_stop[0] is None:
            sticky_stop[0] = (message, code, category, detail)
        record_lost(message, code, category, detail)

    def clear_transient_lost():
        if sticky_stop[0] is None:
            lost_info[0] = None
            lost.clear()

    def verify_sticky_and_fatal(flags, initial, conflicts, external, config, settings, expected_bindings=None):
        if cancel.is_set():
            raise _Stop(stop_label, code="cancelled", category="")
        if demo._down(27):
            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
        if sticky_stop[0] is not None:
            msg, code, cat, det = sticky_stop[0]
            raise _Stop(msg, code=code, category=cat, detail=det)
        for path in flags:
            if path.exists():
                text = _flag_text(path)
                if text:
                    code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                    raise _Stop(
                        "외부 긴급 중지 기록이 감지되어 중지했습니다." if code == "emergency_stop"
                        else "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                        code=code,
                        category="guard",
                        detail=path.name,
                    )
        if not our_teardown_flags:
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
        if expected_bindings is not None and not preview:
            if expected_snapshot is not None and _file_snapshot(files) != expected_snapshot:
                raise _Stop("실행 중 모델 파일이 변경되어 중지했습니다.", code="model_changed", category="guard")
            if verify_readiness:
                if practice:
                    if bridge.model_ready(folder) is True:
                        raise _Stop(
                            "검증을 통과한 모델은 일반 AI 플레이로 실행하세요.",
                            code="model_already_ready",
                            category="guard",
                        )
                    if bridge.practice_ready(folder) is not True:
                        raise _Stop(
                            "연습 플레이할 유효한 후보 모델이 필요합니다.",
                            code="practice_not_ready",
                            category="guard",
                        )
                elif bridge.model_ready(folder) is not True:
                    raise _Stop(
                        "검증을 통과해 승인된 모델이 필요합니다.",
                        code="model_not_ready",
                        category="guard",
                    )
            try:
                re_text = config.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                raise _Stop(
                    "POE2 키 설정 파일을 읽을 수 없어 중지했습니다.",
                    code="bindings_missing",
                    category="bindings",
                    detail=config.name,
                )
            if _play_bindings(re_text) != expected_bindings:
                raise _Stop("게임 키 설정 파일이 변경되어 중지했습니다.", code="bindings_changed", category="bindings")

    try:
        diag.stage("bindings", "키 설정 확인")
        config = _config_path(skill_bar)
        settings = demo._flags((config,))
        bindings = {}
        slots = {}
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
        conflicts = (
            root_path / "resume_recording.json",
            controller.ROOT / "resume_play.flag",
            controller.ROOT / "panel_hold.flag",
            bot.PAUSE_FLAG,
        )
        external = Path.home() / ".gemini/antigravity/computer-use/reflex_bot_status.json"

        def check_fatal(*, deep=False):
            verify_sticky_and_fatal(
                flags,
                initial,
                conflicts,
                external,
                config,
                settings,
                expected_bindings=(bindings, slots) if deep and not preview else None,
            )

        def check(*, allow_mouse_release=False):
            check_fatal(deep=False)
            if lost.is_set():
                info = lost_info[0]
                if info is not None:
                    raise _Stop(info[0], code=info[1], category=info[2], detail=info[3])
                raise _Stop("세션 보호 상태가 변경되어 대기합니다.", code="lost_state", category="guard")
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
                        "보조 키 입력이 감지되어 대기합니다.",
                        code="modifier_held",
                        category="guard",
                    )
                else:
                    _hands_off()
            worker_pid = read(bot.WORKER_FILE).get("pid")
            if session is None:
                _require(
                    not worker_pid or not psutil.pid_exists(worker_pid),
                    "기존 입력 워커가 실행 중이어서 대기합니다.",
                    code="worker_busy",
                    category="worker",
                )
            else:
                if getattr(session, "exit_reason", None) in ("escape", "emergency_stop"):
                    code = "escape" if session.exit_reason == "escape" else "emergency_stop"
                    raise _Stop("긴급 중지가 감지되어 중지했습니다.", code=code, category="guard")
                _require(
                    not session.cancelled.is_set() and not session.stop_event.is_set(),
                    "세션 중지 요청이 감지되어 복구합니다.",
                    code="session_stopped",
                    category="guard",
                )
                _require(
                    session.worker is not None and session.worker.poll() is None and worker_pid == session.worker.pid,
                    "입력 워커가 비정상 종료되어 복구합니다.",
                    code="worker_dead",
                    category="worker",
                )
                if overlay is not None:
                    _require(
                        overlay.poll() is None,
                        "오버레이 프로세스가 종료되어 복구합니다.",
                        code="overlay_dead",
                        category="overlay",
                    )

        if not preview:
            for path, item in zip(flags, initial):
                if item is not None and item[2] != 0:
                    text = _flag_text(path)
                    code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                    raise _Stop(
                        "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                        code=code,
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
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard")
                        if session is not None and not session.cancelled.is_set():
                            session.stop(reason="escape")
                        return
                    demo._guard()
                except Exception:
                    if demo._down(27):
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard")
                        if session is not None and not session.cancelled.is_set():
                            session.stop(reason="escape")
                        return
                    record_lost("메뉴, 채팅 또는 보호 키 입력이 감지되어 대기합니다.", "menu_or_edit", "guard")

        threading.Thread(target=watch_keys, daemon=True).start()

        diag.stage("model", "모델 초기화")
        try:
            predictor = bridge.Predictor(folder)
            stack.callback(predictor.close)
            predictor.reset()
        except Exception as exc:
            raise _Stop(
                f"모델 초기화에 실패해 중지했습니다 ({type(exc).__name__}).",
                code="model_init_failed",
                category="guard",
                detail=type(exc).__name__,
            )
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
            hwnd, pid, _ = target

            def preview_fg():
                if not cancel.is_set() and not lost.is_set() and demo._target(target) == target:
                    return hwnd
                if not cancel.is_set() and not lost.is_set():
                    record_lost("게임 창 포커스가 해제되어 중지했습니다.", "focus_lost", "focus")
                lost.set()
                return 0

            def preview_guard():
                check()
                _require(preview_fg(), "게임 창 포커스가 해제되어 중지했습니다.", code="focus_lost", category="focus")
                _require(controller.game_target() == (hwnd, pid), "게임 창 대상이 변경되어 중지했습니다.", code="target_changed", category="focus")

            diag.stage("running", "플레이 실행")
            source = demo.GameFrames(preview_fg, itertools.count(1).__next__)
            stack.callback(source.close)
            source.start()
            after = None
            while not cancel.is_set():
                preview_guard()
                rect = demo._client(hwnd)
                shot, image = source.read(timeout=.3, after=after)
                _capture_ok(shot, hwnd, after)
                after = shot["captureStart"]
                frame, _ = demo._crop(shot, image, rect)
                _require(frame.shape == (576, 960, 3) and frame.dtype == "uint8", "화면 프레임 형식이 올바르지 않습니다.", code="invalid_frame_shape", category="guard")
                demo._check_screen(bot, frame)
                preview_guard()
                _require(rect == demo._client(hwnd), "게임 창 크기가 변경되었습니다.", code="client_rect_changed", category="focus")
                diag.record_frame()
                prediction = _predict(predictor, frame)
                diag.record_prediction()
                preview_guard()
                _require(0 <= time.monotonic() - after < .4 and rect == demo._client(hwnd), "예측 프레임이 지연되었습니다.", code="prediction_stale", category="guard")
                status(f"미리보기  {prediction['keys']}  {prediction['cursor']}  {prediction['confidence']:.0%}")
            diag.finish("cancelled" if cancel.is_set() else "stopped", stop_label)
            return

        from . import vision_actions as _vision_actions
        VisionActions = _vision_actions.VisionActions
        _point = _vision_actions._point
        _plan = _vision_actions._plan
        _is_walk_only = getattr(_vision_actions, "is_walk_only", None)
        _drop_reason = getattr(_vision_actions, "drop_reason", None)
        from .vision_feedback import Feedback, executed
        from .legacy_safety import load_veto
        from .vision_live_training import LiveTrainer

        panel_veto = load_veto()
        actions = VisionActions()
        feedback = Feedback(root_path, bot)
        live_trainer = LiveTrainer(root_path, cancel)
        stack.callback(live_trainer.finish)
        stack.callback(feedback.close)
        stack.callback(_finish_health, bot, read)

        def release_inputs():
            if actions is not None:
                try:
                    actions.release(bot.call_worker)
                except Exception:
                    pass

        def teardown_runtime(*, close_session=False, close_source=False, release=True):
            nonlocal session, overlay, source, user_seq, our_teardown_flags
            if release:
                release_inputs()
            if close_source and source is not None:
                src, source = source, None
                try:
                    src.close()
                except Exception:
                    pass
            if close_session and session is not None:
                if getattr(session, "exit_reason", None) in ("escape", "emergency_stop"):
                    code = "escape" if session.exit_reason == "escape" else "emergency_stop"
                    record_sticky("긴급 중지가 감지되어 중지했습니다.", code, "guard")
                sess, session, overlay = session, None, None
                user_seq = None
                our_teardown_flags = True
                try:
                    _shutdown(sess, bot, read)
                except Exception:
                    pass

        def final_cleanup():
            teardown_runtime(close_session=True, close_source=True, release=True)

        stack.callback(final_cleanup)

        def clean_zero_flags():
            nonlocal initial, our_teardown_flags
            current_flags = demo._flags(flags)
            for path, item in zip(flags, current_flags):
                if item is not None:
                    if item[2] != 0:
                        text = _flag_text(path)
                        code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                        raise _Stop(
                            "외부 긴급 중지 기록이 감지되어 중지했습니다." if code == "emergency_stop"
                            else "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                            code=code,
                            category="guard",
                            detail=path.name,
                        )
                    _require(
                        demo._flags((path,))[0] == item,
                        "중지 플래그가 변경되어 중지했습니다.",
                        code="stop_flag_changed",
                        category="guard",
                    )
                    path.unlink(missing_ok=True)
            initial = (None,) * len(flags)
            our_teardown_flags = False

        def wait_cancellable(delay):
            end = time.monotonic() + delay
            while True:
                check_fatal(deep=False)
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return
                if cancel.wait(min(0.05, remaining)):
                    raise _Stop(stop_label, code="cancelled", category="")

        def verify_worker_and_read_seq(*, require_unchanged=True):
            info = bot.call_worker("status", timeout=.2)
            if not isinstance(info, dict):
                raise _Stop("입력 워커 상태 응답이 올바르지 않습니다.", code="worker_status_error", category="worker")
            if info.get("emergencyStopped") or info.get("error") == "EMERGENCY_STOPPED":
                raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 확인에 실패했습니다.",
                code="worker_status_error",
                category="worker",
                detail=str(info.get("error") or ""),
            )
            _require(
                info.get("ok") is True and session is not None and session.worker is not None
                and info.get("pid") == session.worker.pid and info.get("emergencyStopped") is False,
                "입력 워커가 중단되어 복구합니다.",
                code="worker_stopped",
                category="worker",
            )
            seq = (info.get("userInputSeq"), info.get("userMouseTouchSeq"))
            _require(
                all(type(n) is int and n >= 0 for n in seq),
                "입력 워커 입력 순번을 확인할 수 없습니다.",
                code="worker_seq_invalid",
                category="worker",
            )
            if require_unchanged and user_seq is not None and seq != user_seq:
                raise _Stop("사용자 입력이 감지되어 대기합니다.", code="user_input", category="guard")
            return seq

        def wait_for_focus_initial():
            nonlocal target, startup_activate_done
            diag.stage("focus", "게임 창 전환 및 마우스 해제 대기")
            found = demo._foreground_game()
            activated = False
            was_iconic = False
            if found is None:
                game = controller.game_target()
                if not game:
                    raise demo._End("no_game")
                was_iconic = _is_window_iconic(game[0])
                check(allow_mouse_release=True)
                startup_activate_done = True
                try:
                    found = _activate_game(controller)
                    activated = True
                except psutil.Error:
                    raise demo._End("target_changed")
                except demo._End as exc:
                    if str(exc) == "focus_failed":
                        raise _Stop(
                            "다른 창이 활성화되어 POE2 전환을 기다립니다.",
                            code="focus_waiting_unrelated",
                            category="focus",
                        )
                    raise
            else:
                startup_activate_done = True
            target = found
            hwnd, pid, _ = found
            if demo._target(found) != found or _mouse_down():
                status(f"{mode_label} 게임 창 전환과 마우스 해제를 기다립니다.")
            post_restore_done = False
            deadline = time.monotonic() + 10
            while True:
                check(allow_mouse_release=True)
                if controller.game_target() != (hwnd, pid):
                    raise demo._End("target_changed")
                if (
                    activated
                    and was_iconic
                    and not post_restore_done
                    and not _is_window_iconic(hwnd)
                    and demo._target(found) != found
                    and _app_owns_foreground()
                ):
                    post_restore_done = True
                    _restore_after_unminimize(controller, hwnd)
                if demo._target(found) == found and not _mouse_down():
                    diag.stage_ok("focus", detail="자동 전환" if activated else "이미 활성")
                    return
                if time.monotonic() >= deadline:
                    if demo._target(found) != found:
                        raise _Stop(
                            "POE2 게임 창 활성화를 기다립니다.",
                            code="focus_failed",
                            category="focus",
                        )
                    raise _Stop(
                        "마우스 입력이 해제되기를 기다립니다.",
                        code="mouse_held",
                        category="guard",
                    )
                cancel.wait(.05)

        def wait_for_focus_passive():
            nonlocal target
            game = controller.game_target()
            if not game:
                raise demo._End("no_game")
            if target is not None:
                if game != (target[0], target[1]):
                    raise demo._End("target_changed")
                if demo._target(target) != target:
                    raise _Stop("게임 창 포커스 복귀를 기다립니다.", code="focus_lost", category="focus")
            else:
                fg = demo._foreground_game()
                if fg is None:
                    raise _Stop("POE2 게임 창 전환을 기다립니다.", code="focus_waiting_unrelated", category="focus")
                target = fg
            if _mouse_down() or _modifier_down():
                raise _Stop("사용자 입력이 해제되기를 기다립니다.", code="hands_off", category="guard")
            try:
                demo._guard()
            except demo._End:
                if demo._down(27):
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
                raise _Stop("메뉴 또는 보호 키가 해제되기를 기다립니다.", code="menu_or_edit", category="guard")

        def ensure_session_and_overlay(hwnd, pid, guard_fn):
            nonlocal session, overlay, user_seq
            if session is not None:
                guard_fn()
                _require(
                    _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid),
                    "오버레이 하트비트가 끊겨 복구합니다.",
                    code="overlay_unhealthy",
                    category="overlay",
                )
                user_seq = verify_worker_and_read_seq(require_unchanged=False)
                return

            clean_zero_flags()
            guard_fn()
            diag.stage("worker", "입력 워커 시작")
            session = controller.Session(queue.Queue())
            threading.Thread(target=session.watch_escape, daemon=True).start()
            _require(
                session.start_worker(hwnd, pid),
                "입력 워커를 시작하지 못해 복구합니다.",
                code="worker_start_failed",
                category="worker",
            )
            info = bot.call_worker("status")
            if not isinstance(info, dict):
                raise _Stop("입력 워커 상태 응답이 올바르지 않습니다.", code="worker_status_error", category="worker")
            if info.get("emergencyStopped") or info.get("error") == "EMERGENCY_STOPPED":
                raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 응답에 오류가 있어 복구합니다.",
                code="worker_status_error",
                category="worker",
                detail=str(info.get("error") or ""),
            )
            _require(
                info.get("ok") is True and info.get("pid") == session.worker.pid
                and info.get("emergencyStopped") is False,
                "입력 워커 상태를 확인할 수 없어 복구합니다.",
                code="worker_status_invalid",
                category="worker",
            )
            seq = (info.get("userInputSeq"), info.get("userMouseTouchSeq"))
            _require(
                all(type(n) is int and n >= 0 for n in seq),
                "입력 워커 입력 순번을 확인할 수 없어 복구합니다.",
                code="worker_seq_invalid",
                category="worker",
            )
            user_seq = seq
            diag.stage_ok("worker")

            diag.stage("overlay", "오버레이 연결")
            overlay = session.spawn(controller.command("overlay"))
            session.children.append(overlay)
            deadline = time.monotonic() + 5
            while not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid):
                guard_fn()
                _require(
                    time.monotonic() < deadline,
                    "오버레이 하트비트 대기 시간이 초과되어 복구합니다.",
                    code="overlay_timeout",
                    category="overlay",
                )
                cancel.wait(.05)
            diag.stage_ok("overlay")

        consecutive_recoveries = 0
        had_recovery = False
        clicks = _ClickGate()

        while not cancel.is_set():
            try:
                clear_transient_lost()
                check_fatal(deep=had_recovery)
                if not startup_activate_done:
                    wait_for_focus_initial()
                else:
                    wait_for_focus_passive()

                hwnd, pid, _ = target

                def foreground():
                    if not cancel.is_set() and not lost.is_set() and demo._target(target) == target:
                        return hwnd
                    if not cancel.is_set() and not lost.is_set():
                        record_lost("게임 창 포커스가 해제되어 대기합니다.", "focus_lost", "focus")
                    lost.set()
                    return 0

                def guard():
                    check()
                    _require(
                        foreground(),
                        "게임 창 포커스가 해제되어 대기합니다.",
                        code="focus_lost",
                        category="focus",
                    )
                    _require(
                        controller.game_target() == (hwnd, pid),
                        "게임 창 대상이 변경되어 중지했습니다.",
                        code="target_changed",
                        category="focus",
                    )

                ensure_session_and_overlay(hwnd, pid, guard)
                if had_recovery:
                    predictor.reset()
                    clicks.reset_pair()
                    if isinstance(getattr(feedback, "epoch", None), int):
                        feedback.epoch += 1
                    had_recovery = False

                if source is None:
                    source = demo.GameFrames(foreground, itertools.count(1).__next__)
                    source.start()

                diag.stage("running", "플레이 실행")
                diag.mark_running()
                after = None

                while not cancel.is_set():
                    guard()
                    rect = demo._client(hwnd)
                    shot, image = source.read(timeout=.3, after=after)
                    _capture_ok(shot, hwnd, after)
                    after = shot["captureStart"]
                    frame, _ = demo._crop(shot, image, rect)
                    _require(
                        frame.shape == (576, 960, 3) and frame.dtype == "uint8",
                        "게임 화면 프레임 형식이 올바르지 않습니다.",
                        code="invalid_frame_shape",
                        category="guard",
                    )
                    demo._check_screen(bot, frame)
                    guard()
                    _require(
                        rect == demo._client(hwnd),
                        "게임 창 크기가 변경되어 다시 확인합니다.",
                        code="client_rect_changed",
                        category="focus",
                    )
                    diag.record_frame()
                    sample = dict(pid=os.getpid(), running=True, mode="vision", frameId=shot["frameId"])
                    verify_worker_and_read_seq(require_unchanged=True)
                    if 0 <= time.monotonic() - after <= .16:
                        feedback.offer(frame, after)
                    _write_json_retry(
                        bot,
                        bot.STREAM_STATUS_FILE,
                        dict(sample, ts=time.time()),
                        cancel,
                        code="stream_status_write_failed",
                        message="스트림 상태 파일 갱신에 실패해 복구합니다.",
                        category="worker",
                    )
                    prediction = _predict(predictor, frame)
                    diag.record_prediction()
                    guard()
                    if rect != demo._client(hwnd):
                        raise _Stop("게임 창 크기가 변경되어 다시 확인합니다.", code="client_rect_changed", category="focus")
                    if not (0 <= time.monotonic() - after < .4):
                        diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                        continue
                    status(f"{mode_label}  {prediction['keys']}  {prediction['cursor']}  {prediction['confidence']:.0%}")
                    consecutive_recoveries = 0
                    guard()
                    if not (0 <= time.monotonic() - after < .4):
                        diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                        continue
                    _write_json_retry(
                        bot,
                        bot.STATUS_FILE,
                        sample,
                        cancel,
                        code="status_write_failed",
                        message="상태 파일 갱신에 실패해 복구합니다.",
                        category="worker",
                    )
                    shot["client"] = rect

                    target_pixel = _point(prediction, shot, frame)
                    keys = prediction["keys"]
                    raw_drop = _drop_reason(prediction, shot, frame, bindings) if callable(_drop_reason) else ""
                    drop = raw_drop if isinstance(raw_drop, str) else ""
                    if target_pixel and keys == []:
                        clicks.accept(None, None)
                        diag.record_drop(drop or "empty_keys")
                        continue
                    plan = _plan(keys, bindings, target_pixel) if target_pixel else None
                    if not target_pixel or not plan or drop:
                        clicks.reset_pair()
                        diag.record_drop(drop or ("invalid_point" if not target_pixel else "invalid_plan"))
                        continue
                    left, top, width, height = rect
                    aim = (
                        round((target_pixel["x"] - left) * 960 / width),
                        round((target_pixel["y"] - top) * 576 / height),
                    )
                    button = next((k for k in keys if k in ("mouse_left", "mouse_right")), None)
                    if not clicks.accept(button, aim):
                        diag.record_drop("click_gate")
                        continue

                    walk_only = callable(_is_walk_only) and (_is_walk_only(keys) is True)
                    plan_walk_only = (
                        not isinstance(plan, (list, tuple))
                        or all(isinstance(item, (list, tuple)) and item and item[0] == "walk_pulse" for item in plan)
                    )
                    skip_aim = walk_only and plan_walk_only

                    latest = after
                    sent = []
                    followups = []
                    before = None
                    last_screen = None
                    completed = None
                    aim_checked = False
                    veto_hit = False
                    cooldown_hit = False

                    def allow():
                        nonlocal latest, last_screen, aim_checked, veto_hit
                        try:
                            guard()
                            latest = max(latest, time.monotonic())
                            current, pixels = source.read(timeout=.12, after=latest)
                            _capture_ok(current, hwnd, latest)
                            latest = current["captureStart"]
                            screen, _ = demo._crop(current, pixels, rect)
                            _require(
                                screen.shape == (576, 960, 3) and screen.dtype == "uint8",
                                "최신 프레임 형식이 올바르지 않습니다.",
                                code="invalid_frame_shape",
                                category="guard",
                            )
                            demo._check_screen(bot, screen)
                            if panel_veto is not None:
                                _require(
                                    not panel_veto(screen),
                                    "안전 패널 감지로 대기합니다.",
                                    code="panel_veto",
                                    category="guard",
                                )
                            if skip_aim:
                                aim_checked = False
                            else:
                                _clear_aim(bot, screen, aim)
                                aim_checked = True
                            _verify_attacks(screen, prediction["keys"], slots)
                            _require(
                                _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid),
                                "오버레이 하트비트가 끊겨 복구합니다.",
                                code="overlay_unhealthy",
                                category="overlay",
                            )
                            for path, stamp, err_code in (
                                (bot.STATUS_FILE, "updatedAt", "status_unhealthy"),
                                (bot.STREAM_STATUS_FILE, "ts", "stream_status_unhealthy"),
                            ):
                                _require(
                                    _healthy(read, path, os.getpid(), stamp),
                                    "세션 상태 하트비트를 확인할 수 없어 복구합니다.",
                                    code=err_code,
                                    category="worker",
                                )
                                _require(
                                    read(path).get("frameId") == shot["frameId"],
                                    "세션 프레임 동기화가 어긋나 복구합니다.",
                                    code="status_frame_mismatch",
                                    category="worker",
                                )
                            guard()
                            verify_worker_and_read_seq(require_unchanged=True)
                            _capture_ok(current, hwnd, None)
                            _require(
                                rect == demo._client(hwnd),
                                "게임 창 크기가 변경되어 입력을 보류합니다.",
                                code="client_rect_changed",
                                category="focus",
                            )
                            _require(
                                0 <= time.monotonic() - after < .4,
                                "입력 직전 프레임이 지연되어 입력을 보류합니다.",
                                code="action_stale",
                                category="guard",
                            )
                            last_screen = (screen, latest)
                            return True
                        except _Stop as exc:
                            if exc.code in _PER_ACTION_VETO_CODES:
                                veto_hit = True
                                diag.record_veto(exc.code, str(exc), exc.detail)
                                return False
                            record_lost(str(exc), exc.code, exc.category, exc.detail)
                            raise
                        except demo._End as exc:
                            code, category, detail_msg = _end_message_and_category(exc)
                            record_lost(detail_msg, code, category, getattr(exc, "detail", ""))
                            raise
                        except Exception as exc:
                            record_lost(f"입력 검증 오류로 복구합니다 ({type(exc).__name__})", "guard_error", "guard")
                            raise

                    def worker(action, params):
                        nonlocal before, completed, veto_hit, cooldown_hit
                        try:
                            if not aim_checked and action != "walk_pulse":
                                _require(
                                    last_screen is not None,
                                    "조준 확인을 위한 최신 프레임이 없어 입력을 보류합니다.",
                                    code="action_stale",
                                    category="guard",
                                )
                                _clear_aim(bot, last_screen[0], aim)
                            if action == "click":
                                _require(
                                    rect == demo._client(hwnd),
                                    "게임 창 크기가 변경되어 클릭을 취소합니다.",
                                    code="client_rect_changed",
                                    category="focus",
                                )
                                guard()
                            result = _dispatch(bot.call_worker, lost, action, params)
                        except _Stop as exc:
                            if exc.code in _PER_ACTION_VETO_CODES:
                                veto_hit = True
                                clear_transient_lost()
                                diag.record_veto(exc.code, str(exc), exc.detail)
                                return {"ok": False, "vetoed": exc.code}
                            record_lost(str(exc), exc.code, exc.category, exc.detail)
                            raise
                        if _is_cooldown_result(result):
                            cooldown_hit = True
                            diag.record_drop("cooldown")
                            return result
                        diag.record_input(action)
                        labels = (
                            ["mouse_left"] if action == "click" and params["button"] == "left"
                            else executed(action, params, bindings)
                        )
                        if labels:
                            completed = time.monotonic()
                            if before is None:
                                before = last_screen
                            else:
                                followups.append(last_screen)
                            sent.extend(labels)
                        return result

                    success = actions.step(
                        prediction,
                        shot=shot,
                        frame=frame,
                        bindings=bindings,
                        allow=allow,
                        worker=worker,
                    )
                    guard()
                    if not success and not cooldown_hit and not veto_hit:
                        step_reason = getattr(actions, "last_drop_reason", "")
                        diag.record_drop(step_reason if isinstance(step_reason, str) and step_reason else "cooldown")
                    if success and sent and before is not None:
                        cursor = [(target_pixel["x"] - left) / width, (target_pixel["y"] - top) / height]
                        feedback.offer(*before, completed, sent, cursor)
                        for observation in followups:
                            feedback.offer(*observation)
                    after = latest
            except (_Stop, demo._End) as exc:
                if isinstance(exc, _Stop):
                    code, category, msg, detail = exc.code, exc.category, str(exc), exc.detail
                else:
                    code, category, msg = _end_message_and_category(exc)
                    detail = getattr(exc, "detail", "")

                if code in _STICKY_STOP_CODES or code in _FATAL_CODES or sticky_stop[0] is not None:
                    if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                        s_msg, s_code, s_cat, s_det = sticky_stop[0]
                        raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)
                    raise

                had_recovery = True
                consecutive_recoveries += 1
                needs_restart = code in _RESTART_SESSION_CODES
                needs_source_reset = needs_restart or code in ("capture_native_fatal", "capture_failed", "capture_no_frame", "frame_timeout")
                teardown_runtime(close_session=needs_restart, close_source=needs_source_reset, release=True)

                if sticky_stop[0] is not None:
                    s_msg, s_code, s_cat, s_det = sticky_stop[0]
                    raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)

                waiting = code in _WAIT_CODES
                retries = diag.record_recovery(code, msg, category=category, detail=detail, waiting=waiting)
                delay = _backoff_delay(consecutive_recoveries, cap=4.0 if needs_restart else 2.0)
                if waiting:
                    status(f"{mode_label} 대기 중 ({msg}, 재시도 {retries}회, Esc로 정지)")
                else:
                    status(f"{mode_label} 복구 중 ({msg}, {delay:.1f}초 후 재시도 {retries}회, Esc로 정지)")
                wait_cancellable(delay)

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
