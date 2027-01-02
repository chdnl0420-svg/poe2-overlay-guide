"""One explicit screen-policy session. Never start the legacy play loop."""
from collections import deque
from copy import deepcopy
import configparser
import ctypes
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import stat
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

from . import demo_recording as demo

try:
    from . import play_goal as _play_goal_mod
except ImportError:
    _play_goal_mod = None

try:
    from .vision_atlas_mapping import (
        scan_inventory_slots_summary as _scan_inventory_slots_summary,
    )
except ImportError:
    _scan_inventory_slots_summary = None

try:
    from .vision_currency_counter import (
        CurrencyCounter as _CurrencyCounter,
    )
except ImportError:
    _CurrencyCounter = None
try:
    from .vision_performance_events import (
        VisionPerformanceEventCollector as _VisionPerformanceEventCollector,
        make_evidence_id as _make_perf_evidence_id,
    )
except ImportError:
    _VisionPerformanceEventCollector = None
    _make_perf_evidence_id = None


def _should_allow_score_hub_static_frozen_screen(
    live_snap,
    *,
    score_run,
    zone_kind: str,
    frame,
    zone: str = "",
    now: float = 0.0,
    raw=None,
) -> bool:
    if live_snap is None or score_run is None or zone_kind not in ("hideout", "town"):
        return False
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return False
    state_val = getattr(live_snap.state, "value", str(live_snap.state))
    if not (
        state_val == "frozen_screen"
        and live_snap.reason_code == "frozen_world"
        and live_snap.safe_for_window_calls
    ):
        return False
    checker = getattr(score_run, "has_static_hub_ui", None)
    if not callable(checker):
        return False
    return bool(checker(frame, zone_kind, zone=zone, now=now, raw=raw))


def _write_atlas_worker_heartbeats(
    bot,
    sample,
    cancel,
    *,
    stop_label,
    mode_label,
    now=None,
):
    """Keep both reflex_bot_status.json (updatedAt) and continuous_stream_status.json (ts) fresh for game_worker.ps1 CanMove()."""
    now_hb = float(time.time() if now is None else now)
    _write_json_retry(
        bot,
        bot.STATUS_FILE,
        dict(sample, updatedAt=now_hb),
        cancel,
        code="status_write_failed",
        message="상태 파일 갱신에 실패해 복구합니다.",
        category="worker",
        stop_label=stop_label,
        mode_label=mode_label,
    )
    _write_json_retry(
        bot,
        bot.STREAM_STATUS_FILE,
        dict(sample, ts=now_hb),
        cancel,
        code="stream_status_write_failed",
        message="스트림 상태 파일 갱신에 실패해 복구합니다.",
        category="worker",
        stop_label=stop_label,
        mode_label=mode_label,
    )
    return now_hb


def _refresh_worker_heartbeats_if_due(
    bot,
    sample,
    cancel,
    *,
    last_hb_mono,
    now_mono=None,
    min_interval_sec=0.45,
    stop_label="",
    mode_label="",
    writer=None,
):
    if sample is None:
        return last_hb_mono
    now_m = float(time.monotonic() if now_mono is None else now_mono)
    if (now_m - float(last_hb_mono)) < float(min_interval_sec):
        return last_hb_mono
    fn = _write_atlas_worker_heartbeats if writer is None else writer
    fn(
        bot,
        sample,
        cancel,
        stop_label=stop_label,
        mode_label=mode_label,
        now=time.time(),
    )
    return now_m


_lock = threading.Lock()
_current_diag = threading.local()
_MOUSE_KEYS = (1, 2, 4, 5, 6)
_MODIFIER_KEYS = (16, 17, 18, 91, 92, *range(160, 166))
_DIAG_FILENAME = "vision_session_status.json"
_HISTORY_DIRNAME = "vision_session_history"
_HISTORY_SCHEMA_VERSION = 1
_HISTORY_MAX_FILES = 50
_HISTORY_MAX_TOTAL_BYTES = 1024 * 1024
_HISTORY_MAX_RECORD_BYTES = 32 * 1024
_HISTORY_LEGACY_MAX_READ_BYTES = 256 * 1024
_HISTORY_VERSION_MAX_READ_BYTES = 8 * 1024
_HISTORY_MAX_ACTION_EVENTS = 64
_HISTORY_MAX_ACTION_TYPES = 16
_HISTORY_MAX_RECOVERY_EVENTS = 24
_HISTORY_MAX_DROP_REASONS = 16
_HISTORY_MAX_QUEUE_ITEMS = 128
_HISTORY_FLUSH_INTERVAL_SEC = 1.0
_HISTORY_INPUT_QUIET_SEC = 0.25
_HISTORY_MAX_DIRTY_SEC = 5.0
_HISTORY_IDLE_EXIT_SEC = 0.5
_SESSION_SEQ = itertools.count(1)
_SESSION_ID_RE = re.compile(r"^session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}$")
_OWNED_HISTORY_FILE_RE = re.compile(
    r"^(?:session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}|legacy_[0-9a-f]{16})\.json$"
)
_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)
_VERSION_RE = re.compile(r"^\d+(?:\.\d+){1,3}(?:[-+][0-9A-Za-z._-]{1,16})?$")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{8,64}$")
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_DISPATCH_ACTIONS = frozenset({"mouse_curve", "press_key", "walk_pulse", "click", "vision_hold", "vision_release", "game_panel", "market_text"})
_CANONICAL_DIRECTIONS = frozenset({
    "",
    "up",
    "down",
    "left",
    "right",
    "up+left",
    "up+right",
    "down+left",
    "down+right",
})
_APPROVED_CHANNEL_KEYS = frozenset(
    ch for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in "WASDXIC"
)
_VISION_HOLD_LEASE_MS = 350
_HEX_LOWER_CHARS = frozenset("0123456789abcdef")
_ALLOWED_MODES = frozenset({"practice", "regular", "preview"})
_ALLOWED_STATES = frozenset(
    {"starting", "running", "waiting", "recovering", "stopped", "failed", "interrupted"}
)
_ALLOWED_STAGES = frozenset(
    {"preflight", "bindings", "flags", "model", "focus", "worker", "overlay", "running"}
)
_ALLOWED_STAGE_STATUSES = frozenset(
    {"started", "ok", "waiting", "recovering", "failed", "cancelled"}
)
_ALLOWED_CANCEL_VALUES = frozenset({"", "escape", "manual_stop", "app_close", "unknown"})
_BLOCKED_SECRET_SUBSTRINGS = (
    "aiza",
    "bearer",
    "token",
    "data_image",
    "data:image",
    "base64",
    "password",
    "passwd",
    "secret",
    "cookie",
    "api_key",
    "apikey",
    "wasd_action_keys",
    "authorization",
    "sk-",
    "sk_",
    "ghp_",
    "github_pat",
)
_LEGACY_STATUS_MARKERS = (
    "mode",
    "state",
    "stage",
    "started_at",
    "ended_at",
    "updated_at",
    "inputs",
    "reason_code",
)
_FAILURE_CATEGORIES = ("focus", "bindings", "worker", "overlay", "guard")
_ALLOWED_FAILURE_CATEGORIES = frozenset(_FAILURE_CATEGORIES)
_END_META = {
    "no_game": ("focus", "POE2를 실행하고 캐릭터로 접속한 뒤 다시 시작하세요."),
    "game_unavailable": ("focus", "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다."),
    "window_replaced": ("focus", "게임 창이 변경되어 새 창으로 다시 연결합니다."),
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
_KNOWN_CANCEL_REASONS = frozenset({"escape", "manual_stop", "app_close"})
_ACTION_KEY_RE = re.compile(r"^(?:move_(?:up|down|left|right)|mouse_(?:left|right|middle|x1|x2)|dodge|skill_(?:[1-9]|1[0-2]))$")
_MAX_PER_KEY_STATS = 8
_STICKY_STOP_CODES = frozenset({
    "cancelled",
    "manual_stop",
    "app_close",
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
    "right_exec_veto",
    "equipped_danger_zone_blocked",
    "destroy_confirm_blocked",
})
_RESTART_SESSION_CODES = frozenset({
    "game_unavailable",
    "window_replaced",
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
    "session_stall",
})
_WAIT_CODES = frozenset({
    "game_unavailable",
    "window_replaced",
    "focus_lost",
    "focus_failed",
    "focus_timeout",
    "focus_waiting_unrelated",
    "mouse_held",
    "hands_off",
    "modifier_held",
    "user_input",
    "menu_or_edit",
    "unsafe_screen",
    "panel_veto",
    "game_hung",
    "frozen_screen",
    "liveness_recovering",
})
_ALLOWED_LIVENESS_STATES = frozenset({
    "healthy",
    "healthy_idle",
    "recovering",
    "frozen_screen",
    "game_hung",
    "no_frame",
})
_CLIENT_LOG_CANDIDATES = (
    r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
    r"C:\Kakaogames\Path of Exile2\logs\LatestClient.txt",
    r"C:\Daum Games\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\DaumGames\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
    r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
)
_MAX_DIAG_KEYS = 12
_MAX_GATE_REASONS = 16
_STATUS_MAX_RECENT_ACTIONS = 8
_STATIC_FRAME_DIFF_THRESHOLD = 2.0
_LEFT_PROGRESS_PIXEL_DIFF = 12
_LEFT_PROGRESS_MEAN_DIFF = 4.0
_LEFT_PROGRESS_CHANGED_RATIO = 0.12
_LEFT_PROGRESS_SUSTAINED_FRAMES = 2
_LEFT_PROGRESS_ACTION_COUNT = 2
_STATUS_REPEAT_INTERVAL_SEC = 1.0
_STATUS_IDLE_CHANGE_INTERVAL_SEC = 0.6
_ZONE_LOG_INITIAL_TAIL_BYTES = 524_288
_ZONE_LOG_EXPANDED_TAIL_BYTES = 4_194_304
_ZONE_LOG_MAX_BACKSCAN_BYTES = 16_777_216
_ZONE_LOG_MAX_READ_BYTES = 131_072
_ZONE_LOG_MAX_CARRY_BYTES = 8192
_ZONE_LOG_HEAD_BYTES = 256
_ZONE_LOG_POLL_INTERVAL_SEC = 0.5
_ZONE_LOG_REDISCOVER_INTERVAL_SEC = 5.0
_ZONE_CREATE_TIME_TOLERANCE_SEC = 5.0
_ZONE_MAX_FUTURE_SKEW_SEC = 300.0
_NO_CLICK_RELEASE_FRAMES = 2
_MAX_STATIC_LEFT_CLICKS = 1
_MAX_STATIC_RIGHT_CLICKS = 4
_SHORT_NO_FRAME_MAX_STREAK = 3
_SHORT_NO_FRAME_MAX_SEC = 1.2
_SHORT_NO_FRAME_RETRY_DELAY = 0.03
_MOVE_KEYS = frozenset({"move_up", "move_down", "move_left", "move_right"})
_POE2_TOWN_ZONES = (
    "클리어펠 야영지",
    "clearfell encampment",
    "아르듀라 카라반",
    "아르듀라 대상",
    "아르두라 카라반",
    "아르두라 대상",
    "ardura caravan",
    "the ardura caravan",
    "지구라트 야영지",
    "ziggurat encampment",
    "킹스마치",
    "kingsmarch",
    "지구라트 피난처",
    "ziggurat refuge",
    "the ziggurat refuge",
)
_ZONE_NON_AREA_RE = re.compile(
    r"^(?:\([^)]*\)|null|none|unknown|\d+장|act\s*\d+|엔드게임|endgame|아틀라스|atlas|world|loading|login|title|credits|select|character(?:\s*select(?:ion)?)?|캐릭터\s*선택|로그인|로딩)$",
    re.IGNORECASE,
)
_ZONE_HUB_CODE_RE = re.compile(
    r"(?:^|_)(?:town|encampment|caravan|refuge|kingsmarch|hub)(?:$|_|\d)|town$",
    re.IGNORECASE,
)
_ZONE_LOG_HEADER_RE = re.compile(
    r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?:\S+\s+){0,3}"
    r"\[(?P<level>CRIT|ERROR|WARN|INFO|DEBUG)\s+(?:KakaoClient|Client)\s+(?P<pid>\d+)\]\s+"
    r"(?P<body>[^\r\n]{1,512})$"
)
_ZONE_AREA_GEN_RE = re.compile(
    r'^Generating\s+level\s+\d+\s+area\s+"([^"\r\n]{1,96})"\s+with\s+seed\s+(\d{1,20})\b',
    re.IGNORECASE,
)
_ZONE_AREA_LEVEL_RE = re.compile(r'^Generating\s+level\s+(\d+)\s+area\b', re.IGNORECASE)
_ZONE_SCENE_RE = re.compile(r"^\[SCENE\]\s+Set Source\s+\[([^\]\r\n]{1,96})\]\s*$", re.IGNORECASE)
_ZONE_ATLAS_DISABLE_RE = re.compile(r"^Atlas input suspension DISABLED\s*$", re.IGNORECASE)
_ZONE_DEAD_PORTAL_KO_RE = re.compile(r"^:\s*오류\s*발생:\s*죽은\s*후에는\s*이\s*지역에\s*다시\s*들어갈\s*수\s*없습니다")
_ZONE_DEAD_PORTAL_EN_RE = re.compile(r"^:\s*Error:\s*Failed to join instance because:.*reenter this area after dying", re.IGNORECASE)
_ZONE_LOADING_RE = re.compile(r"^\[LOADING SCREEN\]\s+\(([^)\r\n]{1,96})\)\s+Duration\s*=", re.IGNORECASE)
_ZONE_ENTER_KO_RE = re.compile(
    r"^:\s*([^:@#%$<>\r\n]{1,96}?)(?:에|으로)\s*(?:진입했습니다|들어왔습니다|입장했습니다)\.?\s*$"
)
_ZONE_ENTER_EN_RE = re.compile(
    r"^:\s*You have entered\s+([^:@#%$<>\r\n]{1,96}?)\.?\s*$",
    re.IGNORECASE,
)
_ZONE_DEATH_KO_RE = re.compile(r"^:\s*.+?\s*님이\s*사망했습니다\.?\s*$")
_ZONE_DEATH_EN_RE = re.compile(r"^:\s*.+?\s+has\s+been\s+slain\.?\s*$", re.IGNORECASE)


def _is_verified_player_death(body):
    if not isinstance(body, str):
        return False
    text = body.strip()
    return bool(_ZONE_DEATH_KO_RE.match(text) or _ZONE_DEATH_EN_RE.match(text))


_REVIVE_ALLOWED_DETAILS = frozenset({"사망 화면", "생명력 확인 실패", "HUD 미감지", ""})


def _allow_auto_revive_click(
    *,
    practice: bool,
    detail: str,
    zone_kind: str = "",
    hp_ratio: Optional[float] = None,
) -> bool:
    """Allow automatic revive click only on genuine death screens in combat/field zones (never in hub or while alive)."""
    _ = practice
    if zone_kind in ("hideout", "town"):
        return False
    if hp_ratio is not None and float(hp_ratio) > 0.05:
        return False
    return str(detail or "") in _REVIVE_ALLOWED_DETAILS


def _action_stale_limit_sec(*, mouse_curve_dispatched: bool) -> float:
    """Allow follow-up attack dispatch after an in-step mouse_curve without false action_stale drops."""
    return 0.85 if mouse_curve_dispatched else 0.40


def _should_reset_capture_source(
    code: str,
    consecutive_recoveries: int,
    *,
    needs_restart: bool,
) -> bool:
    """Only reset WGC capture source on genuine capture/geometry failures; never tear down healthy stream on unsafe_screen."""
    if needs_restart:
        return True
    if code == "unsafe_screen":
        return False
    if code == "capture_no_frame":
        return int(consecutive_recoveries) >= 3
    return code in (
        "capture_native_fatal",
        "capture_failed",
        "capture_hwnd_mismatch",
        "capture_crop_fallback",
        "capture_invalid_stamp",
        "frame_timeout",
    )


def _frame_visual_sig(frame):
    if not hasattr(frame, "shape") or frame.shape != (576, 960, 3):
        return None
    try:
        right = frame[40:440:16, 440:920:16].reshape(-1, 3).copy()
        top_left = frame[40:240:16, 80:440:16].reshape(-1, 3).copy()
        return (right, top_left)
    except Exception:
        return None


def _frame_sig_metrics(sig_a, sig_b):
    if sig_a is None or sig_b is None:
        return None, None
    try:
        import numpy as np
        d0 = np.abs(sig_a[0].astype(np.int16) - sig_b[0].astype(np.int16))
        d1 = np.abs(sig_a[1].astype(np.int16) - sig_b[1].astype(np.int16))
        count = int(d0.size + d1.size)
        if not count:
            return 0.0, 0.0
        mean_diff = float(d0.sum() + d1.sum()) / count
        p0 = d0.max(axis=-1)
        p1 = d1.max(axis=-1)
        total_px = int(p0.size + p1.size)
        changed_px = int((p0 >= _LEFT_PROGRESS_PIXEL_DIFF).sum() + (p1 >= _LEFT_PROGRESS_PIXEL_DIFF).sum())
        changed_ratio = float(changed_px) / total_px if total_px else 0.0
        return mean_diff, changed_ratio
    except Exception:
        return None, None


def _frame_sig_diff(sig_a, sig_b):
    mean_diff, _ = _frame_sig_metrics(sig_a, sig_b)
    return mean_diff


def _classify_zone(raw_zone):
    if not isinstance(raw_zone, str):
        return "unknown", ""
    cleaned = " ".join(raw_zone.strip().strip("\"'").rstrip(".").split())
    if not cleaned or len(cleaned) > 96:
        return "unknown", ""
    if any(ch in cleaned for ch in ("\r", "\n", "\t", "\\", "/")):
        return "unknown", ""
    low = cleaned.lower()
    if _ZONE_NON_AREA_RE.fullmatch(low):
        return "unknown", ""
    if "hideout" in low or "은신처" in low:
        return "hideout", low
    if any(town in low for town in _POE2_TOWN_ZONES) or _ZONE_HUB_CODE_RE.search(low):
        return "town", low
    return "combat", low


def _hub_wait_text(mode_label, zone_kind):
    if zone_kind == "hideout":
        return f"{mode_label} · 은신처: 목적지 없음, 이동 대기"
    if zone_kind == "town":
        return f"{mode_label} · 마을: 목적지 없음, 이동 대기"
    return ""


def _summarize_direction_ko(keys):
    key_set = set(keys)
    up = "move_up" in key_set
    down = "move_down" in key_set
    left = "move_left" in key_set
    right = "move_right" in key_set
    if up and left:
        return "왼쪽 위"
    if up and right:
        return "오른쪽 위"
    if down and left:
        return "왼쪽 아래"
    if down and right:
        return "오른쪽 아래"
    if up:
        return "위쪽"
    if down:
        return "아래쪽"
    if left:
        return "왼쪽"
    if right:
        return "오른쪽"
    return ""


def _summarize_action_ko(keys):
    if not isinstance(keys, (list, tuple)) or not keys:
        return "화면 감시 중: 행동 대기"
    key_set = {k for k in keys if isinstance(k, str)}
    has_move = any(k in _MOVE_KEYS for k in key_set)
    has_dodge = "dodge" in key_set
    has_right = "mouse_right" in key_set
    has_left = "mouse_left" in key_set
    has_skill = any(k.startswith("skill_") for k in key_set)
    if has_dodge:
        return "회피 이동" if has_move else "회피 구르기"
    if has_right:
        return "이동 공격" if has_move else "원거리 공격"
    if has_skill:
        return "이동 스킬 사용" if has_move else "스킬 사용"
    if has_move:
        direction = _summarize_direction_ko(key_set)
        return f"{direction} 이동" if direction else "이동 중"
    if has_left:
        return "지점 이동 클릭"
    return "화면 감시 중: 행동 대기"


class _StatusEmitter:
    def __init__(self, callback):
        self._callback = callback
        self._last_msg = ""
        self._last_kind = ""
        self._last_mono = None

    def emit(self, msg, *, kind="idle", force=False):
        if not isinstance(msg, str) or not msg:
            return False
        now = time.monotonic()
        if not force:
            if msg == self._last_msg:
                if self._last_mono is not None and (now - self._last_mono) < _STATUS_REPEAT_INTERVAL_SEC:
                    return False
            elif kind == "idle" and self._last_kind in ("idle", "hub_idle"):
                if self._last_mono is not None and (now - self._last_mono) < _STATUS_IDLE_CHANGE_INTERVAL_SEC:
                    return False
        self._callback(msg)
        self._last_msg = msg
        self._last_kind = kind
        self._last_mono = now
        return True


def _parse_zone_log_epoch(ts_text):
    try:
        return datetime.strptime(ts_text, "%Y/%m/%d %H:%M:%S").timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def _extract_verified_area_transition(body):
    if not body or body[0] in ("#", "$", "@", "%", "&", "<"):
        return None
    val = None
    for rx in (_ZONE_AREA_GEN_RE, _ZONE_SCENE_RE, _ZONE_LOADING_RE):
        m = rx.match(body)
        if m is not None:
            val = m.group(1)
            break
    if val is None and body.startswith(":"):
        if "님이 " in body or "has joined the area" in body.lower():
            return None
        for rx in (_ZONE_ENTER_KO_RE, _ZONE_ENTER_EN_RE):
            m = rx.match(body)
            if m is not None:
                val = m.group(1)
                break
    if val is None:
        return None
    norm = " ".join(val.strip().strip("\"'").rstrip(".").split()).lower()
    if not norm or _ZONE_NON_AREA_RE.fullmatch(norm):
        return None
    return val


class _ZoneTracker:
    def __init__(self, *, root=None, controller=None, log_path=None):
        self._root = Path(root) if root is not None else None
        self._controller = controller
        self._explicit_log_path = Path(log_path) if log_path is not None else None
        self._resolved_log_path = self._explicit_log_path
        self._last_resolve_mono = None
        self._last_poll_mono = None
        self._target_pid = None
        self._process_create_time = None
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id = None
        self._head_digest = b""
        self._log_zone_kind = "unknown"
        self._log_zone_key = ""
        self._log_zone_name = ""
        self._instance_key = ""
        self.instance_started_at = None
        self.last_atlas = None
        self._area_level = None
        self._area_tier = None
        self._log_atlas_open = None
        self._log_loading = False
        self._log_loading_seen = False
        self._last_kind = "unknown"
        self._last_key = ""
        self._last_zone_name = ""
        self._death_count = 0
        self._currency_exalt_gained = 0.0
        self._area_level = None
        self._area_tier = None
        self._log_atlas_open = None
        self._log_loading = False
        self._log_loading_seen = False
        self._dead_portal_blocks = 0
        self._pending_log_scenes = []

    @property
    def death_count(self):
        return self._death_count

    @property
    def area_level(self):
        return self._area_level

    @property
    def area_tier(self):
        return self._area_tier

    @property
    def log_atlas_open(self):
        return self._log_atlas_open

    @property
    def log_loading(self):
        return self._log_loading

    @property
    def dead_portal_blocks(self):
        return self._dead_portal_blocks

    @property
    def currency_exalt_gained(self):
        return self._currency_exalt_gained

    @property
    def zone_kind(self):
        return self._last_kind

    @property
    def zone_name(self):
        return self._last_zone_name

    @property
    def log_zone_kind(self):
        return self._log_zone_kind

    @property
    def log_zone_name(self):
        return self._log_zone_name

    @property
    def instance_key(self):
        return self._instance_key

    @property
    def is_atlas_map(self):
        area = self._instance_key.partition(":")[0]
        return self._log_zone_kind == "combat" and area.startswith("Map") and area != "MapDevice"

    @property
    def resolved_log_path(self):
        return self._resolved_log_path

    def bind_target(self, pid, process_create_time=None):
        if pid == self._target_pid and process_create_time == self._process_create_time:
            return
        self._target_pid = pid
        self._process_create_time = process_create_time
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id = None
        self._head_digest = b""
        self._last_poll_mono = None
        self._log_zone_kind = "unknown"
        self._log_zone_key = ""
        self._log_zone_name = ""
        self._instance_key = ""
        self.instance_started_at = None
        self.last_atlas = None
        self._area_level = None
        self._area_tier = None
        self._log_atlas_open = None
        self._log_loading = False
        self._log_loading_seen = False
        self._pending_log_scenes.clear()

    def consume_scene_events(self):
        if not self._pending_log_scenes:
            return ()
        events = tuple(self._pending_log_scenes)
        self._pending_log_scenes.clear()
        return events

    def _read_controller_zone(self):
        ctrl = self._controller
        if ctrl is None:
            return "unknown", "", ""
        raw = None
        for attr in ("get_current_zone", "current_zone", "current_zone_name"):
            val = getattr(ctrl, attr, None)
            if callable(val):
                try:
                    raw = val()
                except Exception:
                    raw = None
            elif isinstance(val, str):
                raw = val
            if isinstance(raw, str) and raw.strip():
                kind, norm_key = _classify_zone(raw)
                return kind, norm_key, raw.strip()
        return "unknown", "", ""

    def _read_fresh_user_state_zone(self):
        candidates = []
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            candidates.append(Path(appdata) / "Poe2Guide" / "user_state.json")
        ctrl_root = getattr(self._controller, "ROOT", None) if self._controller is not None else None
        if ctrl_root is not None:
            candidates.append(Path(ctrl_root).parent / "user_state.json")
        if self._root is not None:
            candidates.append(self._root.parent / "user_state.json")
        seen = set()
        for path in candidates:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size <= 0 or st.st_size > 262_144:
                continue
            if (
                self._process_create_time is not None
                and st.st_mtime < (self._process_create_time - _ZONE_CREATE_TIME_TOLERANCE_SEC)
            ):
                continue
            data = _read_bounded_json_dict(path, 262_144)
            if not isinstance(data, dict):
                continue
            state_pid = data.get("current_zone_pid")
            if state_pid is not None and self._target_pid is not None and state_pid != self._target_pid:
                continue
            raw = data.get("current_zone") or data.get("currentZone")
            if isinstance(raw, str) and raw.strip():
                kind, norm_key = _classify_zone(raw)
                return kind, norm_key, raw.strip()
        return "unknown", "", ""

    def _resolve_log_path(self, mono_now):
        if self._explicit_log_path is not None:
            return self._explicit_log_path
        if (
            self._last_resolve_mono is not None
            and (mono_now - self._last_resolve_mono) < _ZONE_LOG_REDISCOVER_INTERVAL_SEC
        ):
            return self._resolved_log_path
        self._last_resolve_mono = mono_now
        self._resolved_log_path = _resolve_client_log_path(root=self._root, controller=self._controller)
        return self._resolved_log_path

    def _consume_log_chunk(self, chunk, *, track_deaths=True):
        if not chunk:
            return
        combined = self._carry + chunk
        parts = combined.split(b"\n")
        trailing = parts.pop()
        if len(trailing) > _ZONE_LOG_MAX_CARRY_BYTES:
            trailing = trailing[-_ZONE_LOG_MAX_CARRY_BYTES:]
        self._carry = trailing
        wall_now = float(time.time())
        for raw_line in parts:
            if not raw_line or b"]" not in raw_line:
                continue
            text = raw_line.decode("utf-8", errors="ignore").strip()
            match = _ZONE_LOG_HEADER_RE.match(text)
            if match is None:
                continue
            line_pid = int(match.group("pid"))
            if self._target_pid is not None and line_pid != self._target_pid:
                continue
            event_epoch = _parse_zone_log_epoch(match.group("ts"))
            if event_epoch is None:
                continue
            if (
                self._process_create_time is not None
                and event_epoch < (self._process_create_time - _ZONE_CREATE_TIME_TOLERANCE_SEC)
            ):
                continue
            if event_epoch > (wall_now + _ZONE_MAX_FUTURE_SKEW_SEC):
                continue
            body = match.group("body")
            if _ZONE_ATLAS_DISABLE_RE.match(body):
                self._log_atlas_open = False
                continue
            if track_deaths and _is_verified_player_death(body):
                self._death_count += 1
                continue
            if track_deaths and (_ZONE_DEAD_PORTAL_KO_RE.match(body) or _ZONE_DEAD_PORTAL_EN_RE.match(body)):
                self._dead_portal_blocks += 1
                continue
            scene_match = _ZONE_SCENE_RE.match(body)
            if scene_match is not None:
                if track_deaths:
                    self._pending_log_scenes.append(("scene", scene_match.group(1).strip()))
                    if len(self._pending_log_scenes) > 128:
                        del self._pending_log_scenes[:-128]
                scene_label = scene_match.group(1).strip().lower()
                if scene_label in ("(null)", "null"):
                    self._log_loading = True
                    self._log_loading_seen = True
                elif scene_label in ("아틀라스", "atlas"):
                    self._log_atlas_open = True
                    self._log_loading = False
                    self._log_loading_seen = True
                else:
                    self._log_atlas_open = False
                    self._log_loading = False
                    self._log_loading_seen = True
            elif _ZONE_LOADING_RE.match(body) is not None:
                self._log_loading = False
                self._log_loading_seen = True
            extracted = _extract_verified_area_transition(body)
            if extracted is None:
                continue
            kind, norm_key = _classify_zone(extracted)
            generated = _ZONE_AREA_GEN_RE.match(body)
            if generated:
                lvl = _ZONE_AREA_LEVEL_RE.match(body)
                if lvl:
                    self._area_level = int(lvl[1])
                    self._area_tier = max(1, self._area_level - 64)
                self._instance_key = f"{generated[1]}:{generated[2]}"
                self.instance_started_at = event_epoch
                self._log_atlas_open = False
                if track_deaths and kind == "combat":
                    self._pending_log_scenes.append(("combat_area", generated[1].strip()))
                    if len(self._pending_log_scenes) > 128:
                        del self._pending_log_scenes[:-128]
            elif self._instance_key:
                source = self._instance_key.partition(":")[0].lower()
                if norm_key == self._log_zone_key:
                    kind = self._log_zone_kind
                elif self._log_zone_key == source and kind in ("combat", self._log_zone_kind):
                    kind = self._log_zone_kind
                else:
                    self._instance_key = ""
            self._log_zone_kind = kind
            self._log_zone_key = norm_key
            self._log_zone_name = extracted.strip()
            if self.is_atlas_map and not generated and self._log_zone_name != self._instance_key.partition(":")[0]:
                self.last_atlas = self._instance_key,self._log_zone_name

    def _poll_log(self, mono_now):
        if self._target_pid is None or self._target_pid <= 0:
            return
        path = self._resolve_log_path(mono_now)
        if path is None:
            return
        try:
            st = os.lstat(path)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return
        file_id = (int(st.st_dev), int(st.st_ino))
        file_size = int(st.st_size)
        try:
            with path.open("rb") as fh:
                fh.seek(0)
                head_digest = hashlib.blake2b(fh.read(_ZONE_LOG_HEAD_BYTES), digest_size=16).digest()
                if not self._initialized:
                    self._initialized = True
                    self._file_id = file_id
                    self._head_digest = head_digest
                    self._carry = b""
                    start = max(0, file_size - _ZONE_LOG_INITIAL_TAIL_BYTES)
                    fh.seek(start)
                    chunk = fh.read(_ZONE_LOG_INITIAL_TAIL_BYTES)
                    self._offset = start + len(chunk)
                    if start > 0:
                        nl = chunk.find(b"\n")
                        chunk = chunk[nl + 1 :] if nl != -1 else b""
                    self._log_loading_seen = False
                    self._consume_log_chunk(chunk, track_deaths=False)
                    tail_carry = self._carry
                    latest_atlas = self._log_atlas_open
                    latest_loading = self._log_loading
                    latest_loading_seen = self._log_loading_seen
                    scan_pos = start
                    while (not self._instance_key or self._log_zone_kind == "unknown") and scan_pos > 0 and (file_size - scan_pos) < _ZONE_LOG_MAX_BACKSCAN_BYTES:
                        block_start = max(0, scan_pos - _ZONE_LOG_EXPANDED_TAIL_BYTES)
                        block_len = scan_pos - block_start
                        if block_len <= 0:
                            break
                        self._carry = b""
                        fh.seek(block_start)
                        exp_chunk = fh.read(block_len)
                        if block_start > 0:
                            nl = exp_chunk.find(b"\n")
                            exp_chunk = exp_chunk[nl + 1 :] if nl != -1 else b""
                        self._consume_log_chunk(exp_chunk, track_deaths=False)
                        scan_pos = block_start
                    self._carry = tail_carry
                    if latest_atlas is not None:
                        self._log_atlas_open = latest_atlas
                    if latest_loading_seen:
                        self._log_loading = latest_loading
                    self._offset = file_size
                else:
                    rolled = (
                        file_id != self._file_id
                        or file_size < self._offset
                        or (
                            file_size >= _ZONE_LOG_HEAD_BYTES
                            and self._head_digest
                            and head_digest != self._head_digest
                        )
                    )
                    if rolled:
                        self._instance_key = ""
                        self._file_id = file_id
                        self._head_digest = head_digest
                        self._carry = b""
                        self._pending_log_scenes.clear()
                        start = max(0, file_size - _ZONE_LOG_INITIAL_TAIL_BYTES)
                        fh.seek(start)
                        chunk = fh.read(_ZONE_LOG_INITIAL_TAIL_BYTES)
                        self._offset = start + len(chunk)
                        if start > 0:
                            nl = chunk.find(b"\n")
                            chunk = chunk[nl + 1 :] if nl != -1 else b""
                        self._consume_log_chunk(chunk, track_deaths=False)
                    elif file_size > self._offset:
                        pending = file_size - self._offset
                        if pending > _ZONE_LOG_MAX_READ_BYTES:
                            start = file_size - _ZONE_LOG_MAX_READ_BYTES
                            self._carry = b""
                            fh.seek(start)
                            chunk = fh.read(_ZONE_LOG_MAX_READ_BYTES)
                            self._offset = start + len(chunk)
                            nl = chunk.find(b"\n")
                            chunk = chunk[nl + 1 :] if nl != -1 else b""
                        else:
                            fh.seek(self._offset)
                            chunk = fh.read(pending)
                            self._offset += len(chunk)
                        self._consume_log_chunk(chunk)
                    self._head_digest = head_digest
        except OSError:
            return

    def poll(self, *, force=False):
        mono_now = time.monotonic()
        if (
            not force
            and self._last_poll_mono is not None
            and (mono_now - self._last_poll_mono) < _ZONE_LOG_POLL_INTERVAL_SEC
        ):
            return self._last_kind, False
        self._last_poll_mono = mono_now
        self._poll_log(mono_now)
        if self._instance_key:
            kind, key, zname = self._log_zone_kind, self._log_zone_key, self._log_zone_name
        else:
            kind, key, zname = self._read_controller_zone()
        if kind == "unknown":
            kind, key, zname = self._log_zone_kind, self._log_zone_key, self._log_zone_name
        if kind == "unknown":
            kind, key, zname = self._read_fresh_user_state_zone()
        changed = False
        if kind != "unknown" and (kind != self._last_kind or (key and key != self._last_key)):
            changed = bool(self._last_key or self._last_kind != "unknown")
        self._last_kind = kind
        self._last_key = key
        if zname:
            self._last_zone_name = zname
        elif kind == "unknown":
            self._last_zone_name = ""
        return kind, changed


DEFAULT_PURE_VISION_AI = True


def _build_zone_tracker(*, root=None, controller=None, log_path=None):
    return _ZoneTracker(root=root, controller=controller, log_path=log_path)


def _is_short_no_frame(shot):
    return (
        isinstance(shot, dict)
        and shot.get("ok") is not True
        and not shot.get("emergencyStopped")
        and not shot.get("nativeFatal")
        and str(shot.get("error") or "") == "NO_FRESH_FRAME"
    )


def _is_regular_file(path):
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _resolve_client_log_path(root=None, controller=None):
    state_files = []
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        state_files.append(Path(appdata) / "Poe2Guide" / "user_state.json")
    ctrl_root = getattr(controller, "ROOT", None) if controller is not None else None
    if ctrl_root is not None:
        state_files.append(Path(ctrl_root).parent / "user_state.json")
    if root is not None:
        state_files.append(Path(root).parent / "user_state.json")
    seen = set()
    for st_file in state_files:
        key = str(st_file)
        if key in seen:
            continue
        seen.add(key)
        data = _read_bounded_json_dict(st_file, 262_144)
        if isinstance(data, dict):
            raw_lp = data.get("log_path")
            if isinstance(raw_lp, str) and raw_lp.strip():
                candidate = Path(raw_lp.strip())
                if _is_regular_file(candidate):
                    return candidate
    try:
        from . import poe2_quest_goal_matcher as matcher
        found = matcher.find_poe2_log_path()
        if found is not None:
            candidate = Path(found)
            if _is_regular_file(candidate):
                return candidate
    except Exception:
        pass
    for raw_cand in _CLIENT_LOG_CANDIDATES:
        candidate = Path(raw_cand)
        if _is_regular_file(candidate):
            return candidate
    return None


def _default_liveness_probe():
    from .vision_liveness import DefaultWin32Probe
    return DefaultWin32Probe(create_time_fn=_process_create_time)


def _build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
    from .vision_liveness import VisionLiveness
    resolved = Path(log_path) if log_path is not None else _resolve_client_log_path(root=root, controller=controller)
    probe = win32_probe if win32_probe is not None else _default_liveness_probe()
    return VisionLiveness(
        config=config,
        log_path=resolved,
        log_path_resolver=(lambda: _resolve_client_log_path(root=root, controller=controller)) if log_path is None else None,
        mono_clock=lambda: time.monotonic(),
        wall_clock=lambda: time.time(),
        win32_probe=probe,
        process_create_time_fn=_process_create_time,
    )


class _Stop(Exception):
    def __init__(
        self,
        message="안전 조건을 확인할 수 없어 중지했습니다.",
        *,
        code="guard_unspecified",
        category="guard",
        detail="",
        cancel_reason="",
    ):
        super().__init__(message)
        self.code = code
        self.category = category
        self.detail = detail
        if cancel_reason:
            self.cancel_reason = cancel_reason
        elif code in _KNOWN_CANCEL_REASONS:
            self.cancel_reason = code
        elif code == "cancelled":
            self.cancel_reason = "unknown"
        else:
            self.cancel_reason = ""


def _cancel_reason_tag(cancel):
    raw = getattr(cancel, "_vision_cancel_reason", None)
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in _KNOWN_CANCEL_REASONS:
            return cleaned
    if demo._down(27):
        return "escape"
    return "unknown"


def _cancel_meta(cancel, stop_label, mode_label):
    tag = _cancel_reason_tag(cancel)
    if tag == "escape":
        return "escape", "escape", "guard", "Esc 키로 중지했습니다."
    if tag == "manual_stop":
        return "manual_stop", "manual_stop", "", f"사용자가 {mode_label}를 중지했습니다."
    if tag == "app_close":
        return "app_close", "app_close", "", f"앱 종료로 {mode_label}를 중지했습니다."
    return "cancelled", "unknown", "", stop_label


def _cancel_stop(cancel, stop_label, mode_label):
    code, cancel_reason, category, message = _cancel_meta(cancel, stop_label, mode_label)
    return _Stop(message, code=code, category=category, cancel_reason=cancel_reason)


def _process_create_time(pid):
    import psutil
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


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


def _new_session_id():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    seq = next(_SESSION_SEQ) % 1_000_000
    rand = os.urandom(3).hex()
    return f"session_{stamp}_{seq:06d}_{rand}"


def _version_file_path():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "version.json"
    return Path(__file__).resolve().parents[1] / "version.json"


def _contains_blocked_content(raw):
    if not isinstance(raw, str):
        return True
    if not raw.isascii():
        return True
    if any(ch in raw for ch in ("\\", "/", ":", "=", "\r", "\n", "\t")):
        return True
    low = raw.lower()
    return any(blocked in low for blocked in _BLOCKED_SECRET_SUBSTRINGS)


def _read_installed_version(path=None):
    target = Path(path) if path is not None else _version_file_path()
    try:
        st = os.lstat(target)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > _HISTORY_VERSION_MAX_READ_BYTES:
            return ""
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(raw, dict):
        return ""
    ver = raw.get("version")
    if not isinstance(ver, str):
        return ""
    cleaned = ver.strip()
    if not _VERSION_RE.fullmatch(cleaned) or _contains_blocked_content(cleaned):
        return ""
    return cleaned


def _sanitize_history_token(value, *, max_len=32, default="", redact_blocked=True):
    if not isinstance(value, str):
        return default
    stripped = value.strip()
    if not stripped:
        return default
    if _contains_blocked_content(stripped) or any(ch.isspace() for ch in stripped):
        return "redacted" if redact_blocked else default
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stripped.lower()).strip("_")[:max_len]
    if not cleaned:
        return default
    if any(blocked in cleaned for blocked in _BLOCKED_SECRET_SUBSTRINGS) or not _TOKEN_RE.fullmatch(cleaned):
        return "redacted" if redact_blocked else default
    return cleaned


def _sanitize_drop_reason(reason):
    if not isinstance(reason, str):
        return "unknown"
    stripped = reason.strip()
    if not stripped:
        return "unknown"
    if _contains_blocked_content(stripped) or any(ch.isspace() for ch in stripped):
        return "redacted"
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stripped.lower()).strip("_")[:32]
    if not cleaned:
        return "unknown"
    if any(blocked in cleaned for blocked in _BLOCKED_SECRET_SUBSTRINGS) or not _TOKEN_RE.fullmatch(cleaned):
        return "redacted"
    return cleaned


def _sanitize_iso(value):
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    return cleaned if _ISO_TS_RE.fullmatch(cleaned) else ""


def _sanitize_nonneg_int(value, *, cap=10_000_000):
    if type(value) is int and value >= 0:
        return min(value, cap)
    return 0


def _sanitize_nonneg_float(value, *, cap=3_600_000.0):
    if type(value) in (int, float):
        val = float(value)
        if math.isfinite(val) and val >= 0.0:
            return round(min(val, cap), 3)
    return 0.0


def _sanitize_unit_float(value):
    if type(value) in (int, float):
        val = float(value)
        if math.isfinite(val) and 0.0 <= val <= 1.0:
            return round(val, 4)
    return 0.0


def _sanitize_model_id(value):
    if not isinstance(value, str):
        return ""
    cleaned = value.strip().lower()
    if not _HEX_DIGEST_RE.fullmatch(cleaned):
        return ""
    return cleaned[:16]


def _is_allowed_action_event(name):
    return isinstance(name, str) and (name in _DISPATCH_ACTIONS or bool(_ACTION_KEY_RE.fullmatch(name)))


def _sanitize_stages_list(raw_stages):
    result = []
    if not isinstance(raw_stages, list):
        return result
    for item in raw_stages[-12:]:
        if not isinstance(item, dict):
            continue
        stage = item.get("stage")
        status = item.get("status")
        if stage not in _ALLOWED_STAGES or status not in _ALLOWED_STAGE_STATUSES:
            continue
        result.append(
            {
                "stage": stage,
                "status": status,
                "at": _sanitize_iso(item.get("at")),
            }
        )
    return result


def _sanitize_confidence_map(raw_stats):
    per_key = {}
    if isinstance(raw_stats, dict) and isinstance(raw_stats.get("per_key"), dict):
        for key, entry in raw_stats["per_key"].items():
            if len(per_key) >= _MAX_PER_KEY_STATS:
                break
            if not isinstance(key, str) or not _ACTION_KEY_RE.fullmatch(key):
                continue
            if not isinstance(entry, dict):
                continue
            per_key[key] = {
                "n": _sanitize_nonneg_int(entry.get("n")),
                "mean": _sanitize_unit_float(entry.get("mean")),
                "max": _sanitize_unit_float(entry.get("max")),
            }
    if not isinstance(raw_stats, dict):
        raw_stats = {}
    empty = _sanitize_nonneg_int(raw_stats.get("empty"))
    non_empty = _sanitize_nonneg_int(raw_stats.get("non_empty"))
    total = empty + non_empty
    empty_rate = (
        _sanitize_unit_float(raw_stats.get("empty_rate"))
        if "empty_rate" in raw_stats
        else (round(empty / total, 4) if total else 0.0)
    )
    return {
        "empty": empty,
        "non_empty": non_empty,
        "empty_rate": empty_rate,
        "mean_conf": _sanitize_unit_float(raw_stats.get("mean_conf")),
        "min_conf": _sanitize_unit_float(raw_stats.get("min_conf")),
        "max_conf": _sanitize_unit_float(raw_stats.get("max_conf")),
        "empty_max_conf": _sanitize_unit_float(raw_stats.get("empty_max_conf")),
        "per_key": per_key,
    }


def _sanitize_drops_map(raw_drops):
    drops = {}
    if not isinstance(raw_drops, dict):
        return drops
    for raw_key, raw_count in raw_drops.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0:
            continue
        key = _sanitize_drop_reason(raw_key)
        if key not in drops and len(drops) >= _HISTORY_MAX_DROP_REASONS - 1:
            key = "other"
        drops[key] = drops.get(key, 0) + count
    return drops


def _sanitize_code_counts(raw_map, *, max_keys=_MAX_DIAG_KEYS):
    counts = {}
    if not isinstance(raw_map, dict):
        return counts
    for raw_key, raw_count in raw_map.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0:
            continue
        key = _sanitize_history_token(raw_key, default="", redact_blocked=False)
        if not key:
            continue
        if key not in counts and len(counts) >= max_keys:
            continue
        counts[key] = counts.get(key, 0) + count
    return counts


def _sanitize_action_counts(raw_actions):
    counts = {}
    if not isinstance(raw_actions, dict):
        return counts
    for raw_key, raw_count in raw_actions.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0 or not _is_allowed_action_event(raw_key):
            continue
        if raw_key not in counts and len(counts) >= _HISTORY_MAX_ACTION_TYPES:
            continue
        counts[raw_key] = counts.get(raw_key, 0) + count
    return counts


def _duration_ms_from_iso(started_at, ended_at, updated_at):
    end_raw = ended_at or updated_at
    if not started_at or not end_raw:
        return 0
    try:
        start_dt = datetime.fromisoformat(started_at)
        end_dt = datetime.fromisoformat(end_raw)
        return max(0, int(round((end_dt - start_dt).total_seconds() * 1000.0)))
    except ValueError:
        return 0


def _sanitize_legacy_snapshot(raw, *, interrupted=False, session_id=None, origin="legacy_snapshot"):
    mode = raw.get("mode") if raw.get("mode") in _ALLOWED_MODES else "unknown"
    raw_state = raw.get("state")
    state = "interrupted" if interrupted else (raw_state if raw_state in _ALLOWED_STATES else "unknown")
    raw_stage = raw.get("stage")
    stage = raw_stage if raw_stage in _ALLOWED_STAGES else "unknown"
    started_at = _sanitize_iso(raw.get("started_at"))
    updated_at = _sanitize_iso(raw.get("updated_at"))
    ended_at = _sanitize_iso(raw.get("ended_at"))
    reason_code = _sanitize_history_token(raw.get("reason_code"), default="", redact_blocked=True)
    last_reason_code = _sanitize_history_token(raw.get("last_reason_code"), default="", redact_blocked=True)
    if interrupted and not reason_code:
        reason_code = "abrupt_restart"
    cancel_reason = raw.get("cancel_reason") if raw.get("cancel_reason") in _ALLOWED_CANCEL_VALUES else ""
    failure_category = (
        raw.get("failure_category") if raw.get("failure_category") in _ALLOWED_FAILURE_CATEGORIES else ""
    )
    raw_failures = raw.get("failures") if isinstance(raw.get("failures"), dict) else {}
    failures = {cat: _sanitize_nonneg_int(raw_failures.get(cat)) for cat in _FAILURE_CATEGORIES}
    raw_inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    drops = _sanitize_drops_map(raw_inputs.get("drops"))
    vetoes = _sanitize_code_counts(raw.get("vetoes"))
    recoveries = _sanitize_code_counts(raw.get("recoveries"))
    app_ver = ""
    raw_ver = raw.get("app_version")
    if isinstance(raw_ver, str) and _VERSION_RE.fullmatch(raw_ver.strip()) and not _contains_blocked_content(raw_ver):
        app_ver = raw_ver.strip()
    record = {
        "schema_version": _HISTORY_SCHEMA_VERSION,
        "session_id": "",
        "origin": origin,
        "mode": mode,
        "app_version": app_ver,
        "model_id": _sanitize_model_id(raw.get("model_id")),
        "running": False,
        "interrupted": bool(interrupted),
        "state": state,
        "stage": stage,
        "stages": _sanitize_stages_list(raw.get("stages")),
        "started_at": started_at,
        "updated_at": updated_at,
        "ended_at": ended_at,
        "duration_ms": _duration_ms_from_iso(started_at, ended_at, updated_at),
        "reason_code": reason_code,
        "last_reason_code": last_reason_code or reason_code,
        "cancel_reason": cancel_reason,
        "failure_category": failure_category,
        "failures": failures,
        "retries": _sanitize_nonneg_int(raw.get("retries")),
        "summary": {
            "frames": _sanitize_nonneg_int(raw_inputs.get("frames")),
            "predictions": _sanitize_nonneg_int(raw_inputs.get("predictions")),
            "inputs": _sanitize_nonneg_int(raw_inputs.get("total")),
            "actions": _sanitize_action_counts(raw_inputs.get("actions")),
            "vetoes": vetoes,
            "drops_total": sum(drops.values()),
        },
        "recoveries": recoveries,
        "recovery_events": [],
        "drops": drops,
        "confidence": _sanitize_confidence_map(raw_inputs.get("prediction_stats")),
        "action_events": [],
        "action_events_dropped": 0,
        "action_timing": {},
    }
    if session_id and _SESSION_ID_RE.fullmatch(session_id):
        record["session_id"] = session_id
    else:
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:16]
        record["session_id"] = f"legacy_{digest}"
    return record


def _is_safe_history_dir(history_dir):
    try:
        st = os.lstat(history_dir)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _serialize_history_record(payload):
    text = json.dumps(payload, ensure_ascii=True, indent=2)
    if len(text.encode("utf-8")) <= _HISTORY_MAX_RECORD_BYTES:
        return text
    trimmed = dict(payload)
    trimmed["action_events"] = list(payload.get("action_events") or [])
    trimmed["recovery_events"] = list(payload.get("recovery_events") or [])
    text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    while len(text.encode("utf-8")) > _HISTORY_MAX_RECORD_BYTES and trimmed["action_events"]:
        trimmed["action_events"] = trimmed["action_events"][len(trimmed["action_events"]) // 2 + 1 :]
        text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    while len(text.encode("utf-8")) > _HISTORY_MAX_RECORD_BYTES and trimmed["recovery_events"]:
        trimmed["recovery_events"] = trimmed["recovery_events"][len(trimmed["recovery_events"]) // 2 + 1 :]
        text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    return text


def _atomic_write_json(path, payload):
    try:
        if path.is_symlink():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        indent = None if path.name == _DIAG_FILENAME else 2
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except (OSError, UnboundLocalError):
            pass
        return False


def _atomic_write_history(history_dir, path, payload):
    tmp = None
    try:
        if not _is_safe_history_dir(history_dir):
            return False
        history_dir.mkdir(parents=True, exist_ok=True)
        if not _is_safe_history_dir(history_dir) or path.is_symlink():
            return False
        text = _serialize_history_record(payload)
        tmp = history_dir / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _prune_history_dir(history_dir, *, keep_name="", max_files=None, max_total_bytes=None):
    cap_files = _HISTORY_MAX_FILES if max_files is None else max(1, int(max_files))
    cap_bytes = _HISTORY_MAX_TOTAL_BYTES if max_total_bytes is None else max(1, int(max_total_bytes))
    try:
        if not _is_safe_history_dir(history_dir) or not history_dir.exists():
            return
        owned = []
        with os.scandir(history_dir) as entries:
            for entry in entries:
                if not _OWNED_HISTORY_FILE_RE.fullmatch(entry.name):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                owned.append(
                    (
                        st.st_mtime_ns,
                        0 if entry.name.startswith("legacy_") else 1,
                        entry.name,
                        st.st_size,
                        Path(entry.path),
                    )
                )
        owned.sort()
        total_count = len(owned)
        total_bytes = sum(item[3] for item in owned)
        for _, _, name, size, path in owned:
            if total_count <= cap_files and total_bytes <= cap_bytes:
                break
            if name == keep_name:
                continue
            try:
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                os.unlink(path)
                total_count -= 1
                total_bytes -= size
            except OSError:
                continue
    except OSError:
        return


def _read_bounded_json_dict(path, max_bytes):
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size <= 0 or st.st_size > max_bytes:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _reconcile_interrupted_record(existing, fallback):
    merged = dict(existing)
    merged["running"] = False
    merged["interrupted"] = bool(fallback["interrupted"])
    merged["state"] = fallback["state"]
    if fallback["stage"] != "unknown":
        merged["stage"] = fallback["stage"]
    if fallback["updated_at"] and (not merged.get("updated_at") or fallback["updated_at"] >= merged["updated_at"]):
        merged["updated_at"] = fallback["updated_at"]
    if fallback["ended_at"] and not merged.get("ended_at"):
        merged["ended_at"] = fallback["ended_at"]
    merged["duration_ms"] = max(
        _sanitize_nonneg_int(merged.get("duration_ms")),
        fallback["duration_ms"],
    )
    if not merged.get("reason_code"):
        merged["reason_code"] = fallback["reason_code"] or "abrupt_restart"
    if not merged.get("last_reason_code"):
        merged["last_reason_code"] = fallback["last_reason_code"] or merged["reason_code"]
    if isinstance(merged.get("summary"), dict):
        merged_summary = dict(merged["summary"])
        fb_summary = fallback["summary"]
        for field in ("frames", "predictions", "inputs", "drops_total"):
            merged_summary[field] = max(
                _sanitize_nonneg_int(merged_summary.get(field)),
                fb_summary[field],
            )
        merged["summary"] = merged_summary
    merged["retries"] = max(_sanitize_nonneg_int(merged.get("retries")), fallback["retries"])
    return merged


def _archive_prior_status(status_path, history_dir):
    try:
        if not _is_safe_history_dir(history_dir):
            return
        raw = _read_bounded_json_dict(status_path, _HISTORY_LEGACY_MAX_READ_BYTES)
        if raw is None:
            return
        prev_sid = raw.get("session_id")
        if isinstance(prev_sid, str) and _SESSION_ID_RE.fullmatch(prev_sid):
            target = history_dir / f"{prev_sid}.json"
            is_final = (
                raw.get("running") is False
                or raw.get("state") in ("stopped", "failed")
                or bool(_sanitize_iso(raw.get("ended_at")))
            )
            fallback = _sanitize_legacy_snapshot(
                raw,
                interrupted=not is_final,
                session_id=prev_sid,
                origin="session",
            )
            existing = _read_bounded_json_dict(target, _HISTORY_LEGACY_MAX_READ_BYTES)
            if existing is not None:
                if existing.get("running") is False:
                    return
                reconciled = _reconcile_interrupted_record(existing, fallback)
                if _atomic_write_history(history_dir, target, reconciled):
                    _prune_history_dir(history_dir, keep_name=target.name)
                return
            if not target.is_symlink():
                if _atomic_write_history(history_dir, target, fallback):
                    _prune_history_dir(history_dir, keep_name=target.name)
            return
        if not any(key in raw for key in _LEGACY_STATUS_MARKERS):
            return
        is_final = (
            raw.get("running") is False
            or raw.get("state") in ("stopped", "failed")
            or bool(_sanitize_iso(raw.get("ended_at")))
        )
        record = _sanitize_legacy_snapshot(raw, interrupted=not is_final)
        target = history_dir / f"{record['session_id']}.json"
        if target.exists() or target.is_symlink():
            return
        if _atomic_write_history(history_dir, target, record):
            _prune_history_dir(history_dir, keep_name=target.name)
    except Exception:
        return


class _HistoryWriter:
    def __init__(self, history_dir, history_path, write_status_fn, snapshot_fn):
        self._history_dir = history_dir
        self._history_path = history_path
        self._write_status_fn = write_status_fn
        self._snapshot_fn = snapshot_fn
        self._cond = threading.Condition()
        self._queue = deque(maxlen=_HISTORY_MAX_QUEUE_ITEMS)
        self._dirty = False
        self._urgent = False
        self._status_dirty = False
        self._closing = False
        self._closed = False
        self._final_history = None
        self._thread = None
        self._pruned_once = False
        self._last_input_real = 0.0
        self._last_flush_real = 0.0
        self._first_dirty_real = 0.0
        self._last_activity_real = time.perf_counter()

    def submit(self, kind, *, is_input=False, urgent=False, status_dirty=False):
        now_real = time.perf_counter()
        with self._cond:
            if self._closed or self._closing:
                return
            self._queue.append((kind, now_real))
            self._dirty = True
            if status_dirty:
                self._status_dirty = True
            if urgent:
                self._urgent = True
            if is_input:
                self._last_input_real = now_real
            if self._first_dirty_real == 0.0:
                self._first_dirty_real = now_real
            self._last_activity_real = now_real
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="vision-session-history", daemon=True)
                self._thread = thread
                thread.start()
            self._cond.notify()

    def flush_and_close(self, final_history):
        thread = None
        write_inline = False
        with self._cond:
            if self._closed:
                return
            self._closing = True
            self._final_history = final_history
            self._dirty = False
            self._status_dirty = False
            self._queue.clear()
            thread = self._thread
            if thread is None:
                self._closed = True
                write_inline = final_history is not None
            else:
                self._cond.notify()
        if thread is not None:
            thread.join(timeout=2.0)
            with self._cond:
                self._closed = True
                if not thread.is_alive():
                    self._thread = None
        elif write_inline:
            try:
                if _atomic_write_history(self._history_dir, self._history_path, final_history):
                    _prune_history_dir(self._history_dir, keep_name=self._history_path.name)
            except OSError:
                pass

    def _flush_wait_seconds_locked(self, now_real):
        stale_elapsed = (now_real - self._first_dirty_real) if self._first_dirty_real else 0.0
        quiet_rem = 0.0
        if self._last_input_real > 0.0 and stale_elapsed < _HISTORY_MAX_DIRTY_SEC:
            quiet_rem = max(0.0, _HISTORY_INPUT_QUIET_SEC - (now_real - self._last_input_real))
        rate_rem = 0.0
        if not self._urgent and self._last_flush_real > 0.0:
            rate_rem = max(0.0, _HISTORY_FLUSH_INTERVAL_SEC - (now_real - self._last_flush_real))
        return max(quiet_rem, rate_rem)

    def _run(self):
        while True:
            snapshot_history = None
            snapshot_status = None
            want_status = False
            should_prune = False
            closing_now = False
            with self._cond:
                while True:
                    if self._closing:
                        closing_now = True
                        self._queue.clear()
                        self._dirty = False
                        self._status_dirty = False
                        snapshot_history = self._final_history
                        self._final_history = None
                        should_prune = snapshot_history is not None
                        break
                    if self._dirty:
                        now_real = time.perf_counter()
                        wait_sec = self._flush_wait_seconds_locked(now_real)
                        if wait_sec <= 0.0:
                            self._queue.clear()
                            self._dirty = False
                            self._urgent = False
                            want_status = self._status_dirty
                            self._status_dirty = False
                            self._first_dirty_real = 0.0
                            self._last_flush_real = now_real
                            self._last_activity_real = now_real
                            should_prune = not self._pruned_once
                            break
                        self._cond.wait(timeout=min(wait_sec, 0.1))
                        continue
                    idle_elapsed = time.perf_counter() - self._last_activity_real
                    remaining_idle = _HISTORY_IDLE_EXIT_SEC - idle_elapsed
                    if remaining_idle <= 0.0:
                        self._thread = None
                        return
                    self._cond.wait(timeout=min(remaining_idle, 0.1))
            snapshot_seq = 0
            if snapshot_history is None and not closing_now:
                try:
                    snapshot_seq, snapshot_history, status_candidate = self._snapshot_fn()
                    if want_status:
                        snapshot_status = status_candidate
                except Exception:
                    snapshot_history = None
                    snapshot_status = None
            if snapshot_status is not None:
                try:
                    self._write_status_fn(snapshot_seq, snapshot_status)
                except OSError:
                    pass
            if snapshot_history is not None:
                wrote = False
                try:
                    wrote = _atomic_write_history(self._history_dir, self._history_path, snapshot_history)
                except OSError:
                    wrote = False
                if wrote and should_prune:
                    try:
                        _prune_history_dir(self._history_dir, keep_name=self._history_path.name)
                    except OSError:
                        pass
                    with self._cond:
                        self._pruned_once = True
            if closing_now:
                with self._cond:
                    if self._final_history is not None:
                        continue
                    self._thread = None
                return


class RestLearningScheduler:
    """50~70min random play -> 5~10min random rest + background auto-learning scheduler."""

    def __init__(
        self,
        *,
        min_play_sec: int = 3000,
        max_play_sec: int = 4200,
        min_rest_sec: int = 300,
        max_rest_sec: int = 600,
        grace_sec: int = 180,
        now: Optional[float] = None,
        rng: Optional[object] = None,
        on_rest_start: Optional[object] = None,
        on_rest_end: Optional[object] = None,
    ) -> None:
        import random as _random

        self.min_play_sec = max(1, int(min_play_sec))
        self.max_play_sec = max(self.min_play_sec, int(max_play_sec))
        self.min_rest_sec = max(1, int(min_rest_sec))
        self.max_rest_sec = max(self.min_rest_sec, int(max_rest_sec))
        self.grace_sec = max(0, int(grace_sec))
        self._rng = rng if rng is not None else _random.Random()
        self._on_rest_start = on_rest_start
        self._on_rest_end = on_rest_end

        t = time.monotonic() if now is None else float(now)
        self.resting = False
        self.learning_during_rest = False
        self.rest_cycle_count = 0
        self.grace_waiting = False
        self.play_window_sec = int(self._rng.randint(self.min_play_sec, self.max_play_sec))
        self.rest_window_sec = 0
        self._next_rest_at = t + self.play_window_sec
        self._rest_end_at = 0.0

    def snapshot(self, now: Optional[float] = None) -> dict:
        t = time.monotonic() if now is None else float(now)
        if self.resting:
            rest_rem = max(0, int(round(self._rest_end_at - t)))
            next_in = 0
        else:
            rest_rem = 0
            next_in = max(0, int(round(self._next_rest_at - t)))
        return {
            "resting": bool(self.resting),
            "rest_remaining_sec": rest_rem,
            "next_rest_in_sec": next_in,
            "rest_cycle_count": int(self.rest_cycle_count),
            "learning_during_rest": bool(self.learning_during_rest),
            "play_window_sec": int(self.play_window_sec),
            "rest_window_sec": int(self.rest_window_sec),
            "grace_waiting": bool(self.grace_waiting),
        }

    def tick(self, now: Optional[float] = None, *, safe_to_rest: bool = True) -> dict:
        t = time.monotonic() if now is None else float(now)
        if self.resting:
            if t >= self._rest_end_at:
                self.resting = False
                self.learning_during_rest = False
                self.grace_waiting = False
                self.play_window_sec = int(self._rng.randint(self.min_play_sec, self.max_play_sec))
                self._next_rest_at = t + self.play_window_sec
                self._rest_end_at = 0.0
                snap = self.snapshot(t)
                if callable(self._on_rest_end):
                    try:
                        self._on_rest_end(snap)
                    except Exception:
                        pass
                return snap
            return self.snapshot(t)

        if t >= self._next_rest_at:
            overdue = t - self._next_rest_at
            if safe_to_rest or overdue >= self.grace_sec:
                self.resting = True
                self.learning_during_rest = True
                self.grace_waiting = False
                self.rest_cycle_count += 1
                self.rest_window_sec = int(self._rng.randint(self.min_rest_sec, self.max_rest_sec))
                self._rest_end_at = t + self.rest_window_sec
                snap = self.snapshot(t)
                if callable(self._on_rest_start):
                    try:
                        self._on_rest_start(snap)
                    except Exception:
                        pass
                return snap
            self.grace_waiting = True
        else:
            self.grace_waiting = False
        return self.snapshot(t)


def _dump_stall_stacks(root_dir, target_tid, idle_sec):
    import traceback

    frames = sys._current_frames()
    blocks = []
    for tid, frame in frames.items():
        tag = " [STALLED_MAIN_THREAD]" if tid == target_tid else ""
        stack_txt = "".join(traceback.format_stack(frame)).strip()
        blocks.append(f"Thread {tid}{tag}:\n{stack_txt}")
    report = "\n".join(blocks)
    if root_dir is not None:
        try:
            log_path = Path(root_dir) / "vision_stall_traces.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            entry = f"[{stamp}] stall_sec={idle_sec:.1f} main_tid={target_tid}\n{report}\n\n"
            mode = "w" if (log_path.exists() and log_path.stat().st_size > 262144) else "a"
            with log_path.open(mode, encoding="utf-8") as fh:
                fh.write(entry)
        except Exception:
            pass
    return report


class _SessionStallWatchdog:
    """Detect stalled main session loops outside rest and dump all thread stacks."""

    def __init__(self, *, root_dir, diag, cancel, stall_sec=20.0, clock=time.monotonic, on_stall=None, active=True):
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.diag = diag
        self.cancel = cancel
        self.stall_sec = max(0.05, float(stall_sec))
        self.clock = clock
        self.on_stall = on_stall
        self._progress_at = float(self.clock())
        self._tripped = False
        self._resting = False
        self._active = bool(active)
        self._seq = 0
        self._token = None
        self._main_tid = threading.get_ident()
        self.stall_events = 0
        self._lock = threading.Lock()

    def touch(self, *, resting=False, active=True, token=None):
        with self._lock:
            self._resting = bool(resting)
            self._active = bool(active)
            self._token = token
            self._progress_at = float(self.clock())
            self._tripped = False
            self._seq += 1
            return self._seq

    def is_current(self, seq):
        with self._lock:
            return self._seq == seq and self._active and not self._resting

    def check(self):
        with self._lock:
            if not self._active or self._resting or self._tripped or self.cancel.is_set():
                return False
            idle = float(self.clock()) - self._progress_at
            if idle < self.stall_sec:
                return False
            self._tripped = True
            self.stall_events += 1
            tid = self._main_tid
            seq = self._seq
            token = self._token
        try:
            _dump_stall_stacks(self.root_dir, tid, idle)
        except Exception:
            pass
        if self.diag is not None:
            try:
                self.diag.record_gate("session_thread_stall")
            except Exception:
                pass
        with self._lock:
            still_valid = (
                self._active
                and not self._resting
                and not self.cancel.is_set()
                and self._seq == seq
            )
        if still_valid and callable(self.on_stall):
            try:
                self.on_stall(idle, seq, token)
            except Exception:
                pass
        return True


class _SessionDiag:
    _MAX_DROP_REASONS = _HISTORY_MAX_DROP_REASONS

    def __init__(self, root: Path, *, preview: bool, practice: bool):
        self.path = Path(root) / _DIAG_FILENAME
        self._history_dir = Path(root) / _HISTORY_DIRNAME
        self.session_id = _new_session_id()
        self._history_path = self._history_dir / f"{self.session_id}.json"
        self.app_version = _read_installed_version()
        self.model_id = ""
        self.mode = "preview" if preview else ("practice" if practice else "regular")
        self.mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")
        self.pure_vision_ai = bool(DEFAULT_PURE_VISION_AI and practice and not preview)
        self.running = True
        self.state = "starting"
        self.current_stage = "preflight"
        self.current_label = "사전 점검"
        self.stages = []
        self.reason_code = ""
        self.reason = ""
        self.cancel_reason = ""
        self.detail = ""
        self.last_reason_code = ""
        self.last_reason = ""
        self.failure_category = ""
        self.failures = {name: 0 for name in _FAILURE_CATEGORIES}
        self.retries = 0
        self.vetoes = {}
        self.recoveries = {}
        self.gate_reasons = {}
        self.inputs = {"total": 0, "frames": 0, "predictions": 0, "actions": {}, "drops": {}}
        self._attack_counts = dict(down=0, keep=0, up=0, pulse=0)
        self._attack_recent = deque(maxlen=8)
        self._attack_worker = None
        self._attack_last = {}
        self._pred_empty = 0
        self._pred_non_empty = 0
        self._pred_conf_n = 0
        self._pred_conf_sum = 0.0
        self._pred_conf_min = 1.0
        self._pred_conf_max = 0.0
        self._pred_empty_max_conf = 0.0
        self._per_key_stats = {}
        self._action_events = deque(maxlen=_HISTORY_MAX_ACTION_EVENTS)
        self._action_events_dropped = 0
        self._action_timing = {}
        self._recovery_events = deque(maxlen=_HISTORY_MAX_RECOVERY_EVENTS)
        self._motion_frames = 0
        self._static_frames = 0
        self._static_streak = 0
        self._max_static_streak = 0
        self._visual_delta_n = 0
        self._visual_delta_sum = 0.0
        self._last_motion_at_ms = 0
        self._last_move_at_ms = 0
        self._last_input_at_ms = 0
        self._short_frame_gaps = 0
        self._last_frame_sig = None
        self._liveness_state = ""
        self._liveness_reason = ""
        self._liveness_allow_play = False
        self._liveness_safe_window = False
        self._liveness_deadlock_active = False
        self._liveness_states = {}
        self._liveness_recoveries_completed = 0
        self._liveness_deadlock_events = 0
        self._liveness_os_hung_hits = 0
        self._route_summary = None
        self._atlas_summary = None
        self._atlas_last_error = None
        self._atlas_last_click_result = None
        self._hud_diag = None
        self._combat_rl_summary = None
        self._vision_move_rl_summary = None
        self._vision_loot_rl_summary = None
        self._vision_portal_rl_summary = None
        self._vision_hideout_rl_summary = None
        self._vision_exit_rl_summary = None
        self._meta_rl_summary = None
        self._atlas_rl_summary = None
        self._trade_rl_summary = None
        self._build_rl_summary = None
        self._currency_metrics_summary = None
        self._hideout_executor_summary = None
        self._market_price_summary = None
        self._build_metrics_summary = None
        self._rest_schedule_summary = None
        self._trade_summary = None
        self._passive_research_summary = None
        self._endgame_crafting_summary = None
        self.started_at = _now_iso()
        self.updated_at = self.started_at
        self.ended_at = ""
        self._started_mono = time.monotonic()
        self.finalized = False
        self._last_flush = 0.0
        self._state_seq = 0
        self._written_status_seq = -1
        self._lock = threading.Lock()
        self._status_io_lock = threading.Lock()
        _archive_prior_status(self.path, self._history_dir)
        self._writer = _HistoryWriter(
            self._history_dir,
            self._history_path,
            self._write_status_if_newer,
            self._build_snapshots,
        )
        self.stage("preflight", "사전 점검")

    def _write_status_if_newer(self, seq, payload):
        with self._status_io_lock:
            if seq <= self._written_status_seq:
                return
            bounded = payload
            try:
                encoded = json.dumps(bounded, ensure_ascii=False).encode("utf-8")
                if len(encoded) >= 16384 and isinstance(bounded.get("inputs"), dict):
                    trimmed = dict(bounded)
                    trimmed_inputs = dict(bounded["inputs"])
                    recent = list(trimmed_inputs.get("recent_actions") or [])
                    while recent and len(encoded) >= 16384:
                        recent.pop(0)
                        trimmed_inputs["recent_actions"] = recent
                        trimmed["inputs"] = trimmed_inputs
                        encoded = json.dumps(trimmed, ensure_ascii=False).encode("utf-8")
                    bounded = trimmed
            except (TypeError, ValueError):
                bounded = payload
            if _atomic_write_json(self.path, bounded):
                self._written_status_seq = seq
                self._last_flush = time.monotonic()

    def _elapsed_ms_locked(self):
        return max(0, int(round((time.monotonic() - self._started_mono) * 1000.0)))

    def record_attack_response(self, worker, action, params, result):
        if (worker is None or not isinstance(result, dict) or result.get("ok") is not True
                or result.get("error") or result.get("nativeFatal") or result.get("emergencyStopped")
                or result.get("skipped") or result.get("cooldown")):
            return
        if "pid" in result and (type(result["pid"]) is not int or result["pid"] != getattr(worker, "pid", None)):
            return
        if action == "click":
            if params.get("button") != "right":
                return
            stats = None
        elif action in ("status", "vision_hold", "vision_release"):
            stats = result.get("visionAttackStats")
            if not isinstance(stats, dict) or stats.keys() != {"down", "keep", "up"}:
                return
            if any(type(n) is not int or not 0 <= n <= 2147483647 for n in stats.values()):
                return
        else:
            return
        with self._lock:
            if stats is None:
                changes = {"pulse": 1}
            else:
                last = self._attack_last if self._attack_worker is worker else {}
                changes = {k: stats[k] - last.get(k, 0) for k in ("down", "keep", "up")}
                if any(n < 0 for n in changes.values()):
                    return
                self._attack_worker = worker
                self._attack_last = dict(stats)
            if not any(changes.values()):
                return
            at_ms = self._elapsed_ms_locked()
            for kind, delta in changes.items():
                if delta:
                    self._attack_counts[kind] += delta
                    self._attack_recent.append({"at_ms": at_ms, "kind": kind})
            self._state_seq += 1

    def set_model_id(self, raw_hash):
        model_id = _sanitize_model_id(raw_hash)
        if not model_id:
            return
        with self._lock:
            self.model_id = model_id
        self._writer.submit("model", urgent=True)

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
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("stage", urgent=True)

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
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("stage_ok", urgent=True)

    def record_frame(self):
        with self._lock:
            self.inputs["frames"] += 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("frame", status_dirty=True)

    def _update_per_key_locked(self, key, value):
        if not isinstance(key, str) or not _ACTION_KEY_RE.fullmatch(key):
            return None
        if type(value) not in (int, float):
            return None
        val = float(value)
        if not (math.isfinite(val) and 0.0 <= val <= 1.0):
            return None
        entry = self._per_key_stats.get(key)
        if entry is None:
            if len(self._per_key_stats) >= _MAX_PER_KEY_STATS:
                return val
            self._per_key_stats[key] = [1, val, val]
        else:
            entry[0] += 1
            entry[1] += val
            if val > entry[2]:
                entry[2] = val
        return val

    def record_prediction(self, prediction=None):
        with self._lock:
            self.inputs["predictions"] += 1
            if isinstance(prediction, dict):
                keys_raw = prediction.get("keys")
                has_keys_list = isinstance(keys_raw, (list, tuple))
                is_empty = (len(keys_raw) == 0) if has_keys_list else True
                if is_empty:
                    self._pred_empty += 1
                else:
                    self._pred_non_empty += 1
                conf_raw = prediction.get("confidence")
                conf = None
                if type(conf_raw) in (int, float):
                    cval = float(conf_raw)
                    if math.isfinite(cval) and 0.0 <= cval <= 1.0:
                        conf = cval
                if conf is not None:
                    if conf > self._pred_conf_max:
                        self._pred_conf_max = conf
                    if is_empty:
                        if conf > self._pred_empty_max_conf:
                            self._pred_empty_max_conf = conf
                    else:
                        self._pred_conf_n += 1
                        self._pred_conf_sum += conf
                        if conf < self._pred_conf_min:
                            self._pred_conf_min = conf
                key_map = None
                for field in ("key_confidences", "key_probs", "probs"):
                    candidate_map = prediction.get(field)
                    if isinstance(candidate_map, dict):
                        key_map = candidate_map
                        break
                if key_map is not None:
                    for key, value in key_map.items():
                        val = self._update_per_key_locked(key, value)
                        if val is not None:
                            if val > self._pred_conf_max:
                                self._pred_conf_max = val
                            if is_empty and val > self._pred_empty_max_conf:
                                self._pred_empty_max_conf = val
                elif has_keys_list and conf is not None:
                    for key in keys_raw:
                        self._update_per_key_locked(key, conf)
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("prediction", status_dirty=True)

    def _record_action_event_locked(self, event_name, kind, at_ms, dur_ms):
        if len(self._action_events) == self._action_events.maxlen:
            self._action_events_dropped += 1
        self._action_events.append(
            {
                "at_ms": at_ms,
                "event": event_name,
                "kind": kind,
                "duration_ms": dur_ms,
            }
        )
        stat_entry = self._action_timing.get(event_name)
        if stat_entry is None:
            if len(self._action_timing) < _HISTORY_MAX_ACTION_TYPES:
                self._action_timing[event_name] = [1, dur_ms, dur_ms]
        else:
            stat_entry[0] += 1
            stat_entry[1] += dur_ms
            if dur_ms > stat_entry[2]:
                stat_entry[2] = dur_ms

    def record_input(self, action, *, labels=None, duration_ms=None):
        safe_kind = action if action in _DISPATCH_ACTIONS else ""
        dur_ms = _sanitize_nonneg_float(duration_ms)
        named_events = []
        if isinstance(labels, (list, tuple)):
            for label in labels:
                if _is_allowed_action_event(label):
                    named_events.append(label)
        if not named_events and safe_kind:
            named_events.append(safe_kind)
        with self._lock:
            self.inputs["total"] += 1
            actions = self.inputs["actions"]
            actions[action] = actions.get(action, 0) + 1
            if safe_kind:
                at_ms = self._elapsed_ms_locked()
                self._last_input_at_ms = at_ms
                if safe_kind == "walk_pulse" or any(ev in _MOVE_KEYS for ev in named_events):
                    self._last_move_at_ms = at_ms
                for event_name in named_events:
                    self._record_action_event_locked(event_name, safe_kind, at_ms, dur_ms)
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("input", is_input=True, status_dirty=True)

    def record_gate(self, reason):
        cleaned = _sanitize_drop_reason(reason)
        with self._lock:
            if cleaned not in self.gate_reasons and len(self.gate_reasons) >= _MAX_GATE_REASONS - 1:
                cleaned = "other"
            self.gate_reasons[cleaned] = self.gate_reasons.get(cleaned, 0) + 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("gate", status_dirty=True)

    def record_frame_progress(self, frame_sig):
        if frame_sig is None:
            return
        with self._lock:
            prev = self._last_frame_sig
            self._last_frame_sig = frame_sig
            diff = _frame_sig_diff(prev, frame_sig)
            if diff is not None and math.isfinite(diff):
                self._visual_delta_n += 1
                self._visual_delta_sum += diff
                if diff > _STATIC_FRAME_DIFF_THRESHOLD:
                    self._motion_frames += 1
                    self._static_streak = 0
                    self._last_motion_at_ms = self._elapsed_ms_locked()
                else:
                    self._static_frames += 1
                    self._static_streak += 1
                    if self._static_streak > self._max_static_streak:
                        self._max_static_streak = self._static_streak
            self._state_seq += 1
        self._writer.submit("progress", status_dirty=True)

    def record_short_frame_gap(self):
        with self._lock:
            self._short_frame_gaps += 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("gap", status_dirty=True)

    def record_liveness(self, snap):
        if snap is None:
            return
        raw_state = str(getattr(snap, "state", "") or "")
        state = raw_state if raw_state in _ALLOWED_LIVENESS_STATES else ""
        reason = _sanitize_history_token(getattr(snap, "reason_code", ""), default="", redact_blocked=True)
        evidence = getattr(snap, "evidence", None)
        counters = getattr(snap, "counters", None)
        deadlock_active = bool(evidence.get("deadlock_log_active")) if isinstance(evidence, dict) else False
        rec_done = _sanitize_nonneg_int(counters.get("recoveries_completed")) if isinstance(counters, dict) else 0
        dl_events = _sanitize_nonneg_int(counters.get("deadlock_events")) if isinstance(counters, dict) else 0
        os_hung = _sanitize_nonneg_int(counters.get("os_hung_hits")) if isinstance(counters, dict) else 0
        changed = False
        with self._lock:
            if state:
                if state != self._liveness_state or state not in self._liveness_states:
                    self._liveness_states[state] = self._liveness_states.get(state, 0) + 1
                    changed = True
                self._liveness_state = state
            self._liveness_reason = reason
            self._liveness_allow_play = bool(getattr(snap, "allow_play", False))
            self._liveness_safe_window = bool(getattr(snap, "safe_for_window_calls", False))
            self._liveness_deadlock_active = deadlock_active
            self._liveness_recoveries_completed = max(self._liveness_recoveries_completed, rec_done)
            self._liveness_deadlock_events = max(self._liveness_deadlock_events, dl_events)
            self._liveness_os_hung_hits = max(self._liveness_os_hung_hits, os_hung)
            self.updated_at = _now_iso()
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked() if changed else None
        if status_payload is not None:
            self._write_status_if_newer(seq, status_payload)
        self._writer.submit("liveness", urgent=changed, status_dirty=True)

    def record_drop(self, reason):
        cleaned = _sanitize_drop_reason(reason)
        with self._lock:
            drops = self.inputs["drops"]
            if cleaned not in drops and len(drops) >= self._MAX_DROP_REASONS - 1:
                cleaned = "other"
            drops[cleaned] = drops.get(cleaned, 0) + 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("drop", status_dirty=True)

    def record_veto(self, code, reason, detail=""):
        with self._lock:
            if code in self.vetoes or len(self.vetoes) < _MAX_DIAG_KEYS:
                self.vetoes[code] = self.vetoes.get(code, 0) + 1
            self.last_reason_code = code
            self.last_reason = reason
            if detail:
                self.detail = detail
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("veto", status_dirty=True)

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
            safe_code = _sanitize_history_token(code, default="unknown", redact_blocked=True)
            safe_cat = category if category in _ALLOWED_FAILURE_CATEGORIES else "guard"
            safe_stage = self.current_stage if self.current_stage in _ALLOWED_STAGES else "unknown"
            self._recovery_events.append(
                {
                    "at_ms": self._elapsed_ms_locked(),
                    "code": safe_code,
                    "category": safe_cat,
                    "stage": safe_stage,
                    "waiting": bool(waiting),
                }
            )
            now = _now_iso()
            entry = self._find_stage(self.current_stage)
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = self.state
                entry["at"] = now
                entry["detail"] = detail or code
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            retries = self.retries
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("recovery", urgent=True)
        return retries

    def mark_running(self):
        with self._lock:
            self.state = "running"
            entry = self._find_stage("running")
            now = _now_iso()
            if entry is not None and entry["status"] in ("waiting", "recovering"):
                entry["status"] = "started"
                entry["at"] = now
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("running", urgent=True)

    def fail(self, code, reason, *, category="guard", detail="", cancel_reason=""):
        history_payload = None
        status_payload = None
        seq = 0
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.state = "failed"
            self.reason_code = code
            self.reason = reason
            if cancel_reason:
                self.cancel_reason = cancel_reason
            elif code in _KNOWN_CANCEL_REASONS:
                self.cancel_reason = code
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
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            history_payload = self._build_history_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.flush_and_close(history_payload)

    def finish(self, code, reason, *, detail="", cancel_reason=""):
        history_payload = None
        status_payload = None
        seq = 0
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.state = "stopped"
            self.reason_code = code
            self.reason = reason
            if cancel_reason:
                self.cancel_reason = cancel_reason
            elif code in _KNOWN_CANCEL_REASONS:
                self.cancel_reason = code
            elif code == "cancelled":
                self.cancel_reason = "unknown"
            if not self.last_reason_code:
                self.last_reason_code = code
                self.last_reason = reason
            if detail:
                self.detail = detail
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = "cancelled" if code in ("cancelled", "manual_stop", "app_close", "escape") else "ok"
                entry["at"] = now
            self.updated_at = now
            self.ended_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            history_payload = self._build_history_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.flush_and_close(history_payload)

    def close(self):
        with self._lock:
            payload = None if self.finalized else self._build_history_payload_locked()
        self._writer.flush_and_close(payload)

    def _build_snapshots(self):
        with self._lock:
            return (
                self._state_seq,
                self._build_history_payload_locked(),
                self._build_status_payload_locked(),
            )

    def _build_prediction_stats_locked(self):
        pred_total = self._pred_empty + self._pred_non_empty
        per_key_payload = {
            key: {
                "n": entry[0],
                "mean": round(entry[1] / entry[0], 4),
                "max": round(entry[2], 4),
            }
            for key, entry in self._per_key_stats.items()
        }
        return {
            "empty": self._pred_empty,
            "non_empty": self._pred_non_empty,
            "empty_rate": round(self._pred_empty / pred_total, 4) if pred_total else 0.0,
            "mean_conf": round(self._pred_conf_sum / self._pred_conf_n, 4) if self._pred_conf_n else 0.0,
            "max_conf": round(self._pred_conf_max, 4),
            "empty_max_conf": round(self._pred_empty_max_conf, 4),
            "per_key": per_key_payload,
        }

    def _build_progress_locked(self):
        return {
            "motion_frames": self._motion_frames,
            "static_frames": self._static_frames,
            "static_streak": self._static_streak,
            "max_static_streak": self._max_static_streak,
            "last_motion_at_ms": self._last_motion_at_ms,
            "last_move_at_ms": self._last_move_at_ms,
            "last_input_at_ms": self._last_input_at_ms,
            "mean_visual_delta": round(self._visual_delta_sum / self._visual_delta_n, 3) if self._visual_delta_n else 0.0,
            "short_frame_gaps": self._short_frame_gaps,
        }

    def _build_liveness_status_locked(self):
        return {
            "state": self._liveness_state,
            "reason_code": self._liveness_reason,
            "allow_play": self._liveness_allow_play,
            "safe_for_window_calls": self._liveness_safe_window,
            "deadlock_log_active": self._liveness_deadlock_active,
            "states": dict(self._liveness_states),
            "recoveries_completed": self._liveness_recoveries_completed,
            "deadlock_events": self._liveness_deadlock_events,
        }

    def _build_liveness_history_locked(self):
        return {
            "state": self._liveness_state,
            "reason_code": self._liveness_reason,
            "states": {
                k: _sanitize_nonneg_int(v)
                for k, v in self._liveness_states.items()
                if k in _ALLOWED_LIVENESS_STATES
            },
            "recoveries_completed": _sanitize_nonneg_int(self._liveness_recoveries_completed),
            "deadlock_events": _sanitize_nonneg_int(self._liveness_deadlock_events),
            "os_hung_hits": _sanitize_nonneg_int(self._liveness_os_hung_hits),
        }

    def record_route(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._route_summary = dict(summary)
            self._state_seq += 1

    def record_atlas(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._atlas_summary = dict(summary)

    def record_hud_diag(self, info):
        if not isinstance(info, dict):
            return
        with self._lock:
            self._hud_diag = dict(info)

    def record_combat_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._combat_rl_summary = dict(summary)

    def record_vision_move_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_move_rl_summary = dict(summary)

    def record_vision_loot_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_loot_rl_summary = dict(summary)

    def record_vision_portal_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_portal_rl_summary = dict(summary)

    def record_vision_hideout_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_hideout_rl_summary = dict(summary)

    def record_vision_exit_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_exit_rl_summary = dict(summary)

    def record_meta_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._meta_rl_summary = dict(summary)

    def record_atlas_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._atlas_rl_summary = dict(summary)

    def record_trade_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._trade_rl_summary = dict(summary)

    def record_build_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._build_rl_summary = dict(summary)

    def record_currency_metrics(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._currency_metrics_summary = dict(summary)

    def record_hideout_executor(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._hideout_executor_summary = dict(summary)

    def record_market_price(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._market_price_summary = dict(summary)
            self._state_seq += 1

    def record_build_metrics(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._build_metrics_summary = dict(summary)
            self._state_seq += 1

    def record_rest_schedule(self, summary, *, flush: bool = False):
        if not isinstance(summary, dict):
            return
        status_payload = None
        seq = 0
        with self._lock:
            prev_resting = bool((self._rest_schedule_summary or {}).get("resting"))
            now_resting = bool(summary.get("resting"))
            self._rest_schedule_summary = dict(summary)
            is_terminal = bool(self.finalized or self.state in ("stopped", "failed", "interrupted"))
            if not is_terminal and (now_resting or prev_resting != now_resting or flush):
                self.updated_at = _now_iso()
                if now_resting:
                    self.state = "waiting"
                    self.reason_code = "rest_learning"
                elif prev_resting and not now_resting:
                    if self.state == "waiting":
                        self.state = "running"
                    if self.reason_code == "rest_learning":
                        self.reason_code = ""
            self._state_seq += 1
            if not is_terminal and (flush or prev_resting != now_resting):
                seq = self._state_seq
                status_payload = self._build_status_payload_locked()
        if status_payload is not None:
            self._write_status_if_newer(seq, status_payload)
            self._writer.submit("rest", urgent=True)

    def record_atlas_error(self, error_text):
        text = str(error_text or "").strip()[:200]
        if not text:
            return
        with self._lock:
            self._atlas_last_error = text
            self._state_seq += 1

    def record_atlas_click_result(self, *, action, x, y, ok, reason="ok"):
        with self._lock:
            self._atlas_last_click_result = {
                "action": str(action),
                "x": int(x),
                "y": int(y),
                "ok": bool(ok),
                "reason": str(reason or "ok")[:80],
            }
            self._state_seq += 1

    def record_trade(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._trade_summary = dict(summary)
            self._state_seq += 1

    def record_passive_research(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._passive_research_summary = dict(summary)
            self._state_seq += 1

    def record_endgame_crafting(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._endgame_crafting_summary = dict(summary)
            self._state_seq += 1

    def _build_status_payload_locked(self):
        prediction_stats = self._build_prediction_stats_locked()
        recent_actions = [
            {"at_ms": ev["at_ms"], "event": ev["event"], "kind": ev["kind"]}
            for ev in list(self._action_events)[-_STATUS_MAX_RECENT_ACTIONS:]
        ]
        payload = {
            "session_id": self.session_id,
            "mode": self.mode,
            "mode_label": self.mode_label,
            "pure_vision_ai": self.pure_vision_ai,
            "running": self.running,
            "state": self.state,
            "stage": self.current_stage,
            "stage_label": self.current_label,
            "stages": self.stages[-12:],
            "reason_code": self.reason_code,
            "reason": self.reason,
            "cancel_reason": self.cancel_reason,
            "last_reason_code": self.last_reason_code,
            "last_reason": self.last_reason,
            "detail": self.detail,
            "failure_category": self.failure_category,
            "failures": dict(self.failures),
            "retries": self.retries,
            "vetoes": dict(self.vetoes),
            "recoveries": dict(self.recoveries),
            "liveness": self._build_liveness_status_locked(),
            "inputs": {
                "total": self.inputs["total"],
                "frames": self.inputs["frames"],
                "predictions": self.inputs["predictions"],
                "actions": dict(self.inputs["actions"]),
                "drops": dict(self.inputs["drops"]),
                "gate_reasons": dict(self.gate_reasons),
                "attack_events": dict(self._attack_counts, recent=list(self._attack_recent)),
                "recent_actions": recent_actions,
                "progress": self._build_progress_locked(),
                "prediction_stats": prediction_stats,
            },
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
        }
        walk = getattr(self, "_walk_wire", None)
        if walk is not None:
            payload["walk_exam"] = dict(walk.exam.stats)
        if getattr(self, "score_snapshot", None) is not None:
            payload["score_policy"] = dict(self.score_snapshot)
        if self._route_summary is not None:
            payload["route"] = dict(self._route_summary)
        if self._atlas_summary is not None:
            atlas_payload = dict(self._atlas_summary)
            if self._atlas_last_error is not None:
                atlas_payload["atlas_last_error"] = self._atlas_last_error
            if self._atlas_last_click_result is not None:
                atlas_payload["last_click_result"] = dict(self._atlas_last_click_result)
            payload["atlas_mapping"] = atlas_payload
        if self._trade_summary is not None:
            payload["trade_upgrade"] = dict(self._trade_summary)
        if self._passive_research_summary is not None:
            payload["passive_research"] = dict(self._passive_research_summary)
        if self._endgame_crafting_summary is not None:
            payload["endgame_crafting"] = dict(self._endgame_crafting_summary)
        if self._hud_diag is not None:
            payload["hud_diag"] = dict(self._hud_diag)
        if self._combat_rl_summary is not None:
            payload["combat_rl"] = dict(self._combat_rl_summary)
        if self._vision_move_rl_summary is not None:
            payload["vision_move_rl"] = dict(self._vision_move_rl_summary)
        if self._vision_loot_rl_summary is not None:
            payload["vision_loot_rl"] = dict(self._vision_loot_rl_summary)
        if self._vision_portal_rl_summary is not None:
            payload["vision_portal_rl"] = dict(self._vision_portal_rl_summary)
        if self._vision_hideout_rl_summary is not None:
            payload["vision_hideout_rl"] = dict(self._vision_hideout_rl_summary)
        if self._vision_exit_rl_summary is not None:
            payload["vision_exit_rl"] = dict(self._vision_exit_rl_summary)
        if self._meta_rl_summary is not None:
            payload["meta_rl"] = dict(self._meta_rl_summary)
        if self._atlas_rl_summary is not None:
            payload["atlas_rl"] = dict(self._atlas_rl_summary)
        if self._trade_rl_summary is not None:
            payload["trade_rl"] = dict(self._trade_rl_summary)
        if self._build_rl_summary is not None:
            payload["build_rl"] = dict(self._build_rl_summary)
        if self._currency_metrics_summary is not None:
            payload["currency_metrics"] = dict(self._currency_metrics_summary)
        if self._hideout_executor_summary is not None:
            payload["hideout_executor"] = dict(self._hideout_executor_summary)
        if self._market_price_summary is not None:
            payload["market_price_memory"] = dict(self._market_price_summary)
        if self._build_metrics_summary is not None:
            payload["build_metrics"] = dict(self._build_metrics_summary)
        if self._rest_schedule_summary is not None:
            payload["rest_schedule"] = dict(self._rest_schedule_summary)
        return payload

    def _build_history_payload_locked(self):
        pred_stats = self._build_prediction_stats_locked()
        confidence = {
            "empty": pred_stats["empty"],
            "non_empty": pred_stats["non_empty"],
            "empty_rate": pred_stats["empty_rate"],
            "mean_conf": pred_stats["mean_conf"],
            "min_conf": round(self._pred_conf_min, 4) if self._pred_conf_n else 0.0,
            "max_conf": pred_stats["max_conf"],
            "empty_max_conf": pred_stats["empty_max_conf"],
            "per_key": pred_stats["per_key"],
        }
        drops = _sanitize_drops_map(self.inputs["drops"])
        action_timing = {
            name: {
                "n": entry[0],
                "mean_ms": round(entry[1] / entry[0], 3),
                "max_ms": round(entry[2], 3),
            }
            for name, entry in self._action_timing.items()
            if _is_allowed_action_event(name)
        }
        return {
            "schema_version": _HISTORY_SCHEMA_VERSION,
            "session_id": self.session_id,
            "origin": "session",
            "mode": self.mode if self.mode in _ALLOWED_MODES else "unknown",
            "app_version": self.app_version,
            "model_id": self.model_id,
            "running": bool(self.running),
            "interrupted": False,
            "state": self.state if self.state in _ALLOWED_STATES else "unknown",
            "stage": self.current_stage if self.current_stage in _ALLOWED_STAGES else "unknown",
            "stages": _sanitize_stages_list(self.stages),
            "started_at": _sanitize_iso(self.started_at),
            "updated_at": _sanitize_iso(self.updated_at),
            "ended_at": _sanitize_iso(self.ended_at),
            "duration_ms": self._elapsed_ms_locked(),
            "reason_code": _sanitize_history_token(self.reason_code, default="", redact_blocked=True),
            "last_reason_code": _sanitize_history_token(self.last_reason_code, default="", redact_blocked=True),
            "cancel_reason": self.cancel_reason if self.cancel_reason in _ALLOWED_CANCEL_VALUES else "",
            "failure_category": (
                self.failure_category if self.failure_category in _ALLOWED_FAILURE_CATEGORIES else ""
            ),
            "failures": {cat: _sanitize_nonneg_int(self.failures.get(cat)) for cat in _FAILURE_CATEGORIES},
            "retries": _sanitize_nonneg_int(self.retries),
            "summary": {
                "frames": _sanitize_nonneg_int(self.inputs["frames"]),
                "predictions": _sanitize_nonneg_int(self.inputs["predictions"]),
                "inputs": _sanitize_nonneg_int(self.inputs["total"]),
                "actions": _sanitize_action_counts(self.inputs["actions"]),
                "vetoes": _sanitize_code_counts(self.vetoes),
                "drops_total": sum(drops.values()),
                "gate_reasons": _sanitize_drops_map(self.gate_reasons),
                "progress": self._build_progress_locked(),
                "liveness": self._build_liveness_history_locked(),
            },
            "recoveries": _sanitize_code_counts(self.recoveries),
            "recovery_events": list(self._recovery_events),
            "drops": drops,
            "confidence": confidence,
            "action_events": list(self._action_events),
            "action_events_dropped": self._action_events_dropped,
            "action_timing": action_timing,
        }


def _bridge():
    from . import vision_bridge
    return vision_bridge


def _capture_ok(shot, hwnd, after, *, max_age=.16):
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
    if not (0 <= age <= max_age):
        raise _Stop("게임 화면 프레임이 지연되었습니다.", code="capture_stale", category="guard")


def _predict(predictor, frame):
    pixels = frame.copy()
    pixels[245:, :435] = 0
    return predictor.predict(pixels)


def _healthy(read, path, pid, stamp="ts", max_age=1.25):
    data = read(path)
    now = time.time()
    limit = float(max_age)
    if not (data.get("pid") == pid and data.get("running") is True
            and -0.1 <= now - data.get(stamp, 0) < limit):
        return False
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return -0.1 <= now - mtime < limit


def _maybe_refresh_healthy_hud_diag(
    diag,
    bot,
    frame,
    *,
    zone_kind="",
    now_mono=None,
    last_refresh_mono=-999.0,
    interval_sec=1.5,
):
    """Overwrite stale unsafe_screen hud_diag once healthy ingame HUD frames resume."""
    now = time.monotonic() if now_mono is None else float(now_mono)
    prev = getattr(diag, "_hud_diag", None)
    was_unhealthy = isinstance(prev, dict) and (prev.get("hud") is False or bool(prev.get("detail")))
    if not was_unhealthy and (now - float(last_refresh_mono)) < float(interval_sec):
        return float(last_refresh_mono)
    try:
        diag_fn = getattr(bot, "diagnose_ingame_hud_bgr", None)
        info = diag_fn(frame) if callable(diag_fn) else {}
        if not isinstance(info, dict):
            info = {}
        info["hud"] = True
        info["detail"] = ""
        info["zone_kind"] = str(zone_kind or "")
        est_fn = getattr(bot, "estimate_hp_mp_ratio_bgr", None)
        if callable(est_fn):
            hp_d, mp_d = est_fn(frame)
            info["hp"] = round(float(hp_d), 3)
            info["mp"] = round(float(mp_d), 3)
        diag.record_hud_diag(info)
        return now
    except Exception:
        return float(last_refresh_mono)


def _score_file_snapshot(root_path, *, selected=None):
    if selected is None and (root_path/"offline_review.json").exists():
        from .offline_review import reviewed_policy
        try:
            selected = reviewed_policy(root_path)
        except (ValueError, OSError):
            return None
    score_path = selected or root_path / "score_rl" / "score_policy_v1.npz"
    reward_ai = root_path / "reward_ai" / "reward_net_v1.npz"
    reward_sc = root_path / "score_rl" / "reward_net_v1.npz"
    reward_path = reward_ai if reward_ai.is_file() else reward_sc
    items = []
    for idx, path in enumerate((score_path, reward_path)):
        try:
            if not path.is_file():
                if idx == 0 and selected is not None:
                    return None
                if idx == 0:
                    items.append((0, 0, 0, hashlib.sha256(b"pure_score_run_v1").hexdigest()))
                else:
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


def _interrupted_movement(log,zone,bindings,game_created):
    if not zone or not game_created:
        return set()
    try:
        with log.open("rb") as src:
            src.seek(max(0,log.stat().st_size-32768))
            lines=src.read().splitlines()
        decision,gap=map(json.loads,lines[-2:])
        if (decision["event"]!="decision" or decision["ack"] is not True
                or gap["event"]!="frame_gap" or gap.get("reason")!="focus_lost"
                or gap["source"]!="score_policy" or gap["screen"]!="field" or gap["instance"]!=zone
                or not game_created<=decision["t"] or not 0<=gap["t"]-decision["t"]<=3.
                or any(gap[k]!=decision[k] for k in ("captured","session","instance","screen","source","action"))):
            return set()
        roles=decision["action"].split("+")
        return {k for k,v in bindings.items() if k in (65,68,83,87) and v.startswith("move_") and v in roles}
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return set()


def _require_idle_keyboard():
    key=next((vk for vk in range(8,255) if demo._down(vk)),None)
    if key is not None:
        group=("modifier" if key in _MODIFIER_KEYS else
               "movement" if key in (65,68,83,87,37,38,39,40) else
               "function" if 112<=key<=135 else "other")
        raise _Stop("사용자 키 입력이 해제되기를 기다립니다.",code="hands_off",
                    category="guard",detail="keyboard_"+group)


def _movement_cleanup(run,zone,bindings,created):
    try:
        _require_idle_keyboard()
        return ()
    except _Stop as exc:
        if exc.detail!="keyboard_movement" or run is None or _desktop_idle_seconds()<3.:
            raise
        owned=_interrupted_movement(run.log_path,zone,bindings,created)
        held={k for k in range(8,255) if demo._down(k)}
        if not held or not held.issubset(owned):
            raise
        return tuple(sorted(held))


def _guide_foreground():
    user=ctypes.windll.user32
    pid=ctypes.wintypes.DWORD()
    hwnd=user.GetForegroundWindow()
    return bool(hwnd and user.GetWindowThreadProcessId(ctypes.wintypes.HWND(hwnd),ctypes.byref(pid))
                and pid.value==os.getpid())


def _can_return_focus():
    return _desktop_idle_seconds()>=3. and _guide_foreground()


def _desktop_idle_seconds():
    class LastInput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("ticks", ctypes.c_uint32)]
    value = LastInput()
    value.size = ctypes.sizeof(value)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(value)):
        return 0.
    return ((ctypes.windll.kernel32.GetTickCount() - value.ticks) & 0xffffffff) / 1000.


class FocusRetry:
    def __init__(self):
        self.next_try = 0.
        self.attempts = 0

    def recover(self, now, idle, cancel, attempt, check_foreground, *, immediate=False):
        if cancel.is_set():
            return False
        if not check_foreground():
            if not immediate and (idle < 3. or now < self.next_try):
                return False
            self.attempts += 1
            self.next_try = now + min(15., 2. * self.attempts)
            attempt()
            if cancel.is_set() or not check_foreground():
                return False
        self.next_try = 0.
        self.attempts = 0
        return True


def _activate_game(controller, target, *, cancel=None, retry=False):
    hwnd, pid, created = target
    if created is None or controller.game_target() != (hwnd, pid):
        raise demo._End("target_changed")
    demo._verify(target)
    demo._guard()
    _hands_off()
    if not (retry and _can_return_focus()):
        _require_idle_keyboard()
    if cancel is not None and cancel.is_set():
        return False
    try:
        if controller.FocusRecovery.restore(
            ctypes.windll.user32,
            ctypes.windll.kernel32.GetCurrentThreadId(),
            ctypes.wintypes.HWND(hwnd),
        ):
            return True
        if not retry or _desktop_idle_seconds() < 3. or (cancel is not None and cancel.is_set()):
            return False
        import pythoncom
        from win32com.client import Dispatch
        pythoncom.CoInitialize()
        try:
            app = Dispatch("WScript.Shell")
            if controller.game_target() != (hwnd, pid) or (cancel is not None and cancel.is_set()):
                return False
            demo._verify(target)
            demo._guard()
            _hands_off()
            _require_idle_keyboard()
            if _desktop_idle_seconds() >= 3.:
                app.AppActivate(int(pid))
            return demo._target(target) == target
        finally:
            pythoncom.CoUninitialize()
    except (demo._End, _Stop):
        raise
    except Exception:
        return False


def _mouse_down():
    return any(demo._down(k) for k in _MOUSE_KEYS)


def _modifier_down():
    return any(demo._down(k) for k in _MODIFIER_KEYS)


def _check_pending_releases(path, bindings=()):
    keys = {*bindings, *_MOUSE_KEYS, *_MODIFIER_KEYS, 9, 32}
    raw = path.read_text(encoding="ascii").strip() if path.exists() else ""
    if re.fullmatch(r"vk:[0-9]{1,3}(?:,[0-9]{1,3})*", raw):
        keys.update(int(key) for key in raw[3:].split(","))
    elif path.exists():
        keys.update(range(48, 58))
        keys.update(range(65, 91))
    if any(not 1 <= key <= 254 or demo._down(key) for key in keys):
        raise _Stop("이전 입력의 해제가 확인되지 않아 중지했습니다.", code="emergency_stop", category="guard")
    path.unlink(missing_ok=True)


def _flag_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip().upper()
    except OSError:
        return ""


def _write_json_retry(
    bot,
    path,
    data,
    cancel,
    *,
    code,
    message,
    category="worker",
    stop_label="가이드 AI를 중지했습니다.",
    mode_label="가이드 AI",
):
    for delay in (0.0, 0.005, 0.01, 0.02):
        if delay:
            if cancel.is_set():
                raise _cancel_stop(cancel, stop_label, mode_label)
            if demo._down(27):
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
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


def _is_valid_idle_prediction(prediction):
    if not isinstance(prediction, dict):
        return False
    keys = prediction.get("keys")
    if not isinstance(keys, list) or len(keys) != 0:
        return False
    conf = prediction.get("confidence")
    if type(conf) not in (int, float) or not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        return False
    cursor = prediction.get("cursor")
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return False
    u, v = cursor
    if type(u) not in (int, float) or type(v) not in (int, float):
        return False
    if not (math.isfinite(u) and math.isfinite(v)):
        return False
    return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0


def _actions_in_cooldown(actions, now):
    ready = getattr(actions, "_ready", None)
    if not isinstance(ready, dict):
        return False
    for until in ready.values():
        if type(until) in (int, float) and math.isfinite(until) and now < until:
            return True
    return False


def _feedback_opportunity_ready(feedback):
    if feedback is None:
        return False
    if not callable(getattr(feedback, "offer_opportunity", None)):
        return False
    if getattr(feedback, "enabled", True) is False:
        return False
    if getattr(feedback, "legacy", False) is True:
        return False
    done = getattr(feedback, "done", None)
    if done is not None and callable(getattr(done, "is_set", None)) and done.is_set() is True:
        return False
    used = getattr(feedback, "_opp_used", None)
    budget = getattr(feedback, "opportunity_budget", None)
    if type(used) is int and type(budget) is int and used >= budget:
        return False
    return True


def _tracker_float(tracker, attr, default, *, low, high):
    val = getattr(tracker, attr, None)
    if type(val) in (int, float) and math.isfinite(val):
        return min(high, max(low, float(val)))
    return default


def _tracker_has_evidence(tracker):
    for attr in ("_evade_start", "_attack_start", "_move_start"):
        val = getattr(tracker, attr, None)
        if type(val) in (int, float) and math.isfinite(val):
            return True
    return False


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
        stop_label = "연습 AI를 중지했습니다." if practice is True else "가이드 AI를 중지했습니다."
        mode_label = "미리보기" if preview is True else ("연습 AI" if practice is True else "가이드 AI")
        if cancel.is_set():
            code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
            if category:
                diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
            else:
                diag.finish(code, msg, cancel_reason=cancel_reason)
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
        if preview:
            bridge = _bridge()
            if not (folder / "candidate.pt").is_file():
                msg = "학습된 후보 모델이 없습니다."
                diag.fail("missing_model", msg, category="guard")
                return msg
            files = (folder / "candidate.pt", folder / "metrics.json")
            baseline = demo._flags(files)
            snapshot = _file_snapshot(files)
            if snapshot is None:
                msg = "모델 파일을 읽을 수 없어 시작할 수 없습니다."
                diag.fail("model_corrupt", msg, category="guard")
                return msg
            if isinstance(snapshot, tuple) and snapshot and isinstance(snapshot[0], tuple) and len(snapshot[0]) >= 4:
                diag.set_model_id(snapshot[0][3])
            if expected_files is not None and snapshot != expected_files:
                msg = "모델 파일이 변경되어 시작할 수 없습니다."
                diag.fail("model_changed", msg, category="guard")
                return msg
            if demo._flags(files) != baseline or _file_snapshot(files) != snapshot:
                msg = "모델 파일이 변경되어 시작할 수 없습니다."
                diag.fail("model_changed", msg, category="guard")
                return msg
        else:
            bridge = None
            files = ()
            baseline = ()
            snapshot = _score_file_snapshot(root_path)
            if snapshot is None:
                msg = "모델 파일을 읽을 수 없어 시작할 수 없습니다."
                diag.fail("model_corrupt", msg, category="guard")
                return msg
            if isinstance(snapshot, tuple) and snapshot and isinstance(snapshot[0], tuple) and len(snapshot[0]) >= 4:
                diag.set_model_id(snapshot[0][3])
            if expected_files is not None and snapshot != expected_files:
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
        if not diag.finalized:
            if cancel.is_set():
                code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
                if category:
                    diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
                else:
                    diag.finish(code, msg, cancel_reason=cancel_reason)
                return msg
            diag.finish("stopped", stop_label)
        return diag.reason or stop_label
    except _Stop as exc:
        msg = str(exc)
        if diag is not None and not diag.finalized:
            if exc.category:
                diag.fail(
                    exc.code,
                    msg,
                    category=exc.category,
                    detail=exc.detail,
                    cancel_reason=exc.cancel_reason,
                )
            else:
                diag.finish(exc.code, msg, detail=exc.detail, cancel_reason=exc.cancel_reason)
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
        if diag is not None:
            diag.close()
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
                try:
                    if read(bot.WORKER_FILE).get("pid") == proc.pid:
                        result = bot.call_worker("shutdown")
                        if isinstance(result, dict) and result.get("pendingReleases"):
                            raise _Stop("이전 입력 해제를 확인하지 못해 중지했습니다.",
                                        code="emergency_stop", category="guard")
                finally:
                    try:
                        proc.wait(2)
                    except subprocess.TimeoutExpired:
                        try:
                            if getattr(session, "guided_only", False):
                                failure = Path(bot.WORKER_FILE).parent / "guided_release_failed.flag"
                                if not failure.exists():
                                    failure.write_text("unverified", encoding="ascii")
                        finally:
                            proc.terminate()
                            proc.wait(2)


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
        elif skill and (code == 2 or (code == 5 and skill[1] == "2") or 48 <= code <= 57 or 65 <= code <= 90):
            slot = int(skill[1])
            action = "mouse_right" if code == 2 else f"skill_{slot}"
            slots[action] = slot
            bindings[code] = action
        elif name == "use_dodge_roll" and (code == 32 or 65 <= code <= 90):
            bindings[code] = "dodge"
        elif name == "use_flask_in_slot1" and (48 <= code <= 57 or 65 <= code <= 90):
            bindings[code] = "flask"
        elif name == "open_map" and code == 9:
            bindings[code] = "open_tab_map"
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


def _is_mock_object(obj):
    if type(obj).__module__ != "unittest.mock":
        return False
    from unittest.mock import NonCallableMock
    return isinstance(obj, NonCallableMock)


def _is_hex32(value):
    return type(value) is str and len(value) == 32 and all(ch in _HEX_LOWER_CHARS for ch in value)


def _valid_vision_hold_attack(attack):
    if type(attack) is not str:
        return False
    if attack in ("", "right"):
        return True
    return attack.startswith("channel:") and len(attack) == 9 and attack[8] in _APPROVED_CHANNEL_KEYS


class _WalkWire:
    def __init__(self, exam):
        self.exam = exam
        self.last_seq = {}
        self.source = None
        self.frame = None

    def interrupt(self):
        self.frame = None
        try:
            self.exam.interrupt()
        except Exception:
            pass

    def begin(self, frame, zone_key, zone_kind, after, base, source=None):
        if self.source != source:
            self.interrupt()
            self.source = source
        self.frame = frame
        self.zone = dict(zone_key=zone_key, zone_kind=zone_kind)
        self.after = after
        self.base = base
        self.keys = list(base.get("keys") or [])
        self.calls = []
        try:
            self.exam.observe(frame, **self.zone, now=after)
        except Exception:
            self.interrupt()

    def record(self, action, params, result, now):
        if self.frame is not None:
            self.calls.append((action, params, result, now))

    def finish(self, actions, pred, candidate, approved, *, validated=None):
        if self.frame is None:
            return
        try:
            if not approved:
                self.interrupt()
                return
            if getattr(actions, "last_hold_was_keep", False) and not self.calls:
                if isinstance(self.zone, dict) and hasattr(self.exam, "touch_keep"):
                    self.exam.touch_keep((self.zone.get("zone_key", ""), self.zone.get("zone_kind", "")), self.after)
                return
            if len(self.calls) != 1:
                self.interrupt()
                return
            action, params, result, now = self.calls[0]
            keys = pred["keys"]
            if candidate is None:
                matched = pred is self.base and keys == self.keys
            else:
                matched = (pred is candidate["pred"] and keys == candidate["keys"]
                           and params.get("direction") == candidate["dir"])
            owner = actions.owner
            seq = params.get("seq")
            if not (
                matched and all(k in _MOVE_KEYS for k in self.keys)
                and action == "vision_hold" and _valid_vision_hold_params(params)
                and params["direction"] and params["attack"] == ""
                and params["owner"] == owner and seq > self.last_seq.get(owner, 0)
                and sorted(keys) == sorted(_vision_hold_labels(params, {}))
                and isinstance(result, dict) and result.get("ok") is True
                and result.get("owner", owner) == owner
                and type(result.get("seq")) is int and result["seq"] == seq
                and result.get("direction") == params["direction"] and result.get("attack") == ""
                and not _is_cooldown_result(result)
                and not any(result.get(k) for k in ("error", "skipped", "vetoed", "dropped", "redirected", "stale", "cooldown", "interrupted"))
                and 0 <= now - self.after < _action_stale_limit_sec(mouse_curve_dispatched=False)
            ):
                self.interrupt()
                return
            frame = self.frame
            if validated is not None:
                frame, captured = validated
                if not self.after < captured <= now:
                    self.interrupt()
                    return
                self.exam.observe(frame, **self.zone, now=captured)
            self.last_seq[owner] = seq
            self.exam.ack(frame, direction=params["direction"], **self.zone, seq=seq, now=now)
        except Exception:
            self.interrupt()
        finally:
            self.frame = None


def _valid_vision_hold_params(params):
    if not isinstance(params, dict):
        return False
    required = {"direction", "attack", "leaseMs", "seq", "owner"}
    if "aimX" in params or "aimY" in params:
        if not params.get("attack") or not all(type(params.get(k)) is int for k in ("aimX", "aimY")):
            return False
        required.update(("aimX", "aimY"))
    if set(params) != required:
        return False
    direction = params["direction"]
    attack = params["attack"]
    lease_ms = params["leaseMs"]
    seq = params["seq"]
    owner = params["owner"]
    return (
        type(direction) is str
        and direction in _CANONICAL_DIRECTIONS
        and _valid_vision_hold_attack(attack)
        and type(lease_ms) is int
        and (lease_ms == _VISION_HOLD_LEASE_MS
             or (attack.startswith("channel:") and 0 < lease_ms < _VISION_HOLD_LEASE_MS))
        and type(seq) is int
        and seq > 0
        and _is_hex32(owner)
    )


def _valid_vision_release_params(params):
    if not isinstance(params, dict):
        return False
    if set(params) != {"owner", "seq"}:
        return False
    return (
        _is_hex32(params["owner"])
        and type(params["seq"]) is int
        and params["seq"] > 0
    )


def _vision_hold_labels(params, bindings):
    if not isinstance(params, dict):
        return []
    labels = []
    direction = params.get("direction")
    if type(direction) is str and direction:
        for part in direction.split("+"):
            if part in ("up", "down", "left", "right"):
                labels.append("move_" + part)
    attack = params.get("attack")
    if attack == "right":
        labels.append("mouse_right")
    elif type(attack) is str and attack.startswith("channel:") and len(attack) == 9:
        key_label = bindings.get(ord(attack[8])) if isinstance(bindings, dict) else None
        if type(key_label) is str and _ACTION_KEY_RE.fullmatch(key_label):
            labels.append(key_label)
    return labels


_CLICK_BUTTON_BINDINGS = {
    "left": (1, "mouse_left"),
    "right": (2, "mouse_right"),
    "middle": (4, "mouse_middle"),
    "x1": (5, "skill_2"),
    "x2": (6, "mouse_x2"),
}


def _sent_command_labels(command, params, choice, bindings):
    if command == "vision_hold":
        return _vision_hold_labels(params, bindings)
    if command == "click":
        button = params.get("button") if isinstance(params, dict) else None
        vk, default_label = _CLICK_BUTTON_BINDINGS.get(button or "left", (1, "mouse_left"))
        bound_label = bindings.get(vk) if isinstance(bindings, dict) else None
        return [bound_label if isinstance(bound_label, str) and bound_label else default_label]
    if command == "press_key":
        key = params.get("keys", "")
        code = {"Space": 32, "tab": 9}.get(key, ord(key) if len(key) == 1 else None)
        label = bindings.get(code)
        return [label] if label else []
    if command in ("game_panel", "market_text"):
        label = getattr(choice, "label", "") or command
        return [label]
    return []


def _sustained_step_fn(actions):
    if actions is None:
        return None
    if _is_mock_object(actions):
        fn = actions.__dict__.get("step_sustained")
        return fn if callable(fn) else None
    fn = getattr(actions, "step_sustained", None)
    return fn if callable(fn) else None


def _actions_holding(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return False
    return getattr(actions, "holding", False) is True


def _actions_held_keys(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return frozenset()
    raw = getattr(actions, "held_keys", None)
    if isinstance(raw, (set, frozenset, list, tuple)):
        return frozenset(k for k in raw if type(k) is str)
    return frozenset()


def _actions_held_attack(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return ""
    raw = getattr(actions, "held_attack", "")
    return raw if type(raw) is str else ""


def _actions_holding_right(actions):
    if not _actions_holding(actions):
        return False
    if "mouse_right" in _actions_held_keys(actions):
        return True
    return _actions_held_attack(actions) in ("right", "mouse_right")


def _hands_off(*, allow_right=False):
    mouse_keys = tuple(k for k in _MOUSE_KEYS if not (allow_right and k == 2))
    _require(
        not any(demo._down(k) for k in (*mouse_keys, *_MODIFIER_KEYS)),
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


def _dispatch(call, lost, action, params, *, allow_own_right=False, allow_m4=False, hold_deadline=None,
              reservation=None, observed_at=None, observed_client=None, approved_key=None, approved_action=None,
              approved_gesture=None):
    unsent = True
    try:
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        _require(
            action in _DISPATCH_ACTIONS,
            "허용되지 않은 입력 동작이 차단되었습니다.",
            code="dispatch_invalid_action",
            category="guard",
        )
        _hands_off(allow_right=allow_own_right)
        if action == "click":
            _require(
                set(params) in (
                    {"button", "x", "y", "aimed", "holdMs"},
                    {"button", "x", "y", "aimed", "holdMs", "ctrl"},
                )
                and ((params["button"] in ("left", "right") and params["holdMs"] == 40)
                     or (allow_m4 and params["button"] == "x1" and params["holdMs"] == 45 and "ctrl" not in params))
                and params["aimed"] is True
                and ("ctrl" not in params or params["ctrl"] is True)
                and type(params["x"]) is type(params["y"]) is int,
                "클릭 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_click",
                category="guard",
            )
        elif action == "vision_hold":
            _require(
                _valid_vision_hold_params(params),
                "홀드 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_hold",
                category="guard",
            )
        elif action == "vision_release":
            _require(
                _valid_vision_release_params(params),
                "해제 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_release",
                category="guard",
            )
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        unsent = False
        if action != "vision_release" and observed_at is not None:
            params = dict(params, observedMs=int(observed_at * 1000), observedClient=list(observed_client))
            if action == "click":
                params.update(approvedGesture=approved_gesture, approvedAction=approved_action)
            elif action == "press_key":
                if not approved_key or not approved_action or params.get("keys") != approved_key:
                    return {"ok": False, "vetoed": "key_not_approved"}
                params["approvedKey"] = approved_key
                params["approvedAction"] = approved_action
            elif action == "vision_hold" and params.get("attack"):
                if not approved_action or not re.fullmatch(r"skill_[1-8]", approved_action):
                    return {"ok": False, "vetoed": "attack_not_approved"}
                params["approvedAction"] = approved_action
        result = call(action, params)
        if not isinstance(result, dict):
            raise _Stop("입력 워커 응답 형식이 올바르지 않습니다.", code="worker_dispatch", category="worker")
        if result.get("pendingReleases"):
            raise _Stop("Ctrl 또는 마우스 해제가 확인되지 않아 입력을 중단했습니다.",
                        code="emergency_stop", category="guard")
        if result.get("emergencyStopped") or result.get("error") == "EMERGENCY_STOPPED":
            raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
        if result.get("nativeFatal"):
            raise _Stop("입력 워커 내부 오류가 발생했습니다.", code="worker_native_fatal", category="worker")
        if reservation is not None and action == "click":
            unsent = (not any(result.get(k) for k in ("clicks","interrupted","redirected","sent"))
                      and bool(result.get("vetoed") or result.get("skipped") or _is_cooldown_result(result)
                               or result.get("error") in ("GAME_NOT_FOREGROUND","OUTSIDE_GAME","STOPPED","NO_WINDOW")))
        if _is_cooldown_result(result) or result.get("vetoed"):
            return result
        err = str(result.get("error") or "")
        if err == "GAME_NOT_FOREGROUND":
            raise _Stop("게임 창 포커스가 해제되어 대기합니다.", code="focus_lost", category="focus")
        if err == "STOPPED":
            raise _Stop("워커 중지 신호가 감지되었습니다.", code="worker_stopped_flag", category="worker")
        _require(
            result.get("ok") is True and not err,
            "입력 워커 호출에 실패했습니다.",
            code="worker_dispatch",
            category="worker",
            detail=err,
        )
        if action == "vision_hold":
            _require(
                result.get("direction") == params["direction"]
                and result.get("attack") == params["attack"]
                and type(result.get("seq")) is int
                and result.get("seq") == params["seq"],
                "입력 워커 홀드 응답 검증에 실패했습니다.",
                code="worker_dispatch",
                category="worker",
            )
        return result
    except Exception:
        lost.set()
        raise
    finally:
        if unsent and reservation is not None and action == "click":
            reservation.cancel_unsent()


def _clear_aim(bot, frame, point, *, allow_ground_label=False):
    from .vision_atlas_mapping import is_point_in_equipped_danger_zone
    from .vision_score_scene import _is_destroy_confirm_danger_point, _is_inventory_panel_open
    x, y = point
    _require(
        12 <= x <= 947 and 12 <= y <= 563,
        "조준 좌표가 안전 영역 경계에 있어 보류했습니다.",
        code="aim_out_of_bounds",
        category="guard",
    )
    if _is_inventory_panel_open(frame):
        _require(
            not is_point_in_equipped_danger_zone(x / 960.0, y / 576.0),
            "장착 장비 보호 구역 조준이 차단되었습니다.",
            code="equipped_danger_zone_blocked",
            category="guard",
        )
    _require(
        not _is_destroy_confirm_danger_point(frame, x, y),
        "아이템 파괴 확인창의 파괴 버튼 클릭이 차단되었습니다.",
        code="destroy_confirm_blocked",
        category="guard",
    )


def _confirmed(previous, point):
    return previous is not None and sum((a-b)**2 for a, b in zip(previous, point)) <= 32**2


def _skill_role_for_name(name, meta):
    if not isinstance(name, str) or not name:
        return "unknown"
    entry = meta.get(name) if isinstance(meta, dict) else None
    if isinstance(entry, (tuple, list)) and len(entry) >= 2 and isinstance(entry[1], str) and entry[1]:
        return entry[1]
    if name == "Escape_Shot":
        return "retreat"
    return "unknown"


def _resolve_role_by_key(frame, keys, slots):
    from . import skill_bar
    if not isinstance(keys, (list, tuple)) or not isinstance(slots, dict):
        return {}
    roles = {}
    meta = None
    for action in keys:
        if not isinstance(action, str) or action not in slots or action in roles:
            continue
        slot = slots[action]
        if type(slot) is not int or not (1 <= slot <= 8):
            continue
        name = skill_bar.identify(frame, slot)
        if not isinstance(name, str) or not name:
            roles[action] = "unknown"
            continue
        if meta is None:
            cat = skill_bar.catalog()
            meta = cat[1] if isinstance(cat, tuple) and len(cat) >= 2 and isinstance(cat[1], dict) else {}
        roles[action] = _skill_role_for_name(name, meta)
    return roles


def _score_skill(frame, action, slot, bindings):
    from . import skill_bar
    if action == "skill_4" and slot == 4 and bindings.get(81) == action and skill_bar.weapon_q(frame):
        return "weapon_q", "buff"
    name = skill_bar.identify(frame,slot)
    if action == "skill_2" and bindings.get(5) == action:
        return (name,"buff") if name == "Ice-Tipped_Arrows" else (None,"unknown")
    role = _skill_role_for_name(name,skill_bar.catalog()[1])
    if role == "buff" and name != "Barrage":
        return None,"unknown"
    return name,role


def _score_skill_frame(frame,raw):
    if raw is None or raw.shape[:2]==(576,960):
        return frame
    import cv2
    return cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)


def _score_controls(frame,bindings,slots,selected_keys=None):
    controls = {k:"" for k in bindings.values() if k not in slots and (selected_keys is None or k in selected_keys)}
    if bindings.get(1) == "mouse_left" and (selected_keys is None or "mouse_left" in selected_keys):
        from . import skill_bar
        if skill_bar.identify(frame,1) == "Freezing_Mark":
            controls["mouse_left"] = "Freezing_Mark"
    for action,slot in slots.items():
        if selected_keys is not None and action not in selected_keys:
            continue
        name,role = _score_skill(frame,action,slot,bindings)
        if name and role in ("primary","channel","area","retreat","buff"):
            controls[action] = name
    return controls


def _build_combat_exam_observation(scene, score_run, decision):
    bars_now = tuple(scene.bars) if scene and getattr(scene, "bars", None) else ()
    bar_count = len(bars_now)
    count = max(bar_count, int(score_run.enemy > 0))
    if bars_now:
        near_bar = min(bars_now, key=lambda b: abs(b[0] - 480) + abs(b[1] - 288))
        perf_target_xy = (round(near_bar[0] / 960.0, 4), round(near_bar[1] / 576.0, 4))
    elif (
        count > 0
        and decision is not None
        and isinstance(decision.action.point, (tuple, list))
        and len(decision.action.point) >= 2
    ):
        perf_target_xy = (
            round(decision.action.point[0] / 960.0, 4),
            round(decision.action.point[1] / 576.0, 4),
        )
    else:
        perf_target_xy = None
    return count, bar_count, perf_target_xy


def _build_combat_exam_ack_metrics(scene):
    ack_bars = len(scene.bars) if scene and getattr(scene, "bars", None) else 0
    return ack_bars, bool(ack_bars > 0), max(1, ack_bars)


def _score_walk_zone_key(perf_zone_name, instance_key):
    return str(perf_zone_name or "").strip() or str(instance_key or "").strip()


def _record_session_exception(root_dir, exc, tb_text):
    exc_name = type(exc).__name__
    trimmed_tb = str(tb_text or "").strip()[-4000:]
    loc = ""
    matches = re.findall(r'File "([^"]+)", line (\d+)', trimmed_tb)
    if matches:
        fname, lineno = matches[-1]
        loc = f" @ {Path(fname).name}:{lineno}"
    msg = str(exc).strip()
    detail = f"{exc_name}: {msg}{loc}" if msg else f"{exc_name}{loc}"
    detail = detail[:300]
    if root_dir is not None:
        try:
            log_path = Path(root_dir) / "session_exception.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {detail}\n{trimmed_tb}\n\n")
        except Exception:
            pass
    return detail


def _score_capture(observe,frame,raw,cursor,stamp):
    from functools import lru_cache
    @lru_cache(maxsize=1)
    def read(recheck=False):
        if recheck:
            return observe(frame,raw,cursor,stamp,recheck=True)
        return observe(frame,raw,cursor,stamp)
    return read


def _score_decision(run,frame,**context):
    import cv2
    try:
        return run.offer(frame,**context)
    except (ValueError,ArithmeticError,cv2.error) as error:
        raise _Stop("현재 화면 판단을 다시 시도합니다.",code="score_frame_invalid",
                    category="guard",detail=type(error).__name__) from error


def _score_frame_barrier(previous,now,completed):
    return max(previous,completed,now-.016)


def _next_score_capture(previous,completed,acknowledged):
    return max(previous,completed,acknowledged)


def _renewal_frame_matches(command,action,held,acknowledged,captured,completed,now):
    return (command=="vision_hold" and action.kind=="play" and bool(held)
            and held==frozenset(action.keys) and captured==completed
            and 0.<captured-acknowledged<action.duration and 0.<=now-captured<=.35)


def _score_frame_safety(frame, *, inspected_panel=None):
    from ui_header_detector import detect_ui_headers
    from . import panels as _panels
    from .vision_atlas_mapping import _detect_inventory_panel_header
    from .vision_score_scene import _close_button, _stash_close, stash_border_only
    if demo._chat(frame):
        panels = set(detect_ui_headers(frame).visible_panels)
        if not demo._stash_grid_chat_override(frame, panels):
            close = _stash_close(frame)
            inv_close = _close_button(frame, (929, 23, 953, 54))
            occluded_title = False
            if (
                not close
                and inv_close
                and _detect_inventory_panel_header(frame, 576, 960, client_y=True)
                and any(stash_border_only(frame, (cx, inv_close[1])) for cx in (294, 327))
            ):
                t_rows = _panels.passive_text(frame[18:58, 98:248])
                occluded_title = len(t_rows) == 1 and bool(re.fullmatch(r"보관[함합]", "".join(t_rows[0]["text"].split())))
            stash_ok = bool(
                inv_close
                and _detect_inventory_panel_header(frame, 576, 960, client_y=True)
                and ((close and stash_border_only(frame, close)) or occluded_title)
            )
            if (not stash_ok and inspected_panel is not None and not close and inv_close
                    and inspected_panel.close and inspected_panel.same_passive_grid(frame)
                    and _detect_inventory_panel_header(frame,576,960,client_y=True)
                    and stash_border_only(frame,inspected_panel.close)):
                stash_ok=True
            if not stash_ok:
                return "채팅 입력창"
    return ""


def _in_chat_box(point):
    return point is not None and point[0] < 350 and 390 <= point[1] <= 475


def _score_chat_action_allowed(detail, choice, command=None, point=None, *, covered=False):
    if detail != "채팅 입력창":
        return False
    if covered and choice is not None and choice.kind == "hover" and choice.label == "unread":
        return True
    if command in ("press_key", "vision_hold"):
        return False
    if choice is not None and choice.kind in ("panel", "play"):
        return False
    pt = point if point is not None else (choice.point if choice is not None else None)
    return pt is not None and not _in_chat_box(pt)


def _score_aim_safe(bot,frame,point,right=False,panel_veto=None,*,pool=None,check=None):
    from ui_header_detector import frame_headers
    from .vision_score_scene import is_safe_grid_point
    if check:
        with frame_headers(frame):
            check(frame)
    if (not isinstance(point, (tuple, list)) or len(point) < 2
            or not (isinstance(point[0], (int, float)) and isinstance(point[1], (int, float)))
            or not (math.isfinite(point[0]) and math.isfinite(point[1]))
            or not is_safe_grid_point(point[0], point[1])):
        _require(
            False,
            "조준 좌표가 안전 영역 경계에 있어 보류했습니다.",
            code="aim_out_of_bounds",
            category="guard",
        )
    _clear_aim(bot,frame,point)
    return True,""


def _attach_hideout_atlas_check(observed, progress):
    from dataclasses import replace
    checked = bool(getattr(progress, "checked", False))
    signals = tuple(s for s in observed.signals if s != "atlas_check_available") if checked else observed.signals
    flag = "atlas_checked" if checked else "atlas_check_available"
    if flag not in signals:
        signals = signals + (flag,)
    return replace(observed, signals=signals) if signals != observed.signals else observed


def _score_map_scene(scene, frame, raw, guard, bot, now, detail, panel_veto=None, *, fresh=False):
    from dataclasses import replace
    from .vision_score_scene import has_tab_overlay_map
    if guard is None:
        return scene
    if (scene is None or raw is None or detail == "일시정지 메뉴 또는 대화창"
            or "pause_dismiss" in scene.signals
            or ("chat_open" in scene.signals and "covered" not in scene.signals)
            or scene.screen not in ("field","hideout")
            or (scene.screen=="hideout" and not scene.inventory_closed)):
        guard.reset_streak()
        return scene
    if has_tab_overlay_map(raw):
        guard.reset_streak()
        return replace(scene,signals=scene.signals+("tab_map_visible",))
    if guard.can_open(bot.count_tab_overlay_wall_pixels_bgr(frame),now,fresh=fresh):
        return replace(scene,signals=scene.signals+("tab_map_closed",))
    return scene


def _rejection_code(code,detail):
    known=("stale_observation","lost_focus","cursor_move_failed","guard_unavailable",
           "guarded_click","unexpected_click",
           "binding_changed","unaimed_click","cursor_moved","OUTSIDE_GAME","NO_WINDOW")
    if code in ("worker_dispatch","worker_rejected") and isinstance(detail,str) and detail in known:
        return code+"_"+detail
    return code


def _command_executed(result):
    return (isinstance(result, dict) and result.get("ok") is True and not _is_cooldown_result(result)
            and not any(result.get(k) for k in ("error", "skipped", "redirected", "vetoed",
                                                 "dropped", "stale", "interrupted")))


def _command_observation(command,choice,prior,view):
    from .vision_score_scene import stable_interaction
    current=view()
    if choice.kind in ("play","panel"):
        return current
    if prior is None or current is None or prior.screen!=current.screen:
        return None
    if (command=="click" and choice.label=="stash"
            and not stable_interaction(prior,current,choice.point)):
        return None
    return current


def _guided_recheck(choice, screen, scene, bound, captured, now):
    from .vision_score_scene import guided_action_present
    return 0 <= now - captured <= .35 and guided_action_present(choice, screen, scene, bound)


def _input_check_evidence(choice,screen,scene,bound,captured,now,stage,*,check_age=True):
    from .vision_score_scene import guided_action_present,world_scope,_confirmation_visible
    age=now-captured
    if check_age and not 0<=age<=.35:
        reason="stale"
    elif scene is None or scene.screen!=screen:
        reason="scene"
    elif "review_denied" in scene.signals:
        reason="review_denied"
    elif _confirmation_visible(scene.frame):
        reason="confirmation"
    elif set(scene.signals).intersection(("chat_open","esc_pause","unknown_panel","pause_dismiss")):
        reason="blocked_ui"
    elif screen=="field" and (scope:=world_scope(scene))[0]=="none":
        reason=scope[1]
    elif not set(choice.keys).issubset(bound):
        reason="binding"
    elif guided_action_present(choice,screen,scene,bound):
        reason="present"
    elif screen=="field" and scope[0]=="keyboard_motion":
        reason="restricted_input"
    elif not choice.point:
        reason="control_unavailable"
    elif not scene.bars:
        reason="target_missing"
    else:
        reason="aim_changed"
    return dict(stage=stage,reason=reason,age_ms=round(age*1000),bars=len(scene.bars) if scene else 0)


def _hold_rejection(choice,screen,scene,controls,captured,checked,released,present):
    evidence=_input_check_evidence(choice,screen,scene,controls,captured,checked,"hold",check_age=False)
    evidence["release_ms"]=round(1000*(released-checked))
    if present:
        evidence["reason"]="target_changed"
    return evidence


def _guided_key(choice, bindings):
    if choice.kind == "panel" and choice.label == "open_tab_map":
        return "tab" if bindings.get(9) == choice.label else None
    if choice.kind != "play":
        return None
    keys = set(choice.keys) - _MOVE_KEYS
    codes = [code for code, name in bindings.items() if name in keys and code not in _MOUSE_KEYS]
    if len(keys) != 1 or len(codes) != 1:
        return None
    code = codes[0]
    return "Space" if code == 32 else chr(code)


def _guided_command_matches(choice, command, params, rect, bindings, sent=()):
    if command == "vision_release":
        return True
    if sent and command != "vision_hold":
        return False
    aimed_hold = command == "vision_hold" and params.get("attack")
    aimed_key = command == "press_key" and (choice.point or "aimX" in params or "aimY" in params)
    if command in ("mouse_curve", "click") or aimed_hold or aimed_key:
        if choice.kind not in ("play", "hover", "click", "transfer"):
            return False
        if not choice.point:
            return False
        x, y = choice.point
        left, top, width, height = rect
        actual_point = (params.get("aimX"), params.get("aimY")) if aimed_hold or aimed_key else (params.get("x"), params.get("y"))
        if actual_point != (left + round(width*x/960), top + round(height*y/576)):
            return False
    if command in ("mouse_curve", "click"):
        if command == "mouse_curve":
            return True
        if choice.kind in ("click", "transfer"):
            return (params.get("button") == "left" and bool(params.get("ctrl")) == (choice.kind == "transfer")
                    and bool(choice.label) and (choice.kind != "transfer" or choice.label == "stone"))
        if choice.kind != "play" or params.get("ctrl"):
            return False
        code = _CLICK_BUTTON_BINDINGS.get(params.get("button"), (None,))[0]
        return code is not None and bindings.get(code) in choice.keys
    if command == "press_key":
        key = params.get("keys")
        if not key or key != _guided_key(choice, bindings):
            return False
        return bool(params.get("dodge")) == ("dodge" in choice.keys)
    if command == "vision_hold" and choice.kind == "play":
        held = set(_vision_hold_labels(params, bindings))
        return (bool(held) and held == set(choice.keys).difference(sent)
                and not set(sent).intersection(_MOVE_KEYS) and set(sent).issubset(choice.keys)
                and (not params.get("attack") or bool(held - _MOVE_KEYS)))
    return False


def _score_ui(offer, shot, view, send, *, frames=None):
    from .vision_score_scene import guided_action_present, stable_interaction

    action = offer.action
    if action.kind not in ("click", "hover", "transfer") or not action.label or not action.point:
        return False
    if not guided_action_present(action, offer.screen, view(), ()):
        return False
    left, top, width, height = shot["client"]
    x = left + round(width * action.point[0] / 960)
    y = top + round(height * action.point[1] / 576)
    if not _command_executed(send("mouse_curve", dict(x=x, y=y, duration=55))):
        return False
    if action.kind == "hover":
        return True
    current = view()
    if not guided_action_present(action, offer.screen, current, ()):
        return False
    if action.label=="stash":
        latest = view()
        if not guided_action_present(action, offer.screen, latest, ()) or not stable_interaction(current,latest,action.point):
            return False
    params = dict(x=x, y=y, button="left", holdMs=40, aimed=True)
    if action.kind == "transfer":
        params["ctrl"] = True
    return _command_executed(send("click", params))


def _run_score_ui_choice(choice, selected, shot, view, send, allow, actions, release_held_inputs):
    release_held_inputs()
    if choice.kind == "wait":
        return not _actions_holding(actions)
    if allow():
        return _score_ui(selected, shot, view, send)
    return False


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
    from . import vision_io_core as bot

    root_path = Path(root)
    folder = files[0].parent if files else (root_path.parent / "vision-policy")
    selected_policy = None
    if not preview and (root_path/"offline_review.json").exists():
        from .offline_review import reviewed_policy
        try:
            selected_policy = reviewed_policy(root_path)
        except (ValueError, OSError) as exc:
            raise _Stop("검증 자료가 변경되었습니다.",code="model_changed",category="guard") from exc
        if not selected_policy or not expected_snapshot or _score_file_snapshot(root_path,selected=selected_policy)!=expected_snapshot:
            raise _Stop("검증된 정책을 확인할 수 없습니다.",code="model_changed",category="guard")
    diag = getattr(_current_diag, "value", None)
    if diag is None:
        diag = _SessionDiag(root_path, preview=preview, practice=practice)
        stack.callback(diag.close)
        diag.stage_ok("preflight")
    if files and expected_snapshot is None:
        expected_snapshot = _file_snapshot(files)
    if (
        isinstance(expected_snapshot, tuple)
        and expected_snapshot
        and isinstance(expected_snapshot[0], tuple)
        and len(expected_snapshot[0]) >= 4
    ):
        diag.set_model_id(expected_snapshot[0][3])

    read = controller.read
    from .vision_liveness import LivenessState
    frame_id_gen = itertools.count(1).__next__
    liveness = _build_liveness(root=root_path, controller=controller)
    emitter = _StatusEmitter(status)
    zone_tracker = _build_zone_tracker(root=root_path, controller=controller)
    session = None
    escape_thread = None
    overlay = None
    source = None
    user_seq = None
    actions = None
    feedback = None
    target = None
    our_teardown_flags = False

    diag._walk_wire = None

    def release_worker(action, params):
        result = bot.call_worker(action, params)
        if action == "vision_release":
            diag.record_attack_response(getattr(session, "worker", None), action, params, result)
        return result

    def release_inputs():
        if actions is not None:
            try:
                actions.release(release_worker)
            except Exception:
                pass

    def release_held_inputs():
        if _actions_holding(actions):
            release_inputs()

    def raise_liveness_block(snap, *, for_window_call=False):
        release_held_inputs()
        diag.record_liveness(snap)
        if snap.state == LivenessState.GAME_HUNG:
            raise _Stop(
                "게임이 응답하지 않아 대기합니다.",
                code="game_hung",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.state == LivenessState.FROZEN_SCREEN:
            raise _Stop(
                "게임 화면이 멈춰 복구를 기다립니다.",
                code="frozen_screen",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.reason_code in ("target_pid_mismatch", "target_pid_reused"):
            raise _Stop(
                "게임 창 대상이 변경되어 중지했습니다.",
                code="target_changed",
                category="focus",
                detail=snap.reason_code,
            )
        if snap.reason_code in ("window_invalid", "invalid_target", "target_unbound"):
            raise _Stop(
                "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다.",
                code="game_unavailable",
                category="focus",
                detail=snap.reason_code,
            )
        if for_window_call and not snap.safe_for_window_calls:
            raise _Stop(
                "게임 응답 상태를 확인할 수 없어 대기합니다.",
                code="game_hung",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.state == LivenessState.NO_FRAME:
            raise _Stop(
                "게임 화면 수신이 중단되어 복구합니다.",
                code="capture_no_frame",
                category="guard",
                detail=snap.reason_code,
            )
        raise _Stop(
            "게임 화면 복구를 확인하고 있습니다.",
            code="liveness_recovering",
            category="guard",
            detail=snap.reason_code,
        )

    def preflight_window_safe(cand_hwnd, cand_pid, cand_created=None):
        snap = liveness.preflight(cand_hwnd, cand_pid, cand_created)
        diag.record_liveness(snap)
        if snap.state == LivenessState.GAME_HUNG or not snap.safe_for_window_calls:
            raise_liveness_block(snap, for_window_call=True)
        return snap

    def handle_no_frame_liveness(shot_info):
        if not _is_short_no_frame(shot_info):
            return
        pre = liveness.preflight()
        diag.record_liveness(pre)
        if pre.state == LivenessState.GAME_HUNG or not pre.safe_for_window_calls:
            raise_liveness_block(pre, for_window_call=True)
        if pre.state in (LivenessState.FROZEN_SCREEN, LivenessState.RECOVERING):
            nf = liveness.observe(None, None, None)
            diag.record_liveness(nf)

    lost = threading.Event()
    lost_info = [None]
    sticky_stop = [None]

    stop_label = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
    mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")

    def record_lost(message, code, category, detail=""):
        release_held_inputs()
        if lost_info[0] is None:
            lost_info[0] = (message, code, category, detail)
        lost.set()

    def record_sticky(message, code, category, detail="", cancel_reason=""):
        release_held_inputs()
        if sticky_stop[0] is None:
            sticky_stop[0] = (message, code, category, detail, cancel_reason or ("escape" if code == "escape" else ""))
        record_lost(message, code, category, detail)

    def clear_transient_lost():
        if sticky_stop[0] is None:
            lost_info[0] = None
            lost.clear()

    def _raise_sticky():
        msg, code, cat, det, c_reason = sticky_stop[0]
        raise _Stop(msg, code=code, category=cat, detail=det, cancel_reason=c_reason)

    orig_demo_down = getattr(demo, "_ORIG_DOWN", demo._down)
    esc_latch = demo.PhysicalEscLatch(hook=(demo._down is orig_demo_down))
    prev_esc_latch = demo.set_active_esc_latch(esc_latch)

    def stop_esc_latch():
        demo.set_active_esc_latch(prev_esc_latch)
        esc_latch.stop()

    stack.callback(stop_esc_latch)

    esc_trigger_lock = threading.Lock()
    physical_esc_handled = [False]

    def trigger_physical_esc():
        with esc_trigger_lock:
            if physical_esc_handled[0]:
                return
            physical_esc_handled[0] = True
        release_held_inputs()
        esc_latch.trigger()
        record_sticky("Esc 키로 중지했습니다.", "escape", "guard", cancel_reason="escape")
        if session is not None and not session.cancelled.is_set():
            session.stop(reason="escape")
        if not cancel.is_set():
            cancel._vision_cancel_reason = "escape"
            cancel.set()

    esc_latch._on_trigger = trigger_physical_esc
    esc_latch.start()

    def verify_sticky_and_fatal(flags, initial, conflicts, external, config, settings, expected_bindings=None, score_run=None):
        if esc_latch.triggered or demo.physical_esc_triggered():
            trigger_physical_esc()
            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
        if cancel.is_set():
            tag = _cancel_reason_tag(cancel)
            if tag == "unknown" and sticky_stop[0] is not None:
                _raise_sticky()
            raise _cancel_stop(cancel, stop_label, mode_label)
        if sticky_stop[0] is not None:
            _raise_sticky()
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
            nonlocal expected_snapshot
            if expected_snapshot is not None:
                cur_snap = (_score_file_snapshot(root_path,selected=selected_policy) if selected_policy
                            else _score_file_snapshot(root_path))
                if cur_snap != expected_snapshot:
                    if selected_policy:
                        raise _Stop("검증된 모델 파일이 변경되었습니다.",code="model_changed",category="guard")
                    cur_pol = cur_snap[0] if isinstance(cur_snap, tuple) and cur_snap else None
                    exp_pol = expected_snapshot[0] if isinstance(expected_snapshot, tuple) and expected_snapshot else None
                    pol_obj = getattr(score_run, "policy", None) if score_run is not None else None
                    saved_hash = getattr(pol_obj, "last_saved_sha256", None)
                    if cur_pol == exp_pol:
                        expected_snapshot = cur_snap
                    elif cur_pol is not None and len(cur_pol) >= 4 and saved_hash and cur_pol[3] == saved_hash:
                        expected_snapshot = cur_snap
                    else:
                        raise _Stop("실행 중 모델 파일이 변경되어 중지했습니다.", code="model_changed", category="guard")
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
        elif preview and expected_bindings == "preview" and expected_snapshot is not None:
            if _file_snapshot(files) != expected_snapshot:
                raise _Stop("실행 중 모델 파일이 변경되어 중지했습니다.", code="model_changed", category="guard")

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
                expected_bindings=("preview" if preview else (bindings, slots)) if deep else None,
                score_run=score_run,
            )

        def reconcile_game_target(*, allow_initial_no_game=False):
            nonlocal target
            game = controller.game_target()
            if not game:
                if allow_initial_no_game and target is None:
                    raise demo._End("no_game")
                raise _Stop(
                    "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다.",
                    code="game_unavailable",
                    category="focus",
                )
            if target is None:
                return game
            hwnd, pid, created = target
            if game == (hwnd, pid):
                return game
            new_hwnd, new_pid = game
            if new_pid == pid:
                actual_created = _process_create_time(new_pid)
                if actual_created is not None and actual_created == created:
                    target = (new_hwnd, new_pid, created)
                    liveness.bind_target(new_hwnd, new_pid, created)
                    zone_tracker.bind_target(new_pid, created)
                    raise _Stop(
                        "게임 창이 변경되어 새 창으로 다시 연결합니다.",
                        code="window_replaced",
                        category="focus",
                    )
            raise _Stop(
                "게임 창 대상이 변경되어 중지했습니다.",
                code="target_changed",
                category="focus",
            )

        def check_target_foreground(candidate_target):
            try:
                return demo._target(candidate_target) == candidate_target
            except demo._End as exc:
                if str(exc) == "target_changed":
                    reconcile_game_target(allow_initial_no_game=False)
                    raise _Stop(
                        "게임 창 대상이 변경되어 중지했습니다.",
                        code="target_changed",
                        category="focus",
                    )
                raise

        def wait_cancellable(delay):
            end = time.monotonic() + delay
            while True:
                check_fatal(deep=False)
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return
                if cancel.wait(min(0.05, remaining)):
                    raise _cancel_stop(cancel, stop_label, mode_label)

        score_run = None
        stall_abort = [None]

        def check(*, allow_mouse_release=False):
            check_fatal(deep=False)
            aborted_seq = stall_abort[0]
            if aborted_seq is not None:
                stall_abort[0] = None
                if stall_watchdog.is_current(aborted_seq):
                    raise _Stop("세션 응답 지연으로 다시 연결합니다.", code="session_stall", category="overlay")
            if lost.is_set():
                info = lost_info[0]
                if info is not None:
                    raise _Stop(info[0], code=info[1], category=info[2], detail=info[3])
                raise _Stop("세션 보호 상태가 변경되어 대기합니다.", code="lost_state", category="guard")
            try:
                if esc_latch.triggered or demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                if score_run is None:
                    demo._guard()
            except demo._End:
                if esc_latch.triggered or demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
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
                    _hands_off(allow_right=_actions_holding_right(actions))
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
        check_fatal(deep=False)
        diag.stage_ok("flags")

        finished = threading.Event()

        def watch_keys():
            while not finished.wait(.015):
                if cancel.is_set():
                    release_held_inputs()
                    tag = _cancel_reason_tag(cancel)
                    if tag == "escape":
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard", cancel_reason="escape")
                    if session is not None and not session.cancelled.is_set():
                        session.stop(reason="cancel" if tag == "unknown" else tag)
                    return
                try:
                    if esc_latch.triggered or demo.physical_esc_triggered():
                        trigger_physical_esc()
                        return
                    if score_run is None:
                        demo._guard()
                except Exception:
                    if esc_latch.triggered or demo.physical_esc_triggered():
                        trigger_physical_esc()
                        return
                    record_lost("메뉴, 채팅 또는 보호 키 입력이 감지되어 대기합니다.", "menu_or_edit", "guard")

        watch_thread = threading.Thread(target=watch_keys, daemon=True)
        watch_thread.start()

        def stop_watch():
            finished.set()
            watch_thread.join(timeout=1.0)

        stack.callback(stop_watch)

        if not preview:
            diag.stage("focus", "게임 창 전환 확인")
            accepted = None
            focus_detail = "이미 활성"
            try:
                found = demo._foreground_game()
                if found is None:
                    game = reconcile_game_target(allow_initial_no_game=True)
                    found = (*game, _process_create_time(game[1]))
                    if found[2] is None:
                        raise demo._End("target_changed")
                    target = found
                    preflight_window_safe(*found)
                    check()
                    accepted = _activate_game(controller, found, cancel=cancel)
                    focus_detail = "전환 요청 수락" if accepted else "전환 요청 미확인"
                else:
                    target = found
                    preflight_window_safe(*found)
            except (_Stop, demo._End) as exc:
                code = exc.code if isinstance(exc, _Stop) else _end_message_and_category(exc)[0]
                if esc_latch.triggered or demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                if code in _STICKY_STOP_CODES or code in _FATAL_CODES or sticky_stop[0] is not None:
                    if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                        _raise_sticky()
                    raise
                focus_detail = "전환 생략"
            check_fatal(deep=False)
            diag.stage("focus", "게임 창 전환 확인", detail=focus_detail)

        diag.stage("model", "모델 초기화")
        predictor = None
        if preview:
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
        check_fatal(deep=False)
        diag.stage_ok("model")

        if preview:
            def close_preview_source():
                nonlocal source
                if source is not None:
                    src, source = source, None
                    liveness.reset_capture_stream()
                    try:
                        src.close()
                    except Exception:
                        pass

            stack.callback(close_preview_source)
            diag.stage("focus", "미리보기 게임 창 전환 대기")
            emitter.emit("미리보기 중입니다. 게임 창으로 전환하세요.", kind="system", force=True)
            preview_recoveries = 0
            preview_had_recovery = False
            preview_focus_ok = False
            preview_was_recovering = False
            while not cancel.is_set():
                try:
                    clear_transient_lost()
                    check_fatal(deep=preview_had_recovery)
                    if target is None:
                        found = demo._foreground_game()
                        if found is None:
                            raise _Stop(
                                "미리보기 게임 창 전환을 기다립니다.",
                                code="focus_waiting_unrelated",
                                category="focus",
                            )
                        preflight_window_safe(found[0], found[1], found[2])
                        target = found
                    else:
                        reconcile_game_target(allow_initial_no_game=False)
                        preflight_window_safe(target[0], target[1], target[2])
                        if not check_target_foreground(target):
                            raise _Stop(
                                "게임 창 포커스 복귀를 기다립니다.",
                                code="focus_lost",
                                category="focus",
                            )
                    check()
                    if not preview_focus_ok:
                        diag.stage_ok("focus")
                        preview_focus_ok = True
                    hwnd, pid, created = target
                    zone_tracker.bind_target(pid, created)
                    zone_tracker.poll(force=True)

                    def preview_fg():
                        if not cancel.is_set() and not lost.is_set():
                            try:
                                if demo._target(target) == target:
                                    return hwnd
                            except demo._End:
                                pass
                        if not cancel.is_set() and not lost.is_set():
                            record_lost("게임 창 포커스가 해제되어 대기합니다.", "focus_lost", "focus")
                        lost.set()
                        return 0

                    def preview_guard():
                        check()
                        reconcile_game_target(allow_initial_no_game=False)
                        _require(preview_fg(), "게임 창 포커스가 해제되어 대기합니다.", code="focus_lost", category="focus")

                    if preview_had_recovery:
                        predictor.reset()
                        preview_had_recovery = False
                    if source is None:
                        source = demo.GameFrames(preview_fg, frame_id_gen)
                        source.start()
                    diag.stage("running", "플레이 실행")
                    diag.mark_running()
                    after = None
                    preview_no_frame_streak = 0
                    preview_no_frame_started = None
                    while not cancel.is_set():
                        preview_guard()
                        if not liveness.snapshot().safe_for_window_calls:
                            preflight_window_safe(hwnd, pid, created)
                        rect = demo._client(hwnd)
                        shot, image = source.read(timeout=.3, after=after)
                        if after is not None and _is_short_no_frame(shot):
                            preview_guard()
                            _require(rect == demo._client(hwnd), "게임 창 크기가 변경되었습니다.", code="client_rect_changed", category="focus")
                            now_gap = time.monotonic()
                            if preview_no_frame_started is None:
                                preview_no_frame_started = now_gap
                            preview_no_frame_streak += 1
                            if (
                                preview_no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                                and (now_gap - preview_no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                            ):
                                diag.record_gate("capture_no_frame_gap")
                                diag.record_short_frame_gap()
                                wait_cancellable(_SHORT_NO_FRAME_RETRY_DELAY)
                                continue
                        handle_no_frame_liveness(shot)
                        _capture_ok(shot, hwnd, after)
                        preview_no_frame_streak = 0
                        preview_no_frame_started = None
                        after = shot["captureStart"]
                        frame, _ = demo._crop(shot, image, rect)
                        if esc_latch.triggered or demo.physical_esc_triggered():
                            trigger_physical_esc()
                            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                        _require(frame.shape == (576, 960, 3) and frame.dtype == "uint8", "화면 프레임 형식이 올바르지 않습니다.", code="invalid_frame_shape", category="guard")
                        live_snap = liveness.observe(frame, shot.get("frameId"), after)
                        diag.record_liveness(live_snap)
                        if not live_snap.allow_play:
                            if live_snap.state == LivenessState.RECOVERING or (
                                live_snap.state == LivenessState.NO_FRAME
                                and live_snap.safe_for_window_calls
                                and live_snap.reason_code in ("frame_timeout", "no_frame")
                            ):
                                preview_was_recovering = True
                                emitter.emit("미리보기 복구 확인 중 (Esc로 정지)", kind="system", force=True)
                                continue
                            raise_liveness_block(live_snap)
                        if preview_was_recovering:
                            predictor.reset()
                            diag.mark_running()
                            preview_was_recovering = False
                        demo._check_screen(bot, frame)
                        preview_guard()
                        _require(rect == demo._client(hwnd), "게임 창 크기가 변경되었습니다.", code="client_rect_changed", category="focus")
                        diag.record_frame()
                        prediction = _predict(predictor, frame)
                        diag.record_prediction(prediction)
                        preview_guard()
                        if not (0 <= time.monotonic() - after < .4 and rect == demo._client(hwnd)):
                            diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                            continue
                        preview_recoveries = 0
                        zone_kind, _ = zone_tracker.poll()
                        pred_keys = prediction.get("keys") if isinstance(prediction, dict) else None
                        pred_conf = prediction.get("confidence") if isinstance(prediction, dict) else None
                        valid_conf = type(pred_conf) in (int, float) and math.isfinite(pred_conf) and pred_conf >= 0.70
                        if zone_kind in ("hideout", "town") and (
                            not isinstance(pred_keys, list)
                            or len(pred_keys) == 0
                            or not valid_conf
                            or pred_keys == ["mouse_left"]
                        ):
                            emitter.emit(_hub_wait_text("미리보기", zone_kind), kind="hub_idle")
                        elif not isinstance(pred_keys, list) or len(pred_keys) == 0 or not valid_conf:
                            emitter.emit("미리보기 · 화면 감시 중: 행동 대기", kind="idle")
                        else:
                            emitter.emit(f"미리보기 · {_summarize_action_ko(pred_keys)} 예정", kind="action")
                except (_Stop, demo._End) as exc:
                    if isinstance(exc, _Stop):
                        code, category, msg, detail = exc.code, exc.category, str(exc), exc.detail
                    else:
                        code, category, msg = _end_message_and_category(exc)
                        detail = getattr(exc, "detail", "")
                    if (
                        code in _STICKY_STOP_CODES
                        or code in _FATAL_CODES
                        or sticky_stop[0] is not None
                        or esc_latch.triggered
                        or demo.physical_esc_triggered()
                    ):
                        if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                            _raise_sticky()
                        if (esc_latch.triggered or demo.physical_esc_triggered()) and code != "escape":
                            trigger_physical_esc()
                            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                        raise
                    if code in ("focus_lost", "focus_failed", "focus_waiting_unrelated"):
                        liveness.on_focus_change(False)
                    preview_had_recovery = True
                    preview_recoveries += 1
                    if code in (
                        "game_unavailable",
                        "window_replaced",
                        "capture_native_fatal",
                        "capture_failed",
                        "capture_no_frame",
                        "capture_hwnd_mismatch",
                        "capture_crop_fallback",
                        "capture_invalid_stamp",
                        "frame_timeout",
                    ):
                        close_preview_source()
                    if sticky_stop[0] is not None or esc_latch.triggered or demo.physical_esc_triggered():
                        if sticky_stop[0] is not None:
                            _raise_sticky()
                        trigger_physical_esc()
                        raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                    waiting = code in _WAIT_CODES
                    retries = diag.record_recovery(code, msg, category=category, detail=detail, waiting=waiting)
                    delay = _backoff_delay(
                        preview_recoveries,
                        cap=4.0 if code in ("capture_no_frame", "game_hung", "frozen_screen") else 2.0,
                    )
                    emitter.emit(f"미리보기 대기 중 ({msg}, 재시도 {retries}회, Esc로 정지)", kind="system", force=True)
                    wait_cancellable(delay)
            if cancel.is_set():
                code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
                if category:
                    diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
                else:
                    diag.finish(code, msg, cancel_reason=cancel_reason)
            else:
                diag.finish("stopped", stop_label)
            return

        from . import vision_actions as _vision_actions
        VisionActions = _vision_actions.VisionActions
        _point = _vision_actions._point
        _plan = _vision_actions._plan
        from .vision_feedback import Feedback

        actions = VisionActions()
        pure_vision_ai = bool(DEFAULT_PURE_VISION_AI and not preview)
        score_run = None
        if pure_vision_ai:
            from .vision_score_run import ScoreRun
            if selected_policy:
                score_run = ScoreRun(root_path, predictor, diag.session_id,
                                     reviewed=(selected_policy,expected_snapshot[0][3]))
            else:
                score_run = ScoreRun(root_path, predictor, diag.session_id)
            stack.callback(score_run.close)
            diag.pure_vision_ai = False
            diag.score_snapshot = score_run.snapshot()
            _placeholder_pol = (0, 0, 0, hashlib.sha256(b"pure_score_run_v1").hexdigest())
            if (isinstance(expected_snapshot, tuple) and expected_snapshot
                    and expected_snapshot[0] == _placeholder_pol):
                refreshed = _score_file_snapshot(root_path)
                if isinstance(refreshed, tuple) and refreshed:
                    expected_snapshot = refreshed
                    if isinstance(refreshed[0], tuple) and len(refreshed[0]) >= 4:
                        diag.set_model_id(refreshed[0][3])
        last_hud_diag_refresh_mono = -999.0
        currency_counter = _CurrencyCounter() if (practice is True and not preview and _CurrencyCounter is not None) else None
        if currency_counter is not None:
            diag.record_currency_metrics(currency_counter.snapshot())

        def _on_rest_start(snap):
            try:
                _atomic_write_json(
                    root_path / "rest_learning_trigger.json",
                    {"active": True, "cycle": snap.get("rest_cycle_count", 1), "rest_sec": snap.get("rest_window_sec", 300), "at": _now_iso()},
                )
            except Exception:
                pass
            emitter.emit(
                f"자동 휴식 시작 ({snap.get('rest_window_sec', 300) // 60}분간 휴식하며 자동 학습 진행)",
                kind="system",
                force=True,
            )

        def _on_rest_end(snap):
            try:
                _atomic_write_json(
                    root_path / "rest_learning_trigger.json",
                    {"active": False, "cycle": snap.get("rest_cycle_count", 0), "next_play_sec": snap.get("play_window_sec", 3600), "at": _now_iso()},
                )
            except Exception:
                pass
            emitter.emit(
                f"자동 휴식 및 학습 완료 — 다음 {snap.get('play_window_sec', 3600) // 60}분 플레이 자동 재개",
                kind="system",
                force=True,
            )

        rest_scheduler = (
            RestLearningScheduler(
                min_play_sec=3000,
                max_play_sec=4200,
                min_rest_sec=300,
                max_rest_sec=600,
                on_rest_start=_on_rest_start,
                on_rest_end=_on_rest_end,
            )
            if (practice is True and not preview)
            else None
        )
        if rest_scheduler is not None:
            diag.record_rest_schedule(rest_scheduler.snapshot())
        rest_released_inputs = False
        last_rest_flush_mono = -999.0

        def _on_session_stall(idle_sec, stall_seq, stalled_source):
            if not stall_watchdog.is_current(stall_seq):
                return
            stall_abort[0] = stall_seq
            try:
                emitter.emit(f"{mode_label} 응답 지연({idle_sec:.0f}초) 감지로 자동 복구합니다.", kind="system", force=True)
            except Exception:
                pass
            if stalled_source is not None:
                def _async_close_stalled():
                    if not cancel.is_set() and stalled_source is source and stall_watchdog.is_current(stall_seq):
                        try:
                            stalled_source.close()
                        except Exception:
                            pass

                threading.Thread(target=_async_close_stalled, daemon=True, name="vision-stall-unblock").start()

        stall_watchdog = _SessionStallWatchdog(
            root_dir=root_path,
            diag=diag,
            cancel=cancel,
            stall_sec=20.0,
            on_stall=_on_session_stall,
            active=False,
        )
        _rl_model_hash = str(
            getattr(diag, "model_id", None)
            or getattr(diag, "_model_id", None)
            or getattr(predictor, "model_sha256", None)
            or getattr(predictor, "model_hash", None)
            or getattr(predictor, "sha256", None)
            or getattr(predictor, "digest", None)
            or "default"
        )
        tab_map_guard = (
            bot.TabOverlayMapGuard(min_wall_pixels=500, required_closed_frames=5, cooldown_sec=45.0, restore_cooldown_sec=60.0)
            if hasattr(bot, "TabOverlayMapGuard")
            else None
        )
        perf_events = None
        if pure_vision_ai and _VisionPerformanceEventCollector is not None:
            try:
                _perf_pol_fp = ""
                if score_run is not None:
                    _perf_pol_fp = hashlib.sha256(
                        b"score_policy_v1" + score_run.policy.weights.tobytes()
                        + score_run.policy.encoder.tobytes()
                    ).hexdigest()

                perf_events = _VisionPerformanceEventCollector(
                    root_path,
                    session_id=diag.session_id,
                    pure_vision_ai=pure_vision_ai,
                    active=True,
                    model_id=_rl_model_hash,
                    policy_fingerprint=_perf_pol_fp,
                    condition_context=lambda: {},
                )
            except Exception:
                perf_events = None
        perf_prev_deaths = 0
        perf_prev_dead_portals = 0
        perf_prev_zone_kind = "unknown"
        perf_prev_zone_key = ""
        perf_zone_transition_seq = 0
        perf_exit_click_acked = False
        perf_exit_trusted_evidence = None
        perf_hideout_portal_acked = False
        perf_atlas_entry_evidence = None
        perf_map_banner_streak = 0
        feedback = Feedback(root_path, bot)
        if perf_events is not None:
            stack.callback(perf_events.end_session)
        stack.callback(feedback.close)
        stack.callback(_finish_health, bot, read)

        def teardown_runtime(*, close_session=False, close_source=False, release=True):
            nonlocal session, escape_thread, overlay, source, user_seq, our_teardown_flags, rest_released_inputs, last_rest_flush_mono
            stall_abort[0] = None
            stall_watchdog.touch(active=False)
            if close_source:
                rest_released_inputs = False
                last_rest_flush_mono = -999.0
            if release:
                release_inputs()
            if close_source and source is not None:
                src, source = source, None
                liveness.reset_capture_stream()
                try:
                    src.close()
                except Exception:
                    pass
            if close_session and session is not None:
                if getattr(session, "exit_reason", None) in ("escape", "emergency_stop"):
                    code = "escape" if session.exit_reason == "escape" else "emergency_stop"
                    record_sticky("긴급 중지가 감지되어 중지했습니다.", code, "guard")
                sess, session, overlay = session, None, None
                esc_thread, escape_thread = escape_thread, None
                user_seq = None
                our_teardown_flags = True
                try:
                    _shutdown(sess, bot, read)
                except Exception:
                    pass
                if esc_thread is not None:
                    esc_thread.join(timeout=0.5)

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

        def verify_worker_and_read_seq(*, require_unchanged=True):
            info = bot.call_worker("status", timeout=.2)
            diag.record_attack_response(getattr(session, "worker", None), "status", {}, info)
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
            if esc_latch.triggered or demo.physical_esc_triggered():
                trigger_physical_esc()
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
            reconcile_game_target(allow_initial_no_game=False)
            found = target
            preflight_window_safe(*found)
            foreground_now = check_target_foreground(found)
            if not foreground_now:
                diag.stage("focus", "게임 창 전환 대기", detail=f"{focus_detail} · 전경 대기")
                if accepted is False:
                    raise _Stop("POE2 게임 창 전환을 기다립니다.", code="focus_waiting_unrelated", category="focus")
            if not foreground_now or _mouse_down():
                emitter.emit(f"{mode_label} 게임 창 전환과 마우스 해제를 기다립니다.", kind="system", force=True)
            deadline = time.monotonic() + 10.
            while True:
                check(allow_mouse_release=True)
                reconcile_game_target(allow_initial_no_game=False)
                is_fg = check_target_foreground(found)
                if is_fg and not _mouse_down():
                    preflight_window_safe(*found)
                    check()
                    return
                if time.monotonic() >= deadline:
                    if not is_fg:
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

        focus_retry = FocusRetry()

        def wait_for_focus_passive():
            nonlocal target
            if esc_latch.triggered or demo.physical_esc_triggered():
                trigger_physical_esc()
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
            reconcile_game_target(allow_initial_no_game=False)
            if target is not None:
                preflight_window_safe(target[0], target[1], target[2])
                def request_focus():
                    check()
                    diag.record_gate("focus_retry")
                    if _activate_game(controller, target, cancel=cancel, retry=True):
                        diag.record_gate("focus_restored")
                    else:
                        diag.record_gate("focus_request_unconfirmed")

                if not focus_retry.recover(time.monotonic(), _desktop_idle_seconds(), cancel,
                                           request_focus, lambda: check_target_foreground(target),
                                           immediate=bool(score_run is not None and focus_confirmed)):
                    raise _Stop("게임 창 포커스 복귀를 기다립니다.", code="focus_lost", category="focus")
            else:
                fg = demo._foreground_game()
                if fg is None:
                    raise _Stop("POE2 게임 창 전환을 기다립니다.", code="focus_waiting_unrelated", category="focus")
                preflight_window_safe(fg[0], fg[1], fg[2])
                target = fg
            if (_mouse_down() if score_run is not None else (_mouse_down() or _modifier_down())):
                raise _Stop("사용자 입력이 해제되기를 기다립니다.", code="hands_off", category="guard")
            try:
                if demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                if score_run is None:
                    demo._guard()
            except demo._End:
                if demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                raise _Stop("메뉴 또는 보호 키가 해제되기를 기다립니다.", code="menu_or_edit", category="guard")

        def ensure_session_and_overlay(hwnd, pid, guard_fn):
            nonlocal session, escape_thread, overlay, user_seq
            if session is not None:
                if overlay is None:
                    teardown_runtime(close_session=True, close_source=False, release=False)
                else:
                    guard_fn()
                    _require(
                        _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0),
                        "오버레이 하트비트가 끊겨 복구합니다.",
                        code="overlay_unhealthy",
                        category="overlay",
                    )
                    user_seq = verify_worker_and_read_seq(require_unchanged=False)
                    return

            clean_zero_flags()
            guard_fn()
            _check_pending_releases(Path(bot.WORKER_FILE).parent / "guided_release_failed.flag", bindings)
            diag.stage("worker", "입력 워커 시작")
            session = controller.Session(queue.Queue())
            session.guided_only = score_run is not None
            if session.guided_only:
                session.approved_binding_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
            escape_thread = threading.Thread(target=session.watch_escape, daemon=True)
            escape_thread.start()
            _require(
                session.start_worker(hwnd, pid),
                "입력 워커를 시작하지 못해 복구합니다.",
                code="worker_start_failed",
                category="worker",
            )
            info = bot.call_worker("status")
            diag.record_attack_response(getattr(session, "worker", None), "status", {}, info)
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

            class _SelfOverlayHeartbeat:
                """구 몬스터 디버그 오버레이(--play-overlay) 없이 순수 AI 자체 하트비트를 유지한다."""

                def __init__(self, _bot_mod, _cancel_ev, _watchdog=None):
                    self.pid = os.getpid()
                    self._bot = _bot_mod
                    self._stop = threading.Event()
                    self._cancel = _cancel_ev
                    self._watchdog = _watchdog
                    self._write_once()
                    self._thread = threading.Thread(target=self._loop, daemon=True, name="vision-self-heartbeat")
                    self._thread.start()

                def _write_once(self):
                    try:
                        self._bot.write_json_safe(
                            self._bot.OVERLAY_HEARTBEAT_FILE,
                            {"running": True, "pid": self.pid, "ts": time.time(), "mode": "pure_vision_ai"},
                        )
                    except Exception:
                        pass

                def _loop(self):
                    while not self._stop.is_set() and not self._cancel.is_set():
                        self._write_once()
                        if self._watchdog is not None:
                            try:
                                self._watchdog.check()
                            except Exception:
                                pass
                        self._stop.wait(0.35)

                def poll(self):
                    return None if (not self._stop.is_set() and self._thread.is_alive()) else 0

                def terminate(self):
                    self._stop.set()

                def wait(self, timeout=None):
                    self._stop.set()
                    self._thread.join(timeout=timeout)
                    return 0

            overlay = _SelfOverlayHeartbeat(bot, cancel, stall_watchdog)
            stack.callback(lambda ov=overlay: (ov.terminate(), ov.wait(1.0)))
            session.children.append(overlay)
            deadline = time.monotonic() + 5
            while not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0):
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
        last_exc_log_key = None
        last_exc_log_at = -999.0
        liveness_was_recovering = False
        last_worker_hb_mono = 0.0
        last_worker_hb_sample = None

        initial_wait = target is not None
        focus_confirmed = False
        while not cancel.is_set():
            try:
                clear_transient_lost()
                check_fatal(deep=had_recovery)
                if initial_wait:
                    initial_wait = False
                    wait_for_focus_initial()
                else:
                    wait_for_focus_passive()
                if not focus_confirmed:
                    diag.stage_ok("focus", detail=f"{focus_detail} · 전경 확인")
                    focus_confirmed = True

                hwnd, pid, created = target
                zone_tracker.bind_target(pid, created)
                zone_tracker.poll(force=True)
                if score_run is not None:
                    score_run.auto_upload_audits = True
                cleanup = _movement_cleanup(score_run,zone_tracker.instance_key,bindings,created)

                def foreground():
                    if not cancel.is_set() and not lost.is_set():
                        try:
                            if demo._target(target) == target:
                                return hwnd
                        except demo._End:
                            pass
                    if not cancel.is_set() and not lost.is_set():
                        record_lost("게임 창 포커스가 해제되어 대기합니다.", "focus_lost", "focus")
                    lost.set()
                    return 0

                def guard():
                    check()
                    reconcile_game_target(allow_initial_no_game=False)
                    _require(
                        foreground(),
                        "게임 창 포커스가 해제되어 대기합니다.",
                        code="focus_lost",
                        category="focus",
                    )

                def _play_score_frame():
                    nonlocal after, perf_hideout_portal_acked
                    from .vision_atlas_progress import atlas_binding
                    reading = time.monotonic()
                    cursor = (
                        round((shot.get("cursorX", rect[0] + rect[2] // 2) - rect[0]) * 960 / rect[2]),
                        round((shot.get("cursorY", rect[1] + rect[3] // 2) - rect[1]) * 576 / rect[3]),
                    )
                    zone_id = zone_tracker.instance_key
                    resolved_kind = pre_kind
                    skill_frame = frame
                    def available_controls(selected_keys=None):
                        if resolved_kind in ("field", "combat"):
                            return _score_controls(skill_frame,bindings,slots,selected_keys)
                        return {v: v for v in bindings.values()}
                    had_clear = zone_id in score_run.book.cleared
                    def observe(frame_to_read, raw, position, when, *, recheck=False):
                        if zone_tracker.log_loading:
                            return None
                        moving = (recheck and resolved_kind=="hideout" and choice.kind=="play" and
                                  not choice.point and choice.keys and all(k.startswith("move_") for k in choice.keys))
                        verifying_play=(recheck and resolved_kind in ("field","combat") and
                                        selected.screen=="field" and choice.kind=="play" and choice.keys)
                        header_only=(recheck and selected.screen=="stash" and choice.kind=="click"
                                     and (choice.label=="close" or (choice.label=="tab" and selected.tier_choice is not None)))
                        scene = score_run.observe_choices(frame_to_read, resolved_kind, zone_id, position,
                                                          zone_tracker.is_atlas_map, when, raw, verify_movement=bool(moving or verifying_play),
                                                          header_only=header_only)
                        if scene is None:
                            return None
                        scene=_score_map_scene(scene,frame_to_read,raw,tab_map_guard,bot,when,"",fresh=recheck)
                        return score_run.field_observer.read(scene,zone_id,when,atlas=zone_tracker.is_atlas_map)

                    raw = demo.client_view(shot, image, rect, native=True)
                    planning = time.monotonic()
                    observation=_score_capture(observe,frame,raw,cursor,after)
                    selected=score_run.pending
                    choice=selected.action if selected is not None else None
                    renewing=bool(choice and choice.kind=="play" and selected.zone==zone_id and not _perf_deaths_delta
                                  and 0.<after-score_run.ack_time<choice.duration and _actions_holding(actions))
                    decision = _score_decision(score_run,
                        frame, captured=after, zone=zone_id, kind=resolved_kind,
                        atlas=zone_tracker.is_atlas_map, deaths=_perf_deaths_delta, bound=available_controls,
                        atlas_bound=bool(atlas_binding(config_text)), cursor=cursor,
                        native_frame=raw, scene=lambda:observation(renewing),
                    )
                    stages = dict(capture=round((reading-after)*1000),observe=round((planning-reading)*1000),
                                  policy=round((time.monotonic()-planning)*1000),worker=0)
                    if perf_events is not None:
                        new_clear = not had_clear and zone_id in score_run.book.cleared
                        perf_events.observe_map_run_state(
                            zone_key=_perf_z_name, zone_kind=pre_kind, deaths_delta=_perf_deaths_delta,
                            map_clear_verified=new_clear, clear_event_key=zone_id if new_clear else None,
                        )
                        count, bar_count, perf_target_xy = _build_combat_exam_observation(
                            decision, score_run, decision
                        )
                        perf_events.observe_combat_state(
                            zone_key=_perf_z_name, zone_kind=pre_kind, deaths_delta=_perf_deaths_delta,
                            enemy_count=count, healthbar_count=bar_count, target_xy=perf_target_xy,
                            xp_fill=score_run.xp,
                        )
                    selected = decision or score_run.pending
                    if selected is None:
                        release_held_inputs()
                        return
                    if selected.zone != zone_id:
                        release_held_inputs()
                        score_run.hold_failed(after, zone_id, "selection_zone_changed")
                        diag.record_drop("selection_zone_changed")
                        return
                    choice = selected.action
                    checks={}
                    sustained = bool(choice.keys and (any(k in _MOVE_KEYS for k in choice.keys) or
                                     any(k in slots and _resolve_role_by_key(skill_frame, [k], slots).get(k)
                                         in ("primary", "channel") for k in choice.keys)))
                    if decision is None and not (sustained and _actions_holding(actions)):
                        return
                    if decision is None:
                        from .vision_score_scene import guided_action_present
                        current_scene = observation(True)
                        controls=available_controls(choice.keys)
                        present=guided_action_present(choice,selected.screen,current_scene,controls)
                        if not present or not score_run.same_selection(selected,current_scene):
                            checked_at=time.monotonic()
                            release_held_inputs()
                            if selected.screen=="field":
                                checks=_hold_rejection(choice,selected.screen,current_scene,controls,after,
                                                       checked_at,time.monotonic(),present)
                            score_run.hold_failed(after, zone_id, "choice_no_longer_available",checks=checks)
                            diag.record_drop("choice_no_longer_available")
                            return
                    aim = choice.point or (480, 200)
                    prediction = dict(keys=list(choice.keys), confidence=selected.probability,
                                      cursor=[aim[0]/960, aim[1]/576])
                    if decision:
                        diag.record_prediction(prediction)
                    acked = False
                    start = after
                    rejection = "target_shifted"
                    last_frame = frame
                    latest_native = None
                    checked_scene = None
                    completed_command = start
                    sent = []
                    wire = getattr(diag, "_walk_wire", None)
                    def fresh():
                        nonlocal after, last_frame, latest_native, rejection
                        guard()
                        if rect != demo._client(hwnd):
                            rejection = "geometry_or_stale"
                            return None
                        barrier=_score_frame_barrier(after,time.monotonic(),completed_command)
                        current, pixels = source.read(timeout=.12, after=barrier)
                        if _is_short_no_frame(current):
                            rejection = "capture_no_frame"
                            return None
                        _capture_ok(current, hwnd, barrier)
                        after = current["captureStart"]
                        last_frame, _ = demo._crop(current, pixels, rect, native=True)
                        latest_native = demo.client_view(current, pixels, rect, native=True)
                        guard()
                        verify_worker_and_read_seq(require_unchanged=True)
                        if esc_latch.triggered or demo.physical_esc_triggered():
                            trigger_physical_esc()
                            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                        return current

                    def view():
                        nonlocal skill_frame, checked_scene
                        checked_scene = None
                        current = fresh()
                        if current is None:
                            return None
                        skill_frame = last_frame
                        current_kind, changed = zone_tracker.poll(force=True)
                        if changed or current_kind != resolved_kind or zone_tracker.instance_key != zone_id:
                            return None
                        live_cursor = (round((current.get("cursorX", rect[0]) - rect[0]) * 960 / rect[2]),
                                       round((current.get("cursorY", rect[1]) - rect[1]) * 576 / rect[3]))
                        inspect_at=time.monotonic()
                        stages["fresh_capture"]=round((inspect_at-after)*1000)
                        checked_scene = observe(last_frame, latest_native, live_cursor, after, recheck=True)
                        stages["fresh_scene"]=round((time.monotonic()-inspect_at)*1000)
                        return checked_scene

                    def allow():
                        nonlocal rejection
                        guard()
                        allow_snap = liveness.preflight()
                        diag.record_liveness(allow_snap)
                        if not allow_snap.allow_play:
                            raise_liveness_block(allow_snap)
                        if selected.zone != zone_id or rect != demo._client(hwnd) or zone_tracker.instance_key != zone_id:
                            rejection = "stale"
                            return False
                        if esc_latch.triggered or demo.physical_esc_triggered():
                            trigger_physical_esc()
                            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                        if not choice.point:
                            return True
                        ok, why = _score_aim_safe(bot, last_frame, choice.point)
                        if not ok:
                            rejection = why
                        return ok

                    def send(command, params):
                        nonlocal rejection, completed_command, last_worker_hb_mono
                        guard()
                        work_snap = liveness.preflight()
                        diag.record_liveness(work_snap)
                        if not work_snap.allow_play:
                            raise_liveness_block(work_snap)
                        if selected.zone != zone_id or rect != demo._client(hwnd) or zone_tracker.instance_key != zone_id:
                            rejection = "stale"
                            return {"ok": False, "vetoed": "stale"}
                        verify_worker_and_read_seq(require_unchanged=True)
                        if esc_latch.triggered or demo.physical_esc_triggered():
                            trigger_physical_esc()
                            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                        last_worker_hb_mono = _refresh_worker_heartbeats_if_due(
                            bot,
                            last_worker_hb_sample,
                            cancel,
                            last_hb_mono=last_worker_hb_mono,
                            stop_label=stop_label,
                            mode_label=mode_label,
                        )
                        if not _guided_command_matches(choice, command, params, rect, bindings, sent):
                            rejection = "command_outside_choice"
                            return {"ok": False, "vetoed": rejection}
                        if command != "vision_release":
                            if (renewing and decision is None and selected is score_run.pending
                                    and _renewal_frame_matches(command,choice,_actions_held_keys(actions),
                                                               score_run.ack_time,start,completed_command,time.monotonic())):
                                current_kind,changed=zone_tracker.poll(force=True)
                                if (changed or current_kind!=resolved_kind or zone_tracker.instance_key!=zone_id
                                        or zone_tracker.log_loading):
                                    rejection="selection_zone_changed"
                                    return {"ok":False,"vetoed":rejection}
                                stages["renewal_frame"]=1
                                current_scene=observation(True)
                            else:
                                current_scene = _command_observation(command,choice,checked_scene,view)
                            current_controls = available_controls(choice.keys) if choice.kind=="play" else (
                                available_controls() if choice.kind=="panel" else ())
                            if (choice.kind == "play" and choice.keys and selected.skill_name
                                    and current_controls.get(choice.keys[-1]) != selected.skill_name):
                                rejection = "skill_changed"
                                checks.update(stage=command,reason=rejection,age_ms=round((time.monotonic()-after)*1000))
                                return {"ok": False, "vetoed": rejection}
                            checked_at=time.monotonic()
                            if not score_run.same_selection(selected,current_scene):
                                rejection="target_changed"
                                checks.update(stage=command,reason=rejection,age_ms=round((checked_at-after)*1000))
                                return {"ok":False,"vetoed":rejection}
                            if not _guided_recheck(choice, selected.screen, current_scene, current_controls,
                                                    after, checked_at):
                                if selected.screen=="field" and choice.kind=="play":
                                    checks.update(_input_check_evidence(choice,selected.screen,current_scene,current_controls,
                                                                        after,checked_at,command))
                                rejection = "choice_no_longer_available"
                                return {"ok": False, "vetoed": rejection}
                            if not allow():
                                rejection = "stale_or_unsafe_selection"
                                return {"ok": False, "vetoed": rejection}
                            verify_worker_and_read_seq(require_unchanged=True)
                            if time.monotonic() - after > .35:
                                rejection = "stale"
                                checks.update(stage=command,reason=rejection,age_ms=round((time.monotonic()-after)*1000))
                                return {"ok": False, "vetoed": rejection}
                            if choice.point and command != "mouse_curve":
                                x, y = choice.point
                                expected = rect[0] + round(rect[2]*x/960), rect[1] + round(rect[3]*y/576)
                                if _cursor_position() != expected:
                                    rejection = "cursor_moved"
                                    return {"ok": False, "vetoed": rejection}
                        m4 = command == "click" and params.get("button") == "x1"
                        begin = time.monotonic()
                        stages["observation_age"]=round((begin-after)*1000)
                        if command != "mouse_curve":
                            stages.setdefault("input",round((begin-start)*1000))
                        approved_action = choice.keys[-1] if choice.keys else choice.label
                        if approved_action == "mouse_right" and "mouse_right" in slots:
                            approved_action = f"skill_{slots['mouse_right']}"
                        elif approved_action == "mouse_left":
                            approved_action = "skill_1"
                        result = _dispatch(bot.call_worker, lost, command, params, observed_at=after, observed_client=rect,
                                           approved_key=_guided_key(choice, bindings) if command == "press_key" else None,
                                           approved_action=approved_action, approved_gesture=choice.kind,
                                           allow_own_right=_actions_holding_right(actions),allow_m4=m4)
                        at = time.monotonic()
                        completed_command = at
                        stages["worker"] += round((at-begin)*1000)
                        if wire is not None:
                            wire.record(command, params, result, at)
                        diag.record_attack_response(getattr(session, "worker", None), command, params, result)
                        if not _command_executed(result):
                            rejection = _rejection_code("worker_rejected",result.get("vetoed"))
                            return {"ok": False, "vetoed": "worker_rejected"}
                        labels = _sent_command_labels(command, params, choice, bindings)
                        if command != "mouse_curve":
                            sent.extend(labels)
                        diag.record_input(command, labels=labels, duration_ms=(at - begin) * 1000.)
                        return result

                    try:
                        if choice.kind == "panel" and choice.label == "open_tab_map":
                            release_held_inputs()
                            acked = send("press_key",dict(keys="tab",holdMs=45)).get("ok") is True
                            if acked:
                                tab_map_guard.record_toggle(bot.count_tab_overlay_wall_pixels_bgr(last_frame),after)
                                diag.record_gate("tab_overlay_map_open")
                        elif choice.kind != "play":
                            acked = _run_score_ui_choice(
                                choice, selected, shot, view, send, allow, actions, release_held_inputs
                            )
                        elif choice.keys == ("flask",):
                            release_held_inputs()
                            if allow():
                                acked = send("press_key", dict(keys=_guided_key(choice, bindings), holdMs=45)).get("ok") is True
                        else:
                            decision_frame=frame
                            for attempt in range(2):
                                if wire is not None:
                                    if attempt:
                                        wire.interrupt()
                                    wire.begin(decision_frame,_score_walk_zone_key(_perf_z_name,zone_id),
                                               pre_kind,start,prediction,source="score_policy")
                                roles = _resolve_role_by_key(skill_frame, prediction["keys"], slots)
                                success = actions.step_sustained(
                                    prediction, shot=shot, frame=decision_frame, bindings=bindings, sampled=choice,
                                    allow=allow, worker=send, role_by_key=roles, release_worker=release_worker,
                                )
                                if (success or attempt or decision is None or sent or completed_command!=start
                                        or rejection!="choice_no_longer_available" or _actions_holding(actions)
                                        or checks.get("stage")!="mouse_curve" or checks.get("reason")!="aim_changed"
                                        or checked_scene is None or len(checked_scene.bars)!=1
                                        or not 0.<=time.monotonic()-after<=.35):
                                    break
                                observed=observe(last_frame,latest_native,checked_scene.cursor,after)
                                refreshed=score_run.rejudge(selected,observed,available_controls(),after,zone_id,latest_native)
                                if refreshed is None:
                                    break
                                initial_check=dict(checks,point=list(choice.point),captured=selected.captured,
                                                   bars_before=selected.bars,action=score_run._name(choice))
                                decision=selected=refreshed
                                decision_frame=last_frame
                                choice=selected.action
                                aim=choice.point
                                stages["initial_aim"]=round((after-start)*1000)
                                start=after
                                prediction=dict(keys=list(choice.keys),confidence=selected.probability,
                                                cursor=[aim[0]/960,aim[1]/576])
                                checks={"rejudged":True,"initial":initial_check}
                                rejection="target_shifted"
                                diag.record_prediction(prediction)
                            acked = bool(success and (set(sent) == set(choice.keys) or
                                         (actions.last_hold_was_keep and not sent)))
                            if not acked and rejection == "target_shifted":
                                rejection = actions.last_drop_reason or "ack_mismatch"
                            if wire is not None:
                                wire.finish(actions, prediction, None, acked)
                            if acked and sent and decision and pre_kind in ("field", "combat"):
                                feedback.offer(decision_frame, start, time.monotonic(), sent, prediction["cursor"])
                    except demo._End as exc:
                        if str(exc) != "unsafe_screen":
                            raise
                        rejection = "unsafe_screen"
                    except _Stop as exc:
                        rejection = _rejection_code(exc.code,exc.detail)
                        if exc.code not in _PER_ACTION_VETO_CODES:
                            raise
                        diag.record_veto(exc.code, str(exc), exc.detail)
                    finally:
                        if decision is not None:
                            score_run.ack(decision, acked, time.monotonic(), reason=rejection, stages_ms=stages,checks=checks)
                        elif acked and sent and actions.last_hold_was_keep:
                            score_run.note_renewal(selected,after,completed_command,stages)
                        if not acked:
                            release_held_inputs()
                            if not decision:
                                score_run.hold_failed(after,zone_id,rejection,checks=checks)
                            elif rejection == "unsafe_screen":
                                score_run.unverified(after, zone_id, 0)
                            diag.record_drop(rejection)
                        after=_next_score_capture(after,completed_command,score_run.ack_time)

                ensure_session_and_overlay(hwnd, pid, guard)
                if cleanup:
                    guard()
                    seq=verify_worker_and_read_seq(require_unchanged=True)
                    if (_desktop_idle_seconds()>=3. and
                            _movement_cleanup(score_run,zone_tracker.instance_key,bindings,created)==cleanup):
                        result=bot.call_worker("release_interrupted_movement",
                                               dict(keys=list(cleanup),inputSeq=seq[0],mouseSeq=seq[1]))
                        if result.get("ok"):
                            diag.record_gate("movement_released")
                        elif result.get("error"):
                            diag.record_gate("movement_release_request_error")
                        else:
                            diag.record_gate("movement_release_refused")
                    _require_idle_keyboard()
                if had_recovery:
                    if predictor is not None:
                        predictor.reset()
                    if isinstance(getattr(feedback, "epoch", None), int):
                        feedback.epoch += 1
                    had_recovery = False

                preflight_window_safe(hwnd, pid, created)
                if source is None:
                    source = demo.GameFrames(foreground, frame_id_gen, native=score_run is not None)
                    source.start()

                diag.stage("running", "플레이 실행")
                diag.mark_running()
                after = None
                no_frame_streak = 0
                no_frame_started = None

                while not cancel.is_set():
                    cur_resting = bool(rest_scheduler is not None and rest_scheduler.resting)
                    stall_watchdog.touch(resting=cur_resting, active=True, token=source)
                    if rest_scheduler is not None:
                        _cur_zone_kind_rest = str(getattr(zone_tracker, "zone_kind", "") or "")
                        _safe_rest_now = _cur_zone_kind_rest in ("hideout", "town", "")
                        _rest_snap = rest_scheduler.tick(safe_to_rest=_safe_rest_now)
                        if _rest_snap.get("resting"):
                            now_rest_m = time.monotonic()
                            need_rest_flush = (not rest_released_inputs) or (now_rest_m - last_rest_flush_mono >= 5.0)
                            diag.record_rest_schedule(_rest_snap, flush=need_rest_flush)
                            if need_rest_flush:
                                last_rest_flush_mono = now_rest_m
                            stall_watchdog.touch(resting=True, active=True, token=source)
                            if not rest_released_inputs:
                                if score_run is not None:
                                    score_run.interrupt()
                                    score_run.policy.save()
                                    release_held_inputs()
                                try:
                                    bot.call_worker("vision_release", {})
                                except Exception:
                                    pass
                                rest_released_inputs = True
                            # 휴식 중에는 입력/프레임 중단이 정상 상태이므로 lost_state / no_frame 오복구 루프를 차단
                            lost.clear()
                            no_frame_streak = 0
                            no_frame_started = None
                            after = None
                            wait_cancellable(1.0)
                            continue
                        if rest_released_inputs:
                            diag.record_rest_schedule(_rest_snap, flush=True)
                            diag.mark_running()
                            last_rest_flush_mono = -999.0
                        else:
                            diag.record_rest_schedule(_rest_snap)
                        rest_released_inputs = False
                    guard()
                    if not liveness.snapshot().safe_for_window_calls:
                        preflight_window_safe(hwnd, pid, created)
                    rect = demo._client(hwnd)
                    shot, image = source.read(timeout=.3, after=after)
                    if after is not None and _is_short_no_frame(shot):
                        guard()
                        _require(
                            rect == demo._client(hwnd),
                            "게임 창 크기가 변경되어 다시 확인합니다.",
                            code="client_rect_changed",
                            category="focus",
                        )
                        verify_worker_and_read_seq(require_unchanged=True)
                        now_gap = time.monotonic()
                        if no_frame_started is None:
                            no_frame_started = now_gap
                        no_frame_streak += 1
                        if (
                            no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                            and (now_gap - no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                        ):
                            release_held_inputs()
                            diag.record_gate("capture_no_frame_gap")
                            diag.record_short_frame_gap()
                            wait_cancellable(_SHORT_NO_FRAME_RETRY_DELAY)
                            continue
                    handle_no_frame_liveness(shot)
                    _capture_ok(shot, hwnd, after)
                    no_frame_streak = 0
                    no_frame_started = None
                    after = shot["captureStart"]
                    frame, _ = demo._crop(shot, image, rect, native=score_run is not None)
                    if esc_latch.triggered or demo.physical_esc_triggered():
                        trigger_physical_esc()
                        raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                    _require(
                        frame.shape == (576, 960, 3) and frame.dtype == "uint8",
                        "게임 화면 프레임 형식이 올바르지 않습니다.",
                        code="invalid_frame_shape",
                        category="guard",
                    )
                    live_snap = liveness.observe(frame, shot.get("frameId"), after)
                    diag.record_liveness(live_snap)
                    if not live_snap.allow_play:
                        _hub_zone_kind = str(
                            getattr(zone_tracker, "log_zone_kind", "")
                            or getattr(zone_tracker, "zone_kind", "")
                            or ""
                        )
                        in_static_score_hub_ui = _should_allow_score_hub_static_frozen_screen(
                            live_snap,
                            score_run=score_run,
                            zone_kind=_hub_zone_kind,
                            frame=frame,
                            zone=str(getattr(zone_tracker, "instance_key", "") or ""),
                            now=float(after or 0.0),
                            raw=demo.client_view(shot,image,rect,native=True) if score_run is not None else None,
                        )
                        if in_static_score_hub_ui:
                            release_held_inputs()
                            liveness.reset()
                        else:
                            release_held_inputs()
                            if live_snap.state == LivenessState.RECOVERING or (
                                live_snap.state == LivenessState.NO_FRAME
                                and live_snap.safe_for_window_calls
                                and live_snap.reason_code in ("frame_timeout", "no_frame")
                            ):
                                liveness_was_recovering = True
                                emitter.emit(
                                    f"{mode_label} 복구 확인 중 ({live_snap.evidence.get('recovery_moving_streak', 0)}/"
                                    f"{live_snap.evidence.get('recovery_moving_required', 0)}, Esc로 정지)",
                                    kind="system",
                                    force=True,
                                )
                                continue
                            raise_liveness_block(live_snap)
                    if liveness_was_recovering:
                        if predictor is not None:
                            predictor.reset()
                        diag.mark_running()
                        liveness_was_recovering = False
                    screen_check_exc = None
                    guard()
                    _require(
                        rect == demo._client(hwnd),
                        "게임 창 크기가 변경되어 다시 확인합니다.",
                        code="client_rect_changed",
                        category="focus",
                    )
                    diag.record_frame()
                    if screen_check_exc is None:
                        last_hud_diag_refresh_mono = _maybe_refresh_healthy_hud_diag(
                            diag,
                            bot,
                            frame,
                            zone_kind=str(zone_tracker.log_zone_kind or zone_tracker.zone_kind or ""),
                            last_refresh_mono=last_hud_diag_refresh_mono,
                        )
                        if currency_counter is not None and _scan_inventory_slots_summary is not None:
                            try:
                                _inv_s = _scan_inventory_slots_summary(frame)
                                if _inv_s.get("inventory_open"):
                                    currency_counter.observe_inventory_frame(frame, inventory_open=True)
                                    diag.record_currency_metrics(currency_counter.snapshot())
                            except Exception:
                                pass
                    frame_sig = _frame_visual_sig(frame)
                    diag.record_frame_progress(frame_sig)
                    sample = dict(pid=os.getpid(), running=True, mode="vision", frameId=shot["frameId"])
                    verify_worker_and_read_seq(require_unchanged=True)
                    if screen_check_exc is None and 0 <= time.monotonic() - after <= .16:
                        feedback.offer(frame, after)
                    _write_atlas_worker_heartbeats(
                        bot,
                        sample,
                        cancel,
                        stop_label=stop_label,
                        mode_label=mode_label,
                    )
                    last_worker_hb_sample = sample
                    last_worker_hb_mono = time.monotonic()
                    pre_kind = "unknown"
                    pre_changed = False
                    if score_run is not None:
                        pre_kind, pre_changed = zone_tracker.poll(force=True)
                        _perf_deaths_now = int(zone_tracker.death_count)
                        _perf_deaths_delta = max(0, _perf_deaths_now - perf_prev_deaths)
                        perf_prev_deaths = _perf_deaths_now
                        _dead_portal_now = int(zone_tracker.dead_portal_blocks)
                        if _dead_portal_now > perf_prev_dead_portals:
                            perf_prev_dead_portals = _dead_portal_now
                            score_run.mark_dead_portal_from_log(zone_tracker.instance_key)
                        for _scene_ev in zone_tracker.consume_scene_events():
                            score_run.observe_log_scene(_scene_ev, zone_kind=pre_kind)
                        _perf_z_name = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "")
                        _trusted_pre_changed = bool(pre_changed and _perf_z_name and pre_kind != "unknown")
                        if _trusted_pre_changed and tab_map_guard is not None:
                            tab_map_guard.reset_for_zone()
                        if _trusted_pre_changed:
                            perf_zone_transition_seq += 1
                            if perf_exit_click_acked and _make_perf_evidence_id is not None:
                                perf_exit_trusted_evidence = {
                                    "event_id": _make_perf_evidence_id(
                                        diag.session_id,
                                        "exit_zone",
                                        perf_zone_transition_seq,
                                        perf_prev_zone_key,
                                        _perf_z_name,
                                    ),
                                    "verified": True,
                                    "kind": "zone_transition",
                                }
                            if (
                                perf_hideout_portal_acked
                                and perf_prev_zone_kind in ("hideout", "town", "hub")
                                and pre_kind in ("field", "combat")
                                and zone_tracker.is_atlas_map
                            ):
                                if _make_perf_evidence_id is not None:
                                    perf_atlas_entry_evidence = {
                                        "event_id": _make_perf_evidence_id(
                                            diag.session_id,
                                            "atlas_map_entry",
                                            perf_zone_transition_seq,
                                            _perf_z_name,
                                        ),
                                        "verified": True,
                                        "kind": "map_entered",
                                    }
                                if perf_events is not None:
                                    try:
                                        perf_events.note_map_entry_confirmed(
                                            from_zone_kind=perf_prev_zone_kind,
                                            to_zone_key=_perf_z_name,
                                            to_zone_kind=pre_kind,
                                            trusted_transition=True,
                                            committed_portal_entry=True,
                                            entry_key=f"seq_{perf_zone_transition_seq}",
                                        )
                                    except Exception:
                                        pass
                                perf_hideout_portal_acked = False
                                perf_map_banner_streak = 0
                        if perf_events is not None:
                            try:
                                perf_events.observe_zone_state(
                                    zone_key=_perf_z_name,
                                    zone_kind=pre_kind,
                                    trusted_transition=_trusted_pre_changed,
                                    deaths_delta=_perf_deaths_delta,
                                    transition_seq=perf_zone_transition_seq,
                                )
                                perf_events.maybe_schedule_evaluate()
                            except Exception:
                                pass
                        perf_prev_zone_kind = pre_kind
                        perf_prev_zone_key = _perf_z_name
                        shot["client"] = rect
                        _play_score_frame()
                        diag.score_snapshot = score_run.snapshot()
                        consecutive_recoveries = 0
                        continue
            except (_Stop, demo._End) as exc:
                release_held_inputs()
                if isinstance(exc, _Stop):
                    code, category, msg, detail = exc.code, exc.category, str(exc), exc.detail
                else:
                    code, category, msg = _end_message_and_category(exc)
                    detail = getattr(exc, "detail", "")
                if score_run is not None:
                    score_run.recover(zone_tracker.instance_key,time.monotonic(),code)
                if code=="hands_off" and detail in ("keyboard_modifier","keyboard_movement","keyboard_function","keyboard_other"):
                    diag.record_gate(detail)

                if (
                    code in _STICKY_STOP_CODES
                    or code in _FATAL_CODES
                    or sticky_stop[0] is not None
                    or esc_latch.triggered
                    or demo.physical_esc_triggered()
                ):
                    if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                        _raise_sticky()
                    if (esc_latch.triggered or demo.physical_esc_triggered()) and code != "escape":
                        trigger_physical_esc()
                        raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                    raise

                if code in ("focus_lost", "focus_failed", "focus_waiting_unrelated"):
                    liveness.on_focus_change(False)
                had_recovery = True
                consecutive_recoveries += 1
                needs_restart = code in _RESTART_SESSION_CODES
                needs_source_reset = _should_reset_capture_source(
                    code,
                    consecutive_recoveries,
                    needs_restart=needs_restart,
                )
                teardown_runtime(close_session=needs_restart, close_source=needs_source_reset, release=True)

                if sticky_stop[0] is not None or esc_latch.triggered or demo.physical_esc_triggered():
                    if sticky_stop[0] is not None:
                        _raise_sticky()
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")

                waiting = code in _WAIT_CODES
                retries = diag.record_recovery(code, msg, category=category, detail=detail, waiting=waiting)
                delay = _backoff_delay(
                    consecutive_recoveries,
                    cap=4.0 if (needs_restart or code in ("capture_no_frame", "game_hung", "frozen_screen")) else 2.0,
                )
                if waiting:
                    emitter.emit(f"{mode_label} 대기 중 ({msg}, 재시도 {retries}회, Esc로 정지)", kind="system", force=True)
                else:
                    emitter.emit(
                        f"{mode_label} 복구 중 ({msg}, {delay:.1f}초 후 재시도 {retries}회, Esc로 정지)",
                        kind="system",
                        force=True,
                    )
                if score_run is not None and code in ("focus_lost","focus_failed","focus_waiting_unrelated","hands_off","mouse_held","score_frame_invalid"):
                    delay=.10
                wait_cancellable(delay)
            except Exception as exc:
                import traceback
                release_held_inputs()
                if esc_latch.triggered or demo.physical_esc_triggered():
                    trigger_physical_esc()
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                if cancel.is_set() or sticky_stop[0] is not None:
                    if sticky_stop[0] is not None:
                        _raise_sticky()
                    break
                now_exc = time.monotonic()
                exc_key = f"{type(exc).__name__}:{exc}"
                should_log_exc = (exc_key != last_exc_log_key) or (now_exc - last_exc_log_at >= 10.0)
                if should_log_exc:
                    last_exc_log_key = exc_key
                    last_exc_log_at = now_exc
                    tb_text = traceback.format_exc()
                    detail_text = _record_session_exception(locals().get("root_path"), exc, tb_text)
                else:
                    detail_text = f"{exc_key} (throttled)"
                try:
                    reconcile_game_target(allow_initial_no_game=False)
                except _Stop as stop_exc:
                    had_recovery = True
                    consecutive_recoveries += 1
                    delay = _backoff_delay(consecutive_recoveries, cap=4.0)
                    retries = diag.record_recovery(stop_exc.code, str(stop_exc), category=stop_exc.category, detail=stop_exc.detail, waiting=False)
                    if should_log_exc:
                        emitter.emit(f"{mode_label} 대기 중 ({stop_exc}, {delay:.1f}초 후 재시도 {retries}회, Esc로 정지)", kind="system", force=True)
                    wait_cancellable(delay)
                    continue
                if score_run is not None:
                    try:
                        score_run.recover(zone_tracker.instance_key, now_exc, "frame_exception")
                    except Exception:
                        pass
                    try:
                        score_run.pending = None
                        score_run.proposal = None
                    except Exception:
                        pass
                had_recovery = True
                consecutive_recoveries += 1
                try:
                    teardown_runtime(close_session=False, close_source=False, release=True)
                except Exception:
                    pass
                retries = diag.record_recovery(
                    "frame_exception",
                    f"{type(exc).__name__}",
                    category="guard",
                    detail=detail_text,
                    waiting=False,
                )
                delay = max(0.25, _backoff_delay(consecutive_recoveries, cap=4.0))
                if should_log_exc:
                    emitter.emit(
                        f"{mode_label} 프레임 예외 복구 중 ({type(exc).__name__}, 재시도 {retries}회, Esc로 정지)",
                        kind="system",
                        force=True,
                    )
                wait_cancellable(delay)

        if cancel.is_set():
            code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
            if category:
                diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
            else:
                diag.finish(code, msg, cancel_reason=cancel_reason)
        else:
            diag.finish("stopped", stop_label)
    except _Stop as exc:
        if exc.category:
            diag.fail(
                exc.code,
                str(exc),
                category=exc.category,
                detail=exc.detail,
                cancel_reason=exc.cancel_reason,
            )
        else:
            diag.finish(exc.code, str(exc), detail=exc.detail, cancel_reason=exc.cancel_reason)
        raise
    except demo._End as exc:
        code, category, detail_msg = _end_message_and_category(exc)
        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        diag.fail(code, prefix + detail_msg, category=category, detail=getattr(exc, "detail", ""))
        raise
    except Exception as exc:
        import traceback

        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        tb_text = traceback.format_exc()
        detail_text = _record_session_exception(locals().get("root_path"), exc, tb_text)
        diag.fail("exception", f"{prefix}{type(exc).__name__}", category="guard", detail=detail_text)
        raise
