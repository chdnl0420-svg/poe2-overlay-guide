"""POE2 로컬 OpenCV 몬스터 탐지, 공격 및 Tab 경로 이동."""
from __future__ import annotations

from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.wintypes
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import cycle
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .inventory import _has_dark_label_band
from .legacy_feedback import start as start_legacy_feedback
from .poe2_boss_patterns import AttackPattern, charge_cues, detect_attack_cues, predict_attacks
from .poe2_boss_patterns import roll_axis
from .attack_orbit import AttackOrbit, preview_only, timed_danger
from .poe2_monster_detector import (
    MultiFrameMotionDetector,
    _merge_motion_boxes,
    _get_hanning,
    _is_in_hud_mask,
    detect_monster_hp_bars_bgr,
    detect_monsters_residual_flow_bgr,
)
from .poe2_quest_goal_matcher import normalize_ko_text, same_exit, QuestGoalTracker, build_goal_profile, classify_label_target, extract_dark_label_boxes_bgr, is_interaction_label, match_portal_label
from .poe2_quest_goal_matcher import _label_features, stash_pair, field_interaction_target
from .poe2_quest_goal_matcher import _destination, _hop, _place

from .state import ROOT as BASE_DIR, log_event
from .tab_atlas import TabAtlas, instance_key, blocked_run
from .portal_navigation import PortalRoute, allowed_exit, boss_pending
from .boss_motion import BossMotion, same_title
from .scenery import anchored_scenery, visible_motion
from .combat_priority import adds_first
from .hover_outline import boss_cursor_lock, red_outline, outline_center
from .play_audit import BossPolicy, PlayAudit, special_bar
from .skill_bar import SkillBar, MOUSE, valid_key

try:
    from .combat_flight_recorder import CombatFlightRecorder
except Exception:
    CombatFlightRecorder = None

_NEXT_FRAME_ID = 0


def _next_frame_id() -> int:
    global _NEXT_FRAME_ID
    _NEXT_FRAME_ID += 1
    return _NEXT_FRAME_ID
WORKER_FILE = BASE_DIR / "worker.json"
STATUS_FILE = BASE_DIR / "reflex_bot_status.json"
DEBUG_BOXES_FILE = BASE_DIR / "reflex_debug_boxes.json"
AI_BOXES_FILE = BASE_DIR / "reflex_ai_boxes.json"
AI_BOXES_MAX_AGE_SEC = 1.5
TOOLS_STATE_FILE = BASE_DIR / "reflex_tools_state.json"
TUNING_FILE = BASE_DIR / "reflex_tuning.json"
DEATH_LOG_FILE = BASE_DIR / "death_analysis_log.json"
LESSONS_FILE = BASE_DIR / "poe2_play_lessons.txt"
STOP_FLAG = BASE_DIR / "reflex_stop.flag"
PAUSE_FLAG = BASE_DIR / "reflex_pause.flag"
STREAM_STOP_FLAG = BASE_DIR / "continuous_stream_stop.flag"
OVERLAY_STOP_FLAG = BASE_DIR / "debug_overlay_stop.flag"
OVERLAY_HEARTBEAT_FILE = BASE_DIR / "overlay_heartbeat.json"
NAV_DEBUG_VIEW_FILE = BASE_DIR / "reflex_nav_debug_view.jpg"
STREAM_STATUS_FILE = BASE_DIR / "continuous_stream_status.json"

DEFAULT_TUNING: Dict[str, float] = {
    "hp_flask_threshold": 0.60,
    "mp_flask_threshold": 0.35,
    "w_escape_dist_ratio": 0.115,
    "w_cooldown": 3.2,
    "orbit_step_deg": 52.0,
    "dodge_hp_drop": 0.15,
    "move_interval_min": 0.10,
    "move_interval_max": 0.20,
    "combat_move_scale": 0.48,
}

MAX_MELEE_ESCAPE_DIST_RATIO = 0.13
MIN_MOVE_START_GAP_MIN = 0.22
MIN_MOVE_START_GAP_MAX = 0.40
POST_MOVE_RELEASE_CLICK_DELAY_MIN = 0.05
POST_MOVE_RELEASE_CLICK_DELAY_MAX = 0.15

DIR_NAME_TO_VEC: Dict[str, Tuple[float, float]] = {
    "N": (0.0, -0.90),
    "NE": (0.72, -0.68),
    "E": (0.92, 0.05),
    "SE": (0.75, 0.66),
    "S": (0.05, 0.90),
    "SW": (-0.72, 0.68),
    "W": (-0.90, 0.05),
    "NW": (-0.72, -0.68),
}

EXPLORE_DIRS: List[Tuple[float, float]] = [
    (0.0, -0.90),    # 0: N
    (0.72, -0.68),   # 1: NE
    (0.92, 0.05),    # 2: E
    (0.75, 0.66),    # 3: SE
    (0.05, 0.90),    # 4: S
    (-0.72, 0.68),   # 5: SW
    (-0.90, 0.05),   # 6: W
    (-0.72, -0.68),  # 7: NW
]
DIR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    for attempt in range(2):
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            return value if isinstance(value, dict) else None
        except PermissionError:
            if not attempt:
                time.sleep(.004)
        except (OSError,ValueError):
            return None
    return None


def write_json_safe(path: Path, data: Dict[str, Any]) -> bool:
    if path == STATUS_FILE:
        data = dict(data, updatedAt=time.time())
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    operation = "write"
    attempts = 1
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        operation = "replace"
        is_status_target = path in (STREAM_STATUS_FILE, STATUS_FILE)
        max_attempts = 3 if is_status_target else 2 if path == DEBUG_BOXES_FILE else 1
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            try:
                os.replace(tmp, path)
                return True
            except OSError as exc:
                retryable = (
                    isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (32, 33)
                    if is_status_target
                    else isinstance(exc, PermissionError)
                    if path == DEBUG_BOXES_FILE
                    else False
                )
                if not retryable or attempt >= max_attempts:
                    raise
                time.sleep(.003)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            import logging
            logging.getLogger(__name__).warning(
                "write_json_safe failed target=%s operation=%s winerror=%s errno=%s attempts=%d",
                path.name,
                operation,
                getattr(exc, "winerror", None),
                getattr(exc, "errno", None),
                attempts,
            )
        except Exception:
            pass
        return False


def load_tuning() -> Dict[str, float]:
    out = dict(DEFAULT_TUNING)
    raw = read_json_safe(TUNING_FILE)
    if isinstance(raw, dict):
        for k in out:
            if k in raw:
                try:
                    out[k] = float(raw[k])
                except Exception:
                    pass
    else:
        write_json_safe(TUNING_FILE, out)
    return out


def load_tools_state() -> Dict[str, Any]:
    raw = read_json_safe(TOOLS_STATE_FILE)
    if not isinstance(raw, dict):
        raw = {}
    out = {
        "auto_detect_monsters": raw.get("auto_detect_monsters") is True,
        "auto_attack": raw.get("auto_attack") is True,
        "auto_move": raw.get("auto_move") is True,
        "move_direction": "AUTO",
        "force_move_until": 0.0,
    }
    if isinstance(raw.get("move_direction"), str) and raw["move_direction"].strip():
        out["move_direction"] = raw["move_direction"].strip().upper()
    if "force_move_until" in raw:
        try:
            out["force_move_until"] = float(raw["force_move_until"])
        except Exception:
            out["force_move_until"] = 0.0
    return out


def _worker_pid_alive(worker_file: Optional[Path] = None) -> bool:
    wf = WORKER_FILE if worker_file is None else worker_file
    st = read_json_safe(wf)
    if not isinstance(st, dict):
        return False
    try:
        pid = int(st.get("pid") or 0)
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        import psutil
        return bool(psutil.pid_exists(pid))
    except Exception:
        return False


_legacy_feedback = None


def call_worker(action: str, params: Optional[Dict[str, Any]] = None, timeout: float = 0.60) -> Dict[str, Any]:
    st = read_json_safe(WORKER_FILE)
    if not st or not st.get("port") or not st.get("token"):
        return {"ok": False, "error": "NO_WORKER"}
    if isinstance(params, dict) and params.get("holdMs") is not None:
        try:
            timeout = max(timeout, float(params["holdMs"]) / 1000.0 + 0.45)
        except (TypeError, ValueError):
            pass
    if action in ("mouse_curve", "screenshot", "move_keep", "move_start", "ice_start", "ice_keep"):
        timeout = max(timeout, 1.65)
    body = json.dumps({"action": action, "params": params or {}}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(st['port'])}/action",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-AG-CU-Token": str(st["token"]),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            if _legacy_feedback is not None:
                _legacy_feedback.received(action, params, result)
            return result
    except Exception as exc:
        return {"ok": False, "error": "HTTP_ERROR", "message": str(exc)}


def is_worker_shutdown_signal(
    resp: Optional[Dict[str, Any]],
    http_error_streak: int = 0,
    worker_alive: Optional[bool] = None,
) -> Tuple[bool, int, Optional[str]]:
    """워커 응답에서 컴퓨터사용 종료/Esc 긴급정지/연결 끊김 여부를 판별합니다."""
    limit = 12 if ( _worker_pid_alive() if worker_alive is None else bool(worker_alive) ) else 2
    if not isinstance(resp, dict):
        next_streak = http_error_streak + 1
        if next_streak >= limit:
            return True, next_streak, "HTTP_ERROR"
        return False, next_streak, None

    err = str(resp.get("error") or "")
    if err == "EMERGENCY_STOPPED" or bool(resp.get("emergencyStopped")):
        return True, 0, "EMERGENCY_STOPPED"
    if err == "NO_WORKER":
        return True, http_error_streak + 1, "NO_WORKER"
    if err == "HTTP_ERROR":
        next_streak = http_error_streak + 1
        if next_streak >= limit:
            return True, next_streak, "HTTP_ERROR"
        return False, next_streak, None
    if resp.get("ok"):
        return False, 0, None
    return False, http_error_streak, None


def shutdown_all_linked_tools(
    reason: str = "computer_use_stopped",
    tools_state_file: Optional[Path] = None,
    stream_stop_flag: Optional[Path] = None,
    overlay_stop_flag: Optional[Path] = None,
) -> Dict[str, Any]:
    """컴퓨터사용 종료/긴급정지 시 3개 도구 OFF + 감시 데몬·오버레이 종료 플래그를 일괄 생성합니다."""
    if tools_state_file is None:
        tools_state_file = TOOLS_STATE_FILE
    if stream_stop_flag is None:
        stream_stop_flag = STREAM_STOP_FLAG
    if overlay_stop_flag is None:
        overlay_stop_flag = OVERLAY_STOP_FLAG
    raw = read_json_safe(tools_state_file)
    move_dir = "AUTO"
    if isinstance(raw, dict):
        d = str(raw.get("move_direction") or "").strip().upper()
        if d in DIR_NAME_TO_VEC or d == "AUTO":
            move_dir = d
    next_state: Dict[str, Any] = {
        "auto_detect_monsters": False,
        "auto_attack": False,
        "auto_move": False,
        "move_direction": move_dir,
        "force_move_until": 0.0,
    }
    write_json_safe(tools_state_file, next_state)
    msg = f"{reason or 'computer_use_stopped'}\n"
    for flag_path in (stream_stop_flag, overlay_stop_flag):
        try:
            flag_path.write_text(msg, encoding="utf-8")
        except Exception:
            pass
    return next_state


def check_all_modules_ready(
    tools_cfg: Dict[str, Any],
    now: Optional[float] = None,
    overlay_heartbeat_file: Path = OVERLAY_HEARTBEAT_FILE,
    stream_status_file: Path = STREAM_STATUS_FILE,
    max_heartbeat_age_sec: float = 1.25,
    max_stream_age_sec: float = 1.25,
) -> Tuple[bool, str]:
    """모든 모듈(몬스터 감지 + 디버그 오버레이 + 감시 데몬) 기동 여부를 검사하는 하드 인터록."""
    cur_t = time.time() if now is None else float(now)
    if tools_cfg.get("auto_detect_monsters") is not True:
        return False, "auto_detect_monsters_off"

    hb = read_json_safe(overlay_heartbeat_file)
    if not isinstance(hb, dict) or hb.get("running") is not True:
        return False, "overlay_offline"
    try:
        hb_ts = float(hb.get("ts", 0.0) or 0.0)
    except Exception:
        hb_ts = 0.0
    if hb_ts <= 0.0 or not -0.1 <= cur_t - hb_ts <= max_heartbeat_age_sec:
        return False, "overlay_heartbeat_stale"

    st = read_json_safe(stream_status_file)
    if not isinstance(st, dict) or st.get("running") is not True:
        return False, "stream_daemon_offline"
    try:
        st_mtime = float(stream_status_file.stat().st_mtime)
    except Exception:
        st_mtime = 0.0
    if st_mtime <= 0.0 or not -0.1 <= cur_t - st_mtime <= max_stream_age_sec:
        return False, "stream_daemon_stale"

    return True, "ok"


def diagnose_ingame_hud_bgr(img_bgr: np.ndarray) -> Dict[str, Any]:
    """Return compact diagnostic metrics explaining why is_active_ingame_hud_bgr passed or failed."""
    if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3:
        return {"hud": False, "reason": "invalid_frame"}
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return {"hud": False, "reason": "too_small", "shape": [h, w, 3]}
    bottom = img_bgr[int(h * 0.795):, :]
    skills = cv2.cvtColor(bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)], cv2.COLOR_BGR2GRAY)
    skills_ratio = (
        cv2.countNonZero(cv2.compare(cv2.absdiff(skills[1:], skills[:-1]), 24, cv2.CMP_GT)) / float(skills.size)
        if skills.size > 0
        else 0.0
    )
    orb_metrics = []
    for side, channel in ((bottom[:, :int(w * 0.13)], 2), (bottom[:, int(w * 0.87):], 0)):
        core = side[int(h*0.06):int(h*0.158), int(w*0.035):int(w*0.095)]
        channels = cv2.split(core)
        dominant = cv2.subtract(channels[channel], channels[2 - channel])
        gray = cv2.cvtColor(side, cv2.COLOR_BGR2GRAY)
        frame = cv2.absdiff(gray[:, 1:], gray[:, :-1])
        fr_ratio = cv2.countNonZero(cv2.compare(frame, 24, cv2.CMP_GT)) / float(frame.size) if frame.size > 0 else 0.0
        dom_ratio = cv2.countNonZero(cv2.compare(dominant, 36, cv2.CMP_GE)) / float(dominant.size) if dominant.size > 0 else 0.0
        orb_metrics.append((fr_ratio, dom_ratio))
    l_fr, l_dom = orb_metrics[0]
    r_fr, r_dom = orb_metrics[1]

    strip = cv2.cvtColor(bottom[-max(6, int(h * 0.035)):, int(w * 0.32):int(w * 0.68)], cv2.COLOR_BGR2GRAY)
    rows = cv2.reduce(strip, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
    span = cv2.reduce(strip, 0, cv2.REDUCE_MAX) - cv2.reduce(strip, 0, cv2.REDUCE_MIN)
    s_ptp = float(np.ptp(rows))
    s_rmax = float(rows.max())
    s_span = cv2.countNonZero(cv2.inRange(span, 40, 255)) / float(strip.shape[1]) if strip.shape[1] > 0 else 0.0

    wide_strip = cv2.cvtColor(bottom[-max(10, int(h * 0.060)):, int(w * 0.32):int(w * 0.68)], cv2.COLOR_BGR2GRAY)
    w_rows = cv2.reduce(wide_strip, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
    w_span_arr = cv2.reduce(wide_strip, 0, cv2.REDUCE_MAX) - cv2.reduce(wide_strip, 0, cv2.REDUCE_MIN)
    w_ptp = float(np.ptp(w_rows))
    w_rmax = float(w_rows.max())
    w_span = cv2.countNonZero(cv2.inRange(w_span_arr, 35, 255)) / float(wide_strip.shape[1]) if wide_strip.shape[1] > 0 else 0.0

    # Core checks: skill bar + both orb borders + at least one colored globe (handles 0-mana combat bursts)
    orbs_ok = (l_fr >= 0.04 and r_fr >= 0.04 and max(l_dom, r_dom) >= 0.05)
    strip_ok = (s_ptp >= 32.0 and s_rmax >= 64.0 and s_span >= 0.55)
    strong_core_hud = (skills_ratio >= 0.08 and l_fr >= 0.04 and r_fr >= 0.04 and max(l_dom, r_dom) >= 0.15)
    wide_ok = (strong_core_hud and w_ptp >= 20.0 and w_rmax >= 55.0 and w_span >= 0.45)
    hud_ok = bool(skills_ratio >= 0.06 and orbs_ok and (strip_ok or wide_ok))

    return {
        "hud": hud_ok,
        "shape": [h, w, 3],
        "mean": round(float(np.mean(img_bgr)), 1),
        "skills": round(skills_ratio, 4),
        "l_fr": round(l_fr, 4),
        "l_dom": round(l_dom, 4),
        "r_fr": round(r_fr, 4),
        "r_dom": round(r_dom, 4),
        "s_ptp": round(s_ptp, 1),
        "s_rmax": round(s_rmax, 1),
        "s_span": round(s_span, 3),
        "w_ptp": round(w_ptp, 1),
        "w_span": round(w_span, 3),
    }


def is_active_ingame_hud_bgr(img_bgr: np.ndarray) -> bool:
    return bool(diagnose_ingame_hud_bgr(img_bgr).get("hud", False))


def is_town_or_ui_safe_pause(
    stream_st: Optional[Dict[str, Any]],
    now: Optional[float] = None,
    max_age_sec: float = 15.0,
) -> bool:
    """Vision 감독이 최근 max_age_sec 이내 town/ui_open 판정 시 모든 클릭/이동/공격 하드 차단."""
    if not isinstance(stream_st, dict):
        return False
    decision = stream_st.get("lastVisionDecision")
    if not isinstance(decision, dict):
        return False
    scene = str(decision.get("scene") or "").strip().lower()
    if scene not in ("town", "ui_open"):
        return False

    ts_raw = stream_st.get("lastCycleAt")
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        return False
    try:
        iso = ts_raw.strip()
        if iso.endswith("Z"):
            iso = iso[:-1] + "+00:00"
        cycle_ts = datetime.fromisoformat(iso).timestamp()
    except Exception:
        return False

    cur_now = time.time() if now is None else float(now)
    age = cur_now - cycle_ts
    return -5.0 <= age <= float(max_age_sec)


def human_delay(min_s: float, max_s: float, mean_ratio: float = 0.45) -> float:
    span = max(0.01, max_s - min_s)
    val = random.gauss(min_s + span * mean_ratio, span * 0.24)
    if random.random() < 0.10:
        val += random.uniform(span * 0.12, span * 0.28)
    return max(min_s, min(max_s, val))


def click_distance_extra_delay(
    prev_pt: Optional[Tuple[float, float]],
    cur_pt: Optional[Tuple[float, float]],
    ref_span: float = 960.0,
) -> float:
    """이전 클릭/조향 좌표와 현재 목표 좌표 사이 거리가 멀수록 약간 더 긴 인간형 추가 딜레이(0.00 ~ ~0.085s)를 반환."""
    if prev_pt is None or cur_pt is None or ref_span <= 1.0:
        return 0.0
    d_norm = min(1.35, math.dist(prev_pt, cur_pt) / float(ref_span))
    if d_norm <= 0.04:
        return 0.0
    base = 0.058 * (d_norm ** 0.85)
    return round(base * random.uniform(0.84, 1.18), 4)


def detect_danger_telegraph_bgr(img_bgr: np.ndarray) -> bool:
    h, w = img_bgr.shape[:2]
    roi = img_bgr[int(h * 0.33):int(h * 0.63), int(w * 0.37):int(w * 0.63)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m_red = cv2.inRange(hsv, np.array([0, 195, 195]), np.array([9, 255, 255]))
    m_mag = cv2.inRange(hsv, np.array([145, 175, 185]), np.array([175, 255, 255]))
    return float(np.mean(cv2.bitwise_or(m_red, m_mag) > 0)) >= 0.075


def _top_boss_bar_max_width(
    img_bgr: np.ndarray,
    hsv: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    """상단 중앙 보스/타겟 HUD 체력바 ROI에서 유효 빨간 바 최대 폭(px)과 ROI 폭(px)을 반환."""
    if img_bgr is None or img_bgr.ndim != 3:
        return 0, 0
    h, w = img_bgr.shape[:2]
    y0, y1 = int(h * 0.03), int(h * 0.14)
    x0, x1 = int(w * 0.28), int(w * 0.72)
    if y1 <= y0 or x1 <= x0:
        return 0, 0
    if hsv is not None and hsv.shape[:2] == (h, w):
        roi_hsv = hsv[y0:y1, x0:x1]
    else:
        roi_hsv = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(roi_hsv, np.array([0, 110, 45]), np.array([10, 255, 255]))
    m2 = cv2.inRange(roi_hsv, np.array([166, 110, 45]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bw = 0
    min_bw = int(w * 0.08)
    max_bh = int(h * 0.04)
    for c in cnts:
        _, _, bw, bh = cv2.boundingRect(c)
        if bw >= min_bw and 3 <= bh <= max_bh:
            best_bw = max(best_bw, bw)
    return best_bw, int(x1 - x0)


def detect_top_boss_bar_bgr(img_bgr: np.ndarray) -> bool:
    """화면 상단 중앙(보스/타겟 HUD 큰 체력바, 예: 파리둔 보병) 존재 여부 판별."""
    best_bw, _ = _top_boss_bar_max_width(img_bgr)
    return best_bw > 0


def measure_top_boss_bar_ratio_bgr(
    img_bgr: np.ndarray,
    hsv: Optional[np.ndarray] = None,
) -> float:
    """상단 보스 체력바가 활성일 때 현재 체력바 채움 비율(0.0~1.0)을 반환."""
    if img_bgr is None or img_bgr.ndim != 3 or not detect_top_boss_bar_bgr(img_bgr):
        return 0.0
    best_bw, roi_w = _top_boss_bar_max_width(img_bgr, hsv=hsv)
    if best_bw > 0 and roi_w > 0:
        return min(1.0, float(best_bw) / float(roi_w))
    sb = special_bar(img_bgr)
    if sb and sb[0] == "boss" and sb[1] > 0:
        return min(1.0, float(sb[1]) / 100.0)
    return 1.0


def build_overlay_ignore_mask(
    h: int,
    w: int,
    prev_rects: Optional[List[Dict[str, Any]]] = None,
    prev_aim_xy: Optional[Tuple[int, int]] = None,
    border_pad: int = 6,
    *,
    nav_debug: Optional[Dict[str, Any]] = None,
    boss_pattern: Optional[Dict[str, Any]] = None,
    include_chrome: bool = False,
) -> np.ndarray:
    """직전 틱 오버레이 사각형·라벨·화살표·조준선·경로선(navDebug)·경고 다각형·상단 배지 제외 마스크 생성."""
    mask = np.zeros((h, w), dtype=np.uint8)

    thick = max(4, int(border_pad) * 2)
    for r in prev_rects or []:
        x = int(r.get("x", 0))
        y = int(r.get("y", 0))
        bw = int(r.get("w", 0))
        bh = int(r.get("h", 0))
        if bw <= 0 or bh <= 0:
            continue
        cv2.rectangle(mask, (x, y), (x + bw, y + bh), 255, thick)
        cv2.rectangle(mask, (max(0, x - 4), max(0, y - 18)), (min(w - 1, x + 78), min(h - 1, y + 4)), 255, -1)
        if "fromX" in r and "fromY" in r and "cx" in r and "cy" in r:
            cv2.line(mask, (int(r["fromX"]), int(r["fromY"])), (int(r["cx"]), int(r["cy"])), 255, max(6, border_pad + 2))

    if prev_aim_xy is not None:
        ax, ay = int(prev_aim_xy[0]), int(prev_aim_xy[1])
        cv2.circle(mask, (ax, ay), 14, 255, 8)
        cv2.line(mask, (ax - 18, ay), (ax + 18, ay), 255, 6)
        cv2.line(mask, (ax, ay - 18), (ax, ay + 18), 255, 6)
        cv2.rectangle(mask, (max(0, ax + 6), max(0, ay - 18)), (min(w - 1, ax + 44), min(h - 1, ay + 4)), 255, -1)

    if isinstance(nav_debug, dict):
        pts = [(int(pt[0]), int(pt[1])) for pt in (nav_debug.get("pathImg") or []) if isinstance(pt, (list, tuple)) and len(pt) == 2]
        if len(pts) >= 2:
            cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, 8)
        g_pt = nav_debug.get("goalImg")
        if isinstance(g_pt, (list, tuple)) and len(g_pt) == 2:
            cv2.circle(mask, (int(g_pt[0]), int(g_pt[1])), 14, 255, -1)
        m_pt = nav_debug.get("moveImg")
        o_pt = nav_debug.get("originImg")
        if isinstance(m_pt, (list, tuple)) and len(m_pt) == 2:
            mx, my = int(m_pt[0]), int(m_pt[1])
            cv2.circle(mask, (mx, my), 12, 255, -1)
            if isinstance(o_pt, (list, tuple)) and len(o_pt) == 2:
                cv2.line(mask, (int(o_pt[0]), int(o_pt[1])), (mx, my), 255, 6)

    if isinstance(boss_pattern, dict):
        for poly_key in ("area", "source"):
            poly = boss_pattern.get(poly_key)
            if isinstance(poly, (list, tuple)) and len(poly) >= 3:
                arr = np.array([[int(p[0]), int(p[1])] for p in poly], dtype=np.int32)
                cv2.polylines(mask, [arr], True, 255, 8)
        esc = boss_pattern.get("escapePoint")
        if isinstance(esc, (list, tuple)) and len(esc) == 2:
            cv2.line(mask, (int(w * 0.5), int(h * 0.47)), (int(esc[0]), int(esc[1])), 255, 8)

    if include_chrome:
        cv2.rectangle(mask, (0, 0), (w - 1, h - 1), 255, 10)
        bx0 = max(0, int(w * 0.5 - 220))
        bx1 = min(w - 1, int(w * 0.5 + 220))
        cv2.rectangle(mask, (bx0, 0), (bx1, min(h - 1, 62)), 255, -1)

    return mask


def body_extent(image,cx,top,width,limit):
    """Estimate the first continuous foreground below a health bar."""
    radius=width//2
    fallback=min(limit,max(8,width//2))
    if cx<radius or cx+radius>image.shape[1]:
        return fallback
    patch=image[top:top+limit,cx-radius:cx+radius]
    if len(patch)<fallback:
        return max(1,len(patch))
    band=max(2,width//6)
    left=patch[:,:band].mean(axis=1)
    right=patch[:,-band:].mean(axis=1)
    body=patch[:,radius-band:radius+band].mean(axis=1)
    contrast=np.minimum(np.abs(body-left).max(axis=1),np.abs(body-right).max(axis=1))
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    texture=np.minimum(gray[:,:radius].std(axis=1),gray[:,radius:].std(axis=1))
    broad=cv2.morphologyEx((texture>13).astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((band,1),np.uint8))
    for contour in cv2.findContours(broad,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        _,offset,_,height=cv2.boundingRect(contour)
        if offset<=band*2 and height>=width:
            fallback=max(fallback,offset+height)
    mask=(contrast>=18).astype(np.uint8)[:,None]
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((band,1),np.uint8))
    spans=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    ends=[y+h for _,y,_,h in map(cv2.boundingRect,spans) if y<=band and h>=band]
    if fallback>=width:
        ends.append(fallback)
    return min(limit,max(band*2,max(ends,default=fallback)))


def detect_monsters_with_boxes_bgr(
    img_bgr: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    *,
    hsv: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, int, float, bool]], List[Dict[str, Any]]]:
    if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3:
        return [], []
    return detect_monster_hp_bars_bgr(
        img_bgr,
        ignore_mask=ignore_mask,
        hsv=hsv,
        has_boss_bar=detect_top_boss_bar_bgr(img_bgr),
        special=special_bar(img_bgr),
        body_extent_fn=body_extent,
    )


def detect_monsters_bgr(img_bgr: np.ndarray) -> List[Tuple[int, int, float, bool]]:
    """어두운 던전/JPEG 압축 환경에서도 몬스터 빨간·주황·노란 체력바를 정밀 탐지.

    반환: (cx, cy, dist_to_center, is_high_hp) 리스트 (화면 중앙 가까운 순 정렬).
    """
    targets, _ = detect_monsters_with_boxes_bgr(img_bgr)
    return targets


def _has_panel_title(hsv: np.ndarray, x: float, y: float) -> bool:
    h, w = hsv.shape[:2]
    area = hsv[int(h*(y-0.013)):int(h*(y+0.013)), int(w*(x-0.055)):int(w*(x+0.055))]
    gold = cv2.inRange(area, (10, 35, 172), (36, 255, 255))
    return cv2.countNonZero(gold) > gold.size * 0.38


def detect_world_or_waypoint_ui_bgr(img_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> bool:
    if img_bgr is None or img_bgr.ndim != 3 or min(img_bgr.shape[:2]) < 120:
        return False
    from .panels import waypoint_layout
    if waypoint_layout(img_bgr):
        return True
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if _has_panel_title(hsv, 0.50, 0.055):
        return True
    h, w = img_bgr.shape[:2]
    center = hsv[int(h*0.12):int(h*0.68):3, int(w*0.22):int(w*0.78):3]
    if cv2.mean(cv2.inRange(center, (86, 40, 28), (116, 175, 130)))[0] < 255*0.32:
        return False
    return cv2.mean(cv2.inRange(center, (14, 80, 115), (34, 255, 255)))[0] >= 255*0.025


def detect_any_ui_panel_open_bgr(img_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> bool:
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h,w = img_bgr.shape[:2]
    if (h,w)==(576,960):
        area=cv2.cvtColor(img_bgr[270:550,260:850],cv2.COLOR_BGR2GRAY)
        _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(area,_label_features()["dialogexit"],cv2.TM_CCOEFF_NORMED))
        if score>.80 and hsv[dy+205:dy+284,dx+25:dx+185,2].mean()<60:
            return True
    menu = hsv[int(h*.205):int(h*.56),int(w*.425):int(w*.575),2]
    if min(menu.shape) >= 12:
        edges = np.diff(menu.astype(np.int16), axis=0)
        span = np.maximum((edges>12).mean(axis=1),(edges< -12).mean(axis=1))
        lines = np.flatnonzero((np.abs(edges)>12).mean(axis=1)>.65)
        lines = lines[span[lines]>.55]
        if len(lines)>=10 and (np.diff(lines)>3).sum()>=5:
            return True
    return (detect_world_or_waypoint_ui_bgr(img_bgr, hsv) or _has_panel_title(hsv, 0.18, 0.09)
            or _has_panel_title(hsv, 0.817, 0.09) or _has_panel_title(hsv, 0.32, 0.11))


def estimate_hp_mp_ratio_bgr(img_bgr: np.ndarray) -> Tuple[float, float]:
    h, w = img_bgr.shape[:2]
    hp_roi = img_bgr[int(h * 0.82):int(h * 0.97), int(w * 0.025):int(w * 0.105)]
    mp_roi = img_bgr[int(h * 0.82):int(h * 0.97), int(w * 0.895):int(w * 0.975)]
    if hp_roi.size == 0 or mp_roi.size == 0:
        return 1.0, 1.0
    hp_hsv = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
    mp_hsv = cv2.cvtColor(mp_roi, cv2.COLOR_BGR2HSV)
    hp_red = cv2.bitwise_or(
        cv2.inRange(hp_hsv, np.array([0, 110, 70]), np.array([12, 255, 255])),
        cv2.inRange(hp_hsv, np.array([168, 110, 70]), np.array([180, 255, 255])),
    )
    es_blue = cv2.inRange(hp_hsv, np.array([80, 40, 60]), np.array([130, 255, 255]))
    rh, rw = hp_red.shape[:2]
    core_red = hp_red[int(rh * 0.08):int(rh * 0.88), int(rw * 0.24):int(rw * 0.66)]
    core_es = es_blue[int(rh * 0.08):int(rh * 0.88), int(rw * 0.24):int(rw * 0.66)]
    if core_red.size > 0:
        row_valid = (core_es == 0).sum(axis=1)
        row_red = ((core_red > 0) & (core_es == 0)).sum(axis=1)
        usable = row_valid > 0
        if np.any(usable):
            row_filled = (row_red[usable] / row_valid[usable]) > 0.25
            # Life globe fills bottom-up: if bottom 30% has <8% filled rows, top red is death vignette noise -> hp=0.0
            n_rows = len(row_filled)
            bot_start = int(n_rows * 0.70)
            bottom_red_ratio = float(np.mean(row_filled[bot_start:])) if bot_start < n_rows else 0.0
            if bottom_red_ratio < 0.08:
                hp_ratio = 0.0
            else:
                hp_ratio = float(np.mean(row_filled))
        else:
            hp_ratio = 0.0
    else:
        hp_ratio = min(1.0, float(np.mean(hp_red > 0)) / 0.58)
    mp_blue = cv2.inRange(mp_hsv, np.array([95, 100, 65]), np.array([135, 255, 255]))
    return max(0.0, min(1.0, hp_ratio)), min(1.0, float(np.mean(mp_blue > 0)) / 0.58)


def estimate_background_shift_vec(
    prev_img: np.ndarray,
    cur_img: np.ndarray,
) -> Tuple[float, float, float]:
    """캐릭터 중앙과 HUD를 제외한 배경 4구역의 위상 상관 이동 벡터 (dx, dy, mag) 중앙값을 계산합니다.

    캐릭터 날개/이펙트/횃불 깜박임이 있어도 실제 배경이 움직이지 않으면 (0, 0, 0)을 반환합니다.
    """
    if prev_img is None or cur_img is None or prev_img.shape[:2] != cur_img.shape[:2]:
        return 0.0, 0.0, 0.0
    prev_g = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY) if prev_img.ndim == 3 else prev_img
    cur_g = cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY) if cur_img.ndim == 3 else cur_img
    scale = 2 if prev_g.shape[1] >= 600 else 1
    if scale > 1:
        prev_g = cv2.resize(prev_g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cur_g = cv2.resize(cur_g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = prev_g.shape[:2]
    if h < 120 or w < 160:
        return 0.0, 0.0, 0.0

    rois = (
        (int(h * 0.16), int(h * 0.42), int(w * 0.10), int(w * 0.34)),  # 좌상 배경
        (int(h * 0.52), int(h * 0.76), int(w * 0.10), int(w * 0.34)),  # 좌하 배경
        (int(h * 0.16), int(h * 0.42), int(w * 0.64), int(w * 0.84)),  # 우상 배경
        (int(h * 0.52), int(h * 0.76), int(w * 0.64), int(w * 0.88)),  # 우하 배경
    )
    dxs: List[float] = []
    dys: List[float] = []
    for y0, y1, x0, x1 in rois:
        p0 = prev_g[y0:y1, x0:x1]
        p1 = cur_g[y0:y1, x0:x1]
        if p0.size == 0 or p0.shape[0] < 24 or p0.shape[1] < 24:
            continue
        if cv2.meanStdDev(p0)[1][0, 0] < 3.0 and cv2.meanStdDev(p1)[1][0, 0] < 3.0:
            continue
        f0 = cv2.GaussianBlur(p0.astype(np.float32), (3, 3), 0)
        f1 = cv2.GaussianBlur(p1.astype(np.float32), (3, 3), 0)
        f0 -= float(np.mean(f0))
        f1 -= float(np.mean(f1))
        win = _get_hanning(f0.shape[1], f0.shape[0])
        (dx, dy), response = cv2.phaseCorrelate(f0, f1, win)
        if response >= 0.18 and math.isfinite(dx+dy):
            dxs.append(float(dx)*scale)
            dys.append(float(dy)*scale)

    if len(dxs) >= 2:
        med_dx = float(np.median(dxs))
        med_dy = float(np.median(dys))
        return med_dx, med_dy, math.hypot(med_dx, med_dy)

    track_mask = np.zeros((h, w), dtype=np.uint8)
    track_mask[int(h * 0.12):int(h * 0.76), int(w * 0.06):int(w * 0.85)] = 255
    cv2.ellipse(
        track_mask,
        (int(w * 0.50), int(h * 0.44)),
        (max(8, int(w * 0.12)), max(10, int(h * 0.15))),
        0, 0, 360, 0, -1,
    )
    pts0 = cv2.goodFeaturesToTrack(
        prev_g, maxCorners=160, qualityLevel=0.02, minDistance=8, mask=track_mask,
    )
    if pts0 is not None and len(pts0) >= 10:
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev_g, cur_g, pts0, None, winSize=(19, 19), maxLevel=4,
        )
        ok = st.ravel() == 1 if st is not None else np.zeros(len(pts0), dtype=bool)
        p0 = pts0[ok].reshape(-1, 2)
        p1 = pts1[ok].reshape(-1, 2)
        if len(p0) >= 8:
            _, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
            if inl is not None and int(np.count_nonzero(inl)) >= 6:
                shifts = p1[inl.ravel().astype(bool)] - p0[inl.ravel().astype(bool)]
                med_dx = float(np.median(shifts[:, 0])) * scale
                med_dy = float(np.median(shifts[:, 1])) * scale
                return med_dx, med_dy, math.hypot(med_dx, med_dy)

    region = np.s_[int(h*0.14):int(h*0.765), int(w*0.20):int(w*0.80)]
    a, b = prev_g[region].astype(np.float32), cur_g[region].astype(np.float32)
    a -= float(np.mean(a))
    b -= float(np.mean(b))
    (dx, dy), response = cv2.phaseCorrelate(a, b, _get_hanning(a.shape[1], a.shape[0]))
    if response >= 0.22 and math.isfinite(dx+dy):
        return dx*scale, dy*scale, math.hypot(dx, dy)*scale
    if not dxs:
        return 0.0, 0.0, 0.0
    med_dx = float(np.median(dxs))
    med_dy = float(np.median(dys))
    return med_dx, med_dy, math.hypot(med_dx, med_dy)


def estimate_background_shift_px(
    prev_img: np.ndarray,
    cur_img: np.ndarray,
) -> float:
    """캐릭터 중앙과 HUD를 제외한 배경 4구역의 위상 상관 이동량(px) 중앙값을 계산합니다."""
    _, _, mag = estimate_background_shift_vec(prev_img, cur_img)
    return mag


def _build_skill_effect_mask_bgr(img_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> np.ndarray:
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.extractChannel(img_bgr, 0)
    red = cv2.extractChannel(img_bgr, 2)
    ice = cv2.bitwise_and(cv2.inRange(blue, 145, 255), cv2.inRange(cv2.subtract(blue, red), 22, 255))
    flash = cv2.inRange(hsv, (0, 0, 212), (180, 95, 255))
    return cv2.dilate(cv2.bitwise_or(ice, flash), np.ones((7, 7), np.uint8))


def detect_spectral_boss_body_bgr(
    img_bgr: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    hsv: Optional[np.ndarray] = None,
    effects: Optional[List[Dict[str, Any]]] = None,
    hazards: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """상단 보스 체력바 활성 시 비표준 대형 보스(예: 뿌리준설자)의 유령 발광 오라+어두운 대형 실루엣 본체를 로컬 탐지."""
    if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3:
        return None
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return None
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    valid = np.zeros((h, w), dtype=np.uint8)
    valid[int(h * 0.14):int(h * 0.75), int(w * 0.04):int(w * 0.92)] = 255
    valid[:int(h * 0.50), :int(w * 0.08)] = 0
    valid[:int(h * 0.35), int(w * 0.80):] = 0
    cv2.circle(valid, (int(w * 0.50), int(h * 0.47)), int(min(w, h) * 0.075), 0, -1)
    if ignore_mask is not None and ignore_mask.shape[:2] == (h, w):
        valid[ignore_mask > 0] = 0
    for rect in list(effects or ()) + list(hazards or ()):
        rx0 = max(0, int(rect.get("x", 0)) - 4)
        ry0 = max(0, int(rect.get("y", 0)) - 4)
        rx1 = min(w, int(rect.get("x", 0)) + int(rect.get("w", 0)) + 4)
        ry1 = min(h, int(rect.get("y", 0)) + int(rect.get("h", 0)) + 4)
        if rx1 > rx0 and ry1 > ry0:
            valid[ry0:ry1, rx0:rx1] = 0

    g_mask = cv2.bitwise_and(cv2.inRange(hsv, (50, 82, 85), (92, 255, 255)), valid)
    if not np.any(g_mask):
        return None

    k = max(15, int(round(w * 0.026)) | 1)
    grouped = cv2.dilate(g_mask, np.ones((k, k), np.uint8))
    num, lbl, stats_cc, _ = cv2.connectedComponentsWithStats(grouped)
    min_raw = max(32, int(w * h * 0.000058))
    rx = max(24, int(w * 0.048))
    ry_up = max(24, int(h * 0.075))
    ry_dn = max(36, int(h * 0.125))
    box_w = max(48, int(round(w * 0.072)))
    box_h = max(68, int(round(h * 0.17)))

    best: Optional[Tuple[float, Dict[str, Any]]] = None
    for i in range(1, num):
        x, y, bw, bh, _ = [int(v) for v in stats_cc[i]]
        comp_mask = (lbl[y:y + bh, x:x + bw] == i) & (g_mask[y:y + bh, x:x + bw] > 0)
        raw_cnt = int(np.count_nonzero(comp_mask))
        if raw_cnt < min_raw:
            continue
        ys_c, xs_c = np.nonzero(comp_mask)
        gw = int(xs_c.max()) - int(xs_c.min()) + 1
        gh = int(ys_c.max()) - int(ys_c.min()) + 1
        glow_fill = float(raw_cnt) / float(max(1, gw * gh))
        sub_hsv = hsv[y:y + bh, x:x + bw][comp_mask]
        med_v = float(np.median(sub_hsv[:, 2]))
        bright_ratio = float(np.mean(sub_hsv[:, 2] >= 180))
        if (
            raw_cnt >= 140
            and gw <= w * 0.06
            and gh <= h * 0.10
            and bright_ratio >= 0.12
            and glow_fill >= 0.22
        ):
            continue

        cx = x + int(round(float(np.mean(xs_c))))
        cy = y + int(round(float(np.mean(ys_c))))
        bx0, by0 = max(0, cx - rx), max(0, cy - ry_up)
        bx1, by1 = min(w, cx + rx), min(h, cy + ry_dn)
        body_gray = gray[by0:by1, bx0:bx1]
        if body_gray.size == 0:
            continue
        dark55 = float(np.mean(body_gray < 55))
        dark38 = float(np.mean(body_gray < 38))
        if dark55 < 0.40 or dark38 < 0.18:
            continue

        aim_x = cx
        aim_y = min(h - 10, cy + int(round(h * 0.032)))
        if _is_in_hud_mask(aim_x / float(w), aim_y / float(h)):
            continue
        score = float(raw_cnt) * (0.5 + dark55)
        cand = {
            "x": max(0, min(w - box_w, aim_x - box_w // 2)),
            "y": max(0, min(h - box_h, aim_y - box_h // 2)),
            "w": box_w,
            "h": box_h,
            "kind": "motion",
            "aimX": aim_x,
            "aimY": aim_y,
            "flowMag": 0.0,
            "blobArea": max(180, raw_cnt * 2),
            "largeBody": True,
            "spectralBoss": True,
        }
        if best is None or score > best[0]:
            best = (score, cand)
    return best[1] if best else None


def detect_moving_monsters_with_boxes_bgr(
    prev_img: Optional[np.ndarray],
    cur_img: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    bg_shift: Optional[float] = None,
    boss_active: Optional[bool] = None,
    max_shift: Optional[float] = None,
    micro_out: Optional[List[Dict[str, Any]]] = None,
    multi_detector: Optional[MultiFrameMotionDetector] = None,
    hint_shift: Optional[Tuple[float, float]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[int, int, float, bool]], List[Dict[str, Any]]]:
    """배경 카메라 이동을 상쇄한 잔여 광학 흐름(t-1 + 다중 프레임 t-3/t-5)으로 살아 움직이는 풀피·저속 몬스터를 탐지."""
    if prev_img is None or cur_img is None or prev_img.shape[:2] != cur_img.shape[:2]:
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update({"alignOk": False, "alignReason": "missing_or_mismatch"})
        return [], []
    h, w = cur_img.shape[:2]
    if h < 120 or w < 160:
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update({"alignOk": False, "alignReason": "too_small"})
        return [], []

    if boss_active is None:
        sb = special_bar(cur_img)
        boss_active = bool(detect_top_boss_bar_bgr(cur_img) or (sb and sb[0] in ("boss", "rare")))
    eff_max_shift = float(max_shift) if max_shift is not None else (88.0 if boss_active else 84.0)
    if bg_shift is None:
        hdx, hdy, mag = estimate_background_shift_vec(prev_img, cur_img)
        if hint_shift is None:
            hint_shift = (hdx, hdy)
    else:
        mag = bg_shift
    if mag >= eff_max_shift:
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update({"alignOk": False, "alignReason": "max_shift_exceeded", "camMagPx": round(float(mag), 2)})
        return [], []

    flow_diag: Dict[str, Any] = {}
    if mag < 1.0 and w >= 900:
        base_thr = 0.95 if (boss_active and micro_out is not None) else 1.1
        flow_boxes = detect_monsters_residual_flow_bgr(prev_img, cur_img, ignore_mask=ignore_mask,
                                                       base_mag_threshold=base_thr, boss_active=bool(boss_active),
                                                       hint_shift=hint_shift, diagnostics=flow_diag)
        if boss_active and micro_out is not None:
            for p in flow_boxes:
                if p.get("flowMag", 0.0) >= 0.95 and (p.get("blobArea") or 0) >= 18:
                    mx = int(p.get("aimX", int(p["x"]) + int(p["w"]) // 2))
                    my = int(p.get("aimY", int(p["y"]) + int(p["h"]) // 2))
                    if not _is_in_hud_mask(mx / float(w), my / float(h)):
                        micro_out.append(dict(p))
        flow_boxes = [p for p in flow_boxes if p["flowMag"] >= 1.6 or p.get("largeBody") or (
            p["coherence"] >= 0.96 and (w*.5-p["aimX"])*p["flowX"] + (h*.47-p["aimY"])*p["flowY"] > 0)]
    elif mag >= 2.5:
        flow_boxes = detect_monsters_residual_flow_bgr(prev_img, cur_img, ignore_mask=ignore_mask,
                                                       base_mag_threshold=1.60 if boss_active else 1.75,
                                                       min_coherence=0.72,
                                                       boss_active=bool(boss_active),
                                                       hint_shift=hint_shift, diagnostics=flow_diag)
    else:
        base_thr = 0.95 if (boss_active and micro_out is not None) else 1.60
        flow_boxes = detect_monsters_residual_flow_bgr(prev_img, cur_img, ignore_mask=ignore_mask,
                                                       base_mag_threshold=base_thr,
                                                       boss_active=bool(boss_active),
                                                       hint_shift=hint_shift, diagnostics=flow_diag)
        if boss_active and micro_out is not None:
            for p in flow_boxes:
                if p.get("flowMag", 0.0) >= 0.95 and (p.get("blobArea") or 0) >= 18:
                    mx = int(p.get("aimX", int(p["x"]) + int(p["w"]) // 2))
                    my = int(p.get("aimY", int(p["y"]) + int(p["h"]) // 2))
                    if not _is_in_hud_mask(mx / float(w), my / float(h)):
                        micro_out.append(dict(p))
            flow_boxes = [p for p in flow_boxes if p["flowMag"] >= 1.60 or p.get("largeBody")]
    if multi_detector is not None:
        mf_diag: Dict[str, Any] = {}
        flow_boxes = multi_detector.update_and_detect(
            cur_img,
            prev_bgr=prev_img,
            ignore_mask=ignore_mask,
            boss_active=bool(boss_active),
            primary_boxes=flow_boxes,
            hint_shift=hint_shift,
            diagnostics=mf_diag,
        )
        if flow_diag:
            mf_diag.setdefault("alignOk", flow_diag.get("alignOk", True))
            mf_diag.setdefault("alignReason", flow_diag.get("alignReason", "ok"))
            mf_diag["singleAlign"] = flow_diag
        flow_diag = mf_diag
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(flow_diag)
    cx, cy = w * 0.50, h * 0.47
    targets: List[Tuple[int, int, float, bool]] = []
    out_boxes: List[Dict[str, Any]] = []
    for b in flow_boxes:
        mx = int(b.get("aimX", int(b["x"]) + int(b["w"]) // 2))
        my = int(b.get("aimY", int(b["y"]) + int(b["h"]) // 2))
        nx, ny = mx / float(w), my / float(h)
        if _is_in_hud_mask(nx, ny):
            continue
        dist = math.hypot(mx - cx, my - cy)
        targets.append((mx, my, dist, False))
        out_boxes.append(dict(b))
    return targets, out_boxes


def _motion_overlaps_hp_body(
    m_box: Dict[str, Any],
    hp_boxes: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """모션 박스가 실제 체력바 몬스터의 예상 몸통 영역과 겹치면 해당 hp_bar 박스를 반환하고, 별개 몸체면 None을 반환합니다."""
    mx0 = int(m_box.get("x", 0))
    my0 = int(m_box.get("y", 0))
    mw = max(1, int(m_box.get("w", 1)))
    mh = max(1, int(m_box.get("h", 1)))
    mx1, my1 = mx0 + mw, my0 + mh
    max_x = float(m_box.get("aimX", mx0 + mw * 0.5))
    max_y = float(m_box.get("aimY", my0 + mh * 0.5))
    mvx = float(m_box.get("flowX", 0.0))
    mvy = float(m_box.get("flowY", 0.0))

    for hb in hp_boxes:
        hx0 = int(hb.get("x", 0))
        hy0 = int(hb.get("y", 0))
        hw = max(1, int(hb.get("w", 1)))
        hh = max(1, int(hb.get("h", 1)))
        hx1, hy1 = hx0 + hw, hy0 + hh
        ix0, iy0 = max(mx0, hx0), max(my0, hy0)
        ix1, iy1 = min(mx1, hx1), min(my1, hy1)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            min_area = float(min(mw * mh, hw * hh))
            if inter / max(1.0, min_area) >= 0.35:
                return hb
        hax = float(hb.get("aimX", hx0 + hw * 0.5))
        hay = float(hb.get("aimY", hy0 + hh * 0.5))
        if abs(max_x - hax) <= max(14.0, hw * 0.40) and (hy0 - 8) <= max_y <= (hy1 + 6):
            # 반대 방향으로 뚜렷이 이동 중인 인접 별개 적은 병합하지 않음
            if math.hypot(mvx, mvy) >= 2.0 and (max_x - hax) * mvx + (max_y - hay) * mvy > 0:
                continue
            return hb
    return None


def detect_moving_monsters_bgr(
    prev_img: Optional[np.ndarray],
    cur_img: np.ndarray,
) -> List[Tuple[int, int, float, bool]]:
    """배경 카메라 스크롤을 상쇄한 뒤 독립적으로 움직이는 풀피 몬스터(체력바 없음)를 탐지.

    플레이어 자신의 얼음 스킬/폭발 이펙트(밝은 파랑·하얀 섬광)는 제외합니다.
    반환: (mx, my, dist_to_center, False) 리스트 (화면 중앙 가까운 순 정렬).
    """
    targets, _ = detect_moving_monsters_with_boxes_bgr(prev_img, cur_img)
    return targets


def select_combat_targets(
    prev_img: Optional[np.ndarray],
    cur_img: np.ndarray,
    allow_motion: bool = True,
) -> Tuple[List[Tuple[int, int, float, bool]], str]:
    """전투 타깃 우선순위 선택: ① 체력바가 뜬 몬스터 -> ② (허용 시) 움직임으로 감지된 풀피 몬스터."""
    hp_targets = detect_monsters_bgr(cur_img)
    if hp_targets:
        return hp_targets, "hp_bar"
    if allow_motion:
        motion_targets = detect_moving_monsters_bgr(prev_img, cur_img)
        if motion_targets:
            return motion_targets, "motion"
    return [], "none"


def update_motion_combat_guard(
    target_source: str,
    now: float,
    motion_shots_no_hp: int,
    motion_cooldown_until: float,
    max_motion_shots: int = 2,
    cooldown_range: Tuple[float, float] = (2.5, 4.0),
) -> Tuple[int, float, bool]:
    """체력바 없는 모션 사격이 연속 max_motion_shots회 초과 시 가짜 전투를 즉시 중단하고 MOVE로 전환.

    반환: (새 motion_shots_no_hp, 새 motion_cooldown_until, should_abort_to_move)
    """
    if target_source == "hp_bar":
        return 0, motion_cooldown_until, False
    if target_source != "motion":
        return 0, motion_cooldown_until, False
    if motion_shots_no_hp >= max_motion_shots:
        cd = random.uniform(cooldown_range[0], cooldown_range[1])
        return 0, max(motion_cooldown_until, now + cd), True
    return motion_shots_no_hp + 1, motion_cooldown_until, False


_LAST_CURSOR_XY: Optional[Tuple[int, int]] = None


def smooth_move_cursor(
    worker_fn: Any,
    tx: int,
    ty: int,
    start_xy: Optional[Tuple[int, int]] = None,
    settle_fn: Any = time.sleep,
    native: bool = False,
    combat: bool = False,
    duration_override: Optional[int] = None,
) -> Tuple[int, int] | Dict[str, Any]:
    global _LAST_CURSOR_XY
    if native:
        ref_xy = start_xy if start_xy is not None else _LAST_CURSOR_XY
        cursor_dist = math.hypot(int(tx) - ref_xy[0], int(ty) - ref_xy[1]) if ref_xy is not None else 180.0
        dist_bonus_ms = min(38, int(max(0.0, cursor_dist - 80.0) / 30.0))
        if duration_override is not None:
            duration = min(125, int(duration_override) + int(dist_bonus_ms * 0.75))
        else:
            base_dur = random.randint(22, 36) if combat else random.randint(44, 68)
            duration = min(30, base_dur + dist_bonus_ms) if combat else min(125, base_dur + dist_bonus_ms)
        result = worker_fn("mouse_curve", {"x":int(tx),"y":int(ty),"duration":duration})
        if not result.get("ok") or result.get("emergencyStopped"):
            _LAST_CURSOR_XY = None
            return result
        _LAST_CURSOR_XY = int(tx),int(ty)
        return _LAST_CURSOR_XY
    if start_xy is None:
        start_xy = _LAST_CURSOR_XY
    if start_xy is None:
        status = worker_fn("status", {})
        if not status.get("ok") or status.get("emergencyStopped"):
            return status
        if "mouseX" not in status or "mouseY" not in status:
            return {"ok": False, "error": "NO_CURSOR_POSITION"}
        start_xy = int(status["mouseX"]), int(status["mouseY"])
    sx, sy = start_xy
    tx, ty = int(tx), int(ty)
    dist = math.hypot(tx - sx, ty - sy)
    if dist <= 25:
        steps = 1 if dist <= 8 else 2
        total_sec = random.uniform(0.006, 0.013) if combat else random.uniform(0.012, 0.026)
        bend = 0.0
    else:
        if combat:
            steps = max(3, min(6, int(round(3.0 + dist / 220.0))))
            total_sec = random.uniform(0.025, 0.058)
        else:
            steps = max(5, min(11, int(round(5.0 + dist / 140.0)) + random.randint(-1, 1)))
            total_sec = random.uniform(0.055, 0.125)
        bend = min(90.0, dist * random.uniform(0.07, 0.17)) * random.choice((-1, 1))
    cx = 0.5 * (sx + tx) - (ty - sy) * bend / max(1.0, dist)
    cy = 0.5 * (sy + ty) + (tx - sx) * bend / max(1.0, dist)
    for i in range(1, steps + 1):
        t = i / steps
        u = t * t * (3 - 2 * t)
        px = round((1 - u)**2 * sx + 2 * (1 - u) * u * cx + u**2 * tx)
        py = round((1 - u)**2 * sy + 2 * (1 - u) * u * cy + u**2 * ty)
        sent = time.perf_counter()
        result = worker_fn("mouse_move", {"x": px, "y": py})
        if not result.get("ok") or result.get("emergencyStopped"):
            _LAST_CURSOR_XY = None
            return result
        _LAST_CURSOR_XY = px, py
        if i < steps:
            remaining = total_sec / steps * random.uniform(0.70, 1.30) - (time.perf_counter()-sent)
            if remaining > 0:
                settle_fn(remaining)
    return tx, ty


def smooth_click(
    worker_fn: Any,
    tx: int,
    ty: int,
    button: str = "left",
    hold_ms: Optional[int] = None,
    settle_fn: Any = time.sleep,
    native: bool = False,
    combat: bool = False,
) -> Dict[str, Any]:
    """연속 곡선 마우스 이동 후 자연스럽게 클릭 실행."""
    moved = smooth_move_cursor(worker_fn, tx, ty, settle_fn=settle_fn, native=native, combat=combat)
    if isinstance(moved, dict):
        return moved
    fx, fy = moved
    if not combat:
        settle_fn(0.025)
    actual_hold = int(hold_ms) if hold_ms is not None else (random.randint(12, 26) if combat else 45)
    return worker_fn("click", {"x": fx, "y": fy, "button": button, "holdMs": actual_hold})


def aim_and_fire_target(
    worker_fn: Any,
    sx: int,
    sy: int,
    action: str = "rmb",
    jitter_px: int = 4,
    settle_fn: Any = time.sleep,
    hold_ms: int = 0,
    native: bool = False,
    combat: bool = True,
) -> Dict[str, Any]:
    if action != "rmb" and not valid_key(action):
        return {"ok": False, "error": "UNSUPPORTED_ATTACK"}
    ax = int(sx) + (random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0)
    ay = int(sy) + (random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0)
    moved = smooth_move_cursor(worker_fn, ax, ay, settle_fn=settle_fn, native=native, combat=combat)
    if isinstance(moved, dict):
        return moved
    if not (combat and native):
        settle_fn(human_delay(0.010, 0.024, mean_ratio=0.42) if combat else human_delay(0.025, 0.055, mean_ratio=0.45))
    if action == "rmb" or action in MOUSE:
        button = "right" if action == "rmb" else MOUSE[action]
        default_hold = random.randint(12, 26) if combat else random.randint(16, 34)
        return worker_fn("click", {"x": ax, "y": ay, "button": button, "holdMs": hold_ms or default_hold})
    return worker_fn("press_key", {"keys": action, "holdMs": hold_ms})


def block_stuck_direction(
    blocked_until: Dict[int, float],
    dir_idx: int,
    now: float,
    min_sec: float = 15.0,
    max_sec: float = 25.0,
) -> List[int]:
    """막힌 방향과 인접 ±45° 방향(총 3방향)을 15~25초(랜덤) 동안 차단합니다."""
    blocked_dirs = [(dir_idx - 1) % 8, dir_idx % 8, (dir_idx + 1) % 8]
    for d in blocked_dirs:
        dur = random.uniform(min_sec, max_sec)
        blocked_until[d] = max(blocked_until.get(d, 0.0), now + dur)
    return blocked_dirs


def _nearest_explore_dir_idx(vx: float, vy: float, fallback_idx: int = 0) -> int:
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return fallback_idx
    ux, uy = vx / norm, vy / norm
    best_i = fallback_idx
    best_dot = -1e9
    for idx, (ex, ey) in enumerate(EXPLORE_DIRS):
        en = math.hypot(ex, ey)
        dot = (ux * ex + uy * ey) / max(1e-6, en)
        if dot > best_dot:
            best_dot = dot
            best_i = idx
    return best_i


def _fallback_open_direction_from_map_bgr(
    img_bgr: np.ndarray,
    current_dir_idx: int,
    blocked_until: Dict[int, float],
    now: float,
    prefer_escape: bool = False,
) -> Tuple[int, str]:
    """8방향 직선 광선 기반 폴백 통로 탐색 (BFS 도달 불가 시 사용)."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_ch = hsv[:, :, 2]
    b_ch = img_bgr[:, :, 0].astype(np.int16)
    g_ch = img_bgr[:, :, 1].astype(np.int16)
    r_ch = img_bgr[:, :, 2].astype(np.int16)

    blue_wall = cv2.inRange(hsv, np.array([90, 60, 100]), np.array([132, 255, 255]))
    lav_raw = cv2.inRange(hsv, np.array([108, 26, 80]), np.array([142, 110, 240]))
    lav_tint = ((b_ch > g_ch + 6) & (b_ch >= r_ch - 12)).astype(np.uint8) * 255
    wall_mask = cv2.bitwise_or(blue_wall, cv2.bitwise_and(lav_raw, lav_tint))

    cx, cy = w * 0.50, h * 0.47
    max_r = min(w, h) * 0.30
    opp_idx = (current_dir_idx + 4) % len(EXPLORE_DIRS)

    best_idx = current_dir_idx
    best_score = -1e9
    for idx, (vx, vy) in enumerate(EXPLORE_DIRS):
        if blocked_until.get(idx, 0.0) > now:
            continue
        clearance = 1.0
        void_steps = 0
        outer_wall_hits = 0
        outer_steps = 0
        for step_i in range(2, 11):
            frac = step_i / 10.0
            px = int(max(4, min(w - 5, cx + vx * max_r * frac)))
            py = int(max(4, min(h - 5, cy + vy * max_r * frac)))
            w_patch = wall_mask[max(0, py - 3):min(h, py + 4), max(0, px - 3):min(w, px + 4)]
            if w_patch.size > 0:
                w_ratio = float(np.mean(w_patch > 0))
                if frac >= 0.60:
                    outer_steps += 1
                    if w_ratio > 0.04:
                        outer_wall_hits += 1
                if w_ratio > 0.14:
                    clearance = frac * 0.72
                    break
            v_patch = v_ch[max(0, py - 6):min(h, py + 7), max(0, px - 6):min(w, px + 7)]
            if v_patch.size > 0 and float(np.mean(v_patch)) < 28.0 and float(np.std(v_patch)) < 13.0:
                void_steps += 1
                if void_steps >= 2:
                    clearance = min(clearance, frac * 0.42)
                    break
            else:
                void_steps = 0
        score = clearance
        if clearance >= 0.90 and outer_steps > 0 and outer_wall_hits == 0:
            score += 0.25
        if not prefer_escape:
            if idx == current_dir_idx:
                score += 0.30
            elif idx in ((current_dir_idx - 1) % 8, (current_dir_idx + 1) % 8):
                score += 0.12
            if idx == opp_idx:
                score -= 0.75
            elif idx in ((opp_idx - 1) % 8, (opp_idx + 1) % 8):
                score -= 0.22
        elif idx == opp_idx:
            score -= 0.18
        score += random.uniform(-0.03, 0.03)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_score < -1e8:
        best_idx = min(range(len(EXPLORE_DIRS)), key=lambda i: blocked_until.get(i, 0.0))
    return best_idx, DIR_NAMES[best_idx]


def detect_zone_portal_exits_bgr(img_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
    """Tab 전체맵의 진한 주황색 구역 출입구(다른 맵 이동 문/화살표) 중심 좌표를 추출합니다."""
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 100 or w < 150:
        return []

    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (8, 185, 170), (20, 255, 255))

    mask[:int(h * 0.08), :] = 0
    mask[int(h * 0.80):, :] = 0
    mask[int(h * 0.12):int(h * 0.50), :int(w * 0.18)] = 0
    mask[:int(h * 0.45), int(w * 0.78):] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(14.0, w * h * 0.000035)
    max_area = max(240.0, w * h * 0.00075)
    max_bw = max(20, int(w * 0.030))
    max_bh = max(24, int(h * 0.045))

    exits: List[Tuple[int, int]] = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > max_bw or bh > max_bh:
            continue
        aspect = bw / float(max(1, bh))
        if aspect < 0.35 or aspect > 1.30:
            continue
        if (area / float(max(1, bw * bh))) < 0.35:
            continue
        # Reject diffuse warm lanterns / glowing floor tiles: surrounding ring should not also be warm orange-yellow glow
        pad = max(6, min(14, max(bw, bh)))
        ry0, ry1 = max(0, y - pad), min(h, y + bh + pad)
        rx0, rx1 = max(0, x - pad), min(w, x + bw + pad)
        ring = hsv[ry0:ry1, rx0:rx1]
        if ring.size > 0:
            warm_halo = cv2.inRange(ring, (5, 90, 120), (30, 255, 255))
            halo_ratio = (float(cv2.countNonZero(warm_halo)) - area) / max(1.0, float(ring.shape[0] * ring.shape[1]) - area)
            if halo_ratio > 0.32:
                continue
        if not _is_in_hud_mask((x+bw//2)/w, (y+bh//2)/h):
            exits.append((int(x + bw // 2), int(y + bh // 2)))
    return exits


def avoid_zone_portal_exits_xy(
    mx: int,
    my: int,
    zone_exits: List[Tuple[int, int]],
    w: int,
    h: int,
    min_dist_ratio: float = 0.18,
    sector_deg: float = 38.0,
    sector_trigger_ratio: float = 0.30,
) -> Tuple[int, int]:
    """비목적지 주황 출입구/3D 아치 문 반경(>=18% 화면폭) + 인접 ±38° 부채꼴 방향 진입을 차단합니다."""
    if not zone_exits or w <= 0 or h <= 0:
        return mx, my

    cx, cy = w * 0.50, h * 0.47
    min_d = max(32.0, float(w) * float(min_dist_ratio))
    trig_d = max(min_d, float(w) * float(sector_trigger_ratio))
    cos_thr = math.cos(math.radians(float(sector_deg)))

    near_exits = [exy for exy in zone_exits if math.hypot(exy[0] - cx, exy[1] - cy) <= trig_d]

    def _in_sector(px: float, py: float) -> bool:
        if not near_exits:
            return False
        pvx, pvy = float(px - cx), float(py - cy)
        pn = math.hypot(pvx, pvy)
        if pn < 1e-3:
            return False
        for ex, ey in near_exits:
            evx, evy = float(ex - cx), float(ey - cy)
            en = math.hypot(evx, evy)
            if en < 1e-3:
                continue
            if ((pvx / pn) * (evx / en) + (pvy / pn) * (evy / en)) >= cos_thr:
                return True
        return False

    def _is_safe(px: float, py: float) -> bool:
        if any(math.hypot(px - exy[0], py - exy[1]) < min_d for exy in zone_exits):
            return False
        return not _in_sector(px, py)

    if _is_safe(mx, my):
        return mx, my

    x_lo, x_hi = int(w * 0.11), int(w * 0.89)
    y_lo, y_hi = int(h * 0.14), int(h * 0.76)

    def _clamp(px: float, py: float) -> Tuple[int, int]:
        return int(max(x_lo, min(x_hi, round(px)))), int(max(y_lo, min(y_hi, round(py))))

    def _min_exit_dist(px: int, py: int) -> float:
        return min(math.hypot(px - exy[0], py - exy[1]) for exy in zone_exits)

    nearest = min(zone_exits, key=lambda exy: math.hypot(mx - exy[0], my - exy[1]))
    ux = float(mx - nearest[0])
    uy = float(my - nearest[1])
    un = math.hypot(ux, uy)
    if un < 1e-3:
        ux, uy = float(cx - nearest[0]), float(cy - nearest[1])
        un = max(1e-3, math.hypot(ux, uy))
    push_pt = _clamp(nearest[0] + (ux / un) * (min_d + 14.0), nearest[1] + (uy / un) * (min_d + 14.0))

    rvx, rvy = float(mx - cx), float(my - cy)
    rn = math.hypot(rvx, rvy)
    if rn < max(20.0, w * 0.15):
        scale = max(w * 0.28, min_d + 10.0) / max(1e-3, rn)
        rvx, rvy = (rvx * scale if rn >= 1e-3 else w * 0.28), (rvy * scale if rn >= 1e-3 else 0.0)

    candidates = [push_pt]
    for deg in (45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0):
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        candidates.append(_clamp(cx + rvx * ca - rvy * sa, cy + rvx * sa + rvy * ca))

    valid = [pt for pt in candidates if _is_safe(pt[0], pt[1])]
    if valid:
        return min(valid, key=lambda pt: math.hypot(pt[0] - mx, pt[1] - my))
    sector_safe = [pt for pt in candidates if not _in_sector(pt[0], pt[1])]
    pool = sector_safe or candidates
    return max(pool, key=lambda pt: _min_exit_dist(pt[0], pt[1]))


def detect_waypoints_and_checkpoints_bgr(
    img_bgr: np.ndarray,
    extra_avoid_boxes: Optional[List[Dict[str, Any]]] = None,
    hsv: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """거점(웨이포인트) 푸른색 발광 문양과 OCR '거점'/'검문소'/'체크포인트'/타맵 라벨 박스를 통합 검출합니다."""
    boxes: List[Dict[str, Any]] = []
    if img_bgr is not None and img_bgr.ndim == 3:
        h, w = img_bgr.shape[:2]
        if h >= 120 and w >= 160:
            if hsv is None:
                hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (88, 105, 165), (116, 255, 255))

            mask[:int(h * 0.08), :] = 0
            mask[int(h * 0.80):, :] = 0
            mask[int(h * 0.12):int(h * 0.50), :int(w * 0.18)] = 0
            mask[:int(h * 0.45), int(w * 0.78):] = 0

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = max(36.0, w * h * 0.00014)
            max_area = int(w * h * 0.03)
            for c in cnts:
                area = float(cv2.contourArea(c))
                if area < min_area or area > max_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if min(bw, bh) <= 3 or area / (bw * bh) < 0.25:
                    continue
                y_bot = min(h - 10, y + bh + max(24, int(h * 0.09)))
                cx = int(x + bw // 2)
                cy = int(min(h - 10, y + bh + max(10, int(h * 0.04))))
                boxes.append({
                    "x": int(x),
                    "y": int(y),
                    "w": int(bw),
                    "h": int(max(bh, y_bot - y)),
                    "cx": cx,
                    "cy": cy,
                    "label": "waypoint_glow",
                })

    if extra_avoid_boxes:
        for eb in extra_avoid_boxes:
            if not isinstance(eb, dict):
                continue
            bx = int(eb.get("x", 0))
            by = int(eb.get("y", 0))
            bw = max(12, int(eb.get("w", 24)))
            bh = max(10, int(eb.get("h", 14)))
            boxes.append({
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "cx": int(eb.get("cx", bx + bw // 2)),
                "cy": int(eb.get("cy", by + bh // 2)),
                "label": str(eb.get("label") or "avoid"),
            })
    return boxes


def is_point_near_waypoint(
    px: int,
    py: int,
    wp_boxes: List[Dict[str, Any]],
    w: int,
    min_dist_ratio: float = 0.075,
    pad_px: int = 25,
) -> bool:
    """좌표 (px, py)가 거점/회피 라벨 반경 또는 ±pad_px 사각형 안이면 True 반환."""
    if not wp_boxes or w <= 0:
        return False
    min_d = max(30.0, float(w) * float(min_dist_ratio))
    for b in wp_boxes:
        if (b["x"] - pad_px) <= px <= (b["x"] + b["w"] + pad_px) and (b["y"] - pad_px) <= py <= (b["y"] + b["h"] + pad_px):
            return True
        if math.hypot(px - b["cx"], py - b["cy"]) < min_d:
            return True
    return False


def avoid_waypoint_boxes_xy(
    mx: int,
    my: int,
    wp_boxes: List[Dict[str, Any]],
    w: int,
    h: int,
    min_dist_ratio: float = 0.075,
    pad_px: int = 25,
) -> Tuple[int, int]:
    """클릭 좌표 (mx, my)가 거점 반경·라벨 박스 안에 들어가면 안전 방향으로 밀어냅니다."""
    if not wp_boxes or w <= 0 or h <= 0:
        return mx, my
    if not is_point_near_waypoint(mx, my, wp_boxes, w, min_dist_ratio=min_dist_ratio, pad_px=pad_px):
        return mx, my

    min_d = max(30.0, float(w) * float(min_dist_ratio))
    cx, cy = w * 0.50, h * 0.47
    x_lo, x_hi = int(w * 0.11), int(w * 0.89)
    y_lo, y_hi = int(h * 0.14), int(h * 0.76)

    def _clamp(px: float, py: float) -> Tuple[int, int]:
        return int(max(x_lo, min(x_hi, round(px)))), int(max(y_lo, min(y_hi, round(py))))

    nearest = min(wp_boxes, key=lambda b: math.hypot(mx - b["cx"], my - b["cy"]))
    ux = float(mx - nearest["cx"])
    uy = float(my - nearest["cy"])
    un = math.hypot(ux, uy)
    if un < 1e-3:
        ux, uy = float(cx - nearest["cx"]), float(cy - nearest["cy"])
        un = max(1e-3, math.hypot(ux, uy))
    push_r = max(min_d + 12.0, max(nearest["w"], nearest["h"]) * 0.5 + pad_px + 12.0)
    candidates = [_clamp(nearest["cx"] + (ux / un) * push_r, nearest["cy"] + (uy / un) * push_r)]

    rvx, rvy = float(mx - cx), float(my - cy)
    for deg in (55.0, -55.0, 110.0, -110.0, 180.0):
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        candidates.append(_clamp(cx + rvx * ca - rvy * sa, cy + rvx * sa + rvy * ca))

    safe = [pt for pt in candidates if not is_point_near_waypoint(pt[0], pt[1], wp_boxes, w, min_dist_ratio=min_dist_ratio, pad_px=pad_px)]
    if safe:
        return min(safe, key=lambda pt: math.hypot(pt[0] - mx, pt[1] - my))
    return max(candidates, key=lambda pt: min(math.hypot(pt[0] - b["cx"], pt[1] - b["cy"]) for b in wp_boxes))


def adjust_aim_avoiding_waypoints(
    box: Dict[str, Any],
    aim_xy: Tuple[int, int],
    wp_boxes: List[Dict[str, Any]],
    w: int,
    h: int,
    min_dist_ratio: float = 0.075,
    pad_px: int = 25,
) -> Optional[Tuple[int, int]]:
    """공격 조준점이 거점 위면 몬스터 박스 내 안전 부위로 옮기고, 안전 지점이 없으면 None(클릭 보류) 반환."""
    tx, ty = int(aim_xy[0]), int(aim_xy[1])
    if not wp_boxes or not is_point_near_waypoint(tx, ty, wp_boxes, w, min_dist_ratio=min_dist_ratio, pad_px=pad_px):
        return tx, ty

    bx = int(box.get("x", 0))
    by = int(box.get("y", 0))
    bw = max(6, int(box.get("w", 24)))
    bh = max(6, int(box.get("h", 24)))
    safe_pts: List[Tuple[int, int]] = []
    for fy in (0.23, 0.50, 0.77):
        for fx in (0.23, 0.50, 0.77):
            px = max(bx + 1, min(bx + bw - 1, int(round(bx + bw * fx))))
            py = max(by + 1, min(by + bh - 1, int(round(by + bh * fy))))
            if not is_point_near_waypoint(px, py, wp_boxes, w, min_dist_ratio=min_dist_ratio, pad_px=pad_px):
                safe_pts.append((px, py))
    if not safe_pts:
        return None
    return min(safe_pts, key=lambda pt: math.hypot(pt[0] - tx, pt[1] - ty))


def apply_waypoint_ignore_mask(
    ignore_mask: Optional[np.ndarray],
    wp_boxes: List[Dict[str, Any]],
    h: int,
    w: int,
    min_dist_ratio: float = 0.075,
    pad_px: int = 25,
    origin: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """거점 발광 영역을 몬스터/위험 탐지 제외 마스크에 덮어써 오탐을 원천 차단합니다."""
    if not wp_boxes or h <= 0 or w <= 0:
        return ignore_mask
    out = ignore_mask.copy() if ignore_mask is not None and ignore_mask.shape[:2] == (h, w) else np.zeros((h, w), dtype=np.uint8)
    r_px = max(30, math.ceil(w * min_dist_ratio))
    for b in wp_boxes:
        x0 = max(0, int(b["x"]) - pad_px)
        y0 = max(0, int(b["y"]) - pad_px)
        x1 = min(w - 1, int(b["x"]) + int(b["w"]) + pad_px)
        y1 = min(h - 1, int(b["y"]) + int(b["h"]) + pad_px)
        center = int(b["cx"]), int(b["cy"])
        radius = r_px
        if origin is not None:
            px, py = origin
            radius = min(radius, max(1, int(math.dist(origin, center))-4))
            if x0 <= px <= x1 and y0 <= py <= y1:
                if px > b["x"] + b["w"]:
                    x1 = px-1
                elif px < b["x"]:
                    x0 = px+1
                if py <= center[1] + (round(h*.08) if "체크포인트" in b.get("label", "") else 0):
                    y0 = py+1
                else:
                    y1 = py-1
        if x0<=x1 and y0<=y1:
            cv2.rectangle(out, (x0, y0), (x1, y1), 255, -1)
        cv2.circle(out, center, radius, 255, -1)
    return out


@dataclass
class InteractionZones:
    waypoints: List[Dict[str, Any]]
    exits: List[Tuple[int, int]]
    goals: List[Tuple[int, int, str]]
    waypoint_mask: np.ndarray
    forbidden: np.ndarray
    transit_blocked: np.ndarray
    forest_checkpoint: Optional[Tuple[int,int]] = None
    attack_mask: Optional[np.ndarray] = None


def build_interaction_zones_bgr(
    img: np.ndarray,
    goal_points: Optional[List[Tuple[int, int, str]]] = None,
    avoid_boxes: Optional[List[Dict[str, Any]]] = None,
    zone_name: str = "",
    goal_text: str = "",
    hsv: Optional[np.ndarray] = None,
) -> InteractionZones:
    h, w = img.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    profile = build_goal_profile(zone_name, goal_text)
    goals = []
    avoid = list(avoid_boxes or [])
    for x, y, text in goal_points or []:
        cls = classify_label_target(text, profile)
        if cls == "avoid" or (zone_name and cls != "goal"):
            avoid.append({"label": text, "cx": x, "cy": y, "x": x-12, "y": y-6, "w": 24, "h": 12})
        else:
            goals.append((x, y, text))
    camp_npcs=[]
    if zone_name in ("","모래에 휩쓸린 습지"):
        from .inventory import npc_point
        for task in ("identify","open_vendor"):
            anchor=npc_point(img,task,"모래에 휩쓸린 습지",True,False)
            if anchor:
                camp_npcs.append(anchor)
        pair = stash_pair(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
        if pair:
            for (x,y), name in zip(pair, ("길드 보관함","보관함")):
                if not any(abs(x-a.get("cx",-100))<12 and abs(y-a.get("cy",-100))<10 for a in avoid):
                    avoid.append(dict(x=x-25,y=y-7,w=50,h=14,cx=x,cy=y,label=name))
    wp_labels = [b for b in avoid if is_interaction_label(b.get("label", ""))]
    waypoints = detect_waypoints_and_checkpoints_bgr(img, wp_labels, hsv)
    exits = []
    labels = [(int(b["cx"]), int(b["cy"])) for b in avoid if b not in wp_labels and "cx" in b and "cy" in b]
    portals = detect_zone_portal_exits_bgr(img, hsv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if portals and zone_name else None
    for ex, ey in portals:
        label = match_portal_label(gray, ex, ey) if gray is not None else ""
        near = [p for p in goals if math.hypot(ex-p[0], ey-p[1]) <= w*0.075]
        wrong_label = label and classify_label_target(label, profile) != "goal"
        if wrong_label or any(abs(ex-x) <= 0.018*w and abs(ey-y) <= 0.045*h for x, y in labels):
            goals = [p for p in goals if p not in near]
            exits.append((ex, ey))
            continue
        if label or near:
            goals = [p for p in goals if p not in near]
            goals.append((ex, ey, label or near[0][2]))
        elif not zone_name and not profile.get("goalKeywords"):
            exits.append((ex, ey))
    for x, y in labels:
        if not any(abs(ex-x) <= 0.018*w and abs(ey-y) <= 0.045*h for ex, ey in exits):
            exits.append((x, y))

    wp_mask = np.zeros((h, w), np.uint8)
    wp_mask = apply_waypoint_ignore_mask(wp_mask, waypoints, h, w)
    origin = px, py = (480,288) if zone_name=="모래에 휩쓸린 습지" and (w,h)==(960,576) else (round(w*.50),round(h*.47))
    transit = (apply_waypoint_ignore_mask(None, waypoints, h, w, origin=origin)
               if wp_mask[py, px] else wp_mask.copy())
    forest_checkpoint = None
    blue_pad = cv2.inRange(hsv, (105, 100, 90), (130, 255, 255))
    if w>=320 and h>=240:
        scale = h/576
        label = cv2.resize(_label_features()["checkpoint"], None, fx=scale, fy=scale)
        field = cv2.cvtColor(img[int(h*.06):int(h*.8), int(w*.10):int(w*.90)], cv2.COLOR_BGR2GRAY)
        _, score, _, (lx, ly) = cv2.minMaxLoc(cv2.matchTemplate(field, label, cv2.TM_CCOEFF_NORMED))
        marsh = zone_name=="모래에 휩쓸린 습지"
        if score >= 0.68 or (marsh and score>=.60):
            cx, top = lx+int(w*.10)+label.shape[1]//2, ly+int(h*.06)
            r = round(41*scale)
            pad = blue_pad[top+round(50*scale):top+round(106*scale), cx-r//2:cx+r//2]
            if score>=.73 or (marsh and cv2.countNonZero(pad)>pad.size*.055):
                cv2.rectangle(wp_mask,(cx-r,top-5),(cx+r,top+round(115*scale)),255,-1)
                if marsh:
                    area=hsv[int(h*.2):int(h*.7),int(w*.167):int(w*.835)]
                    glow=hsv[top+round(54*scale):top+round(117*scale),cx-r:cx+r]
                    if (glow.size and cv2.mean(area)[2]<58 and
                            cv2.countNonZero(cv2.inRange(area,(29,60,20),(83,250,170)))>area.shape[0]*area.shape[1]*.13 and
                            cv2.countNonZero(cv2.inRange(glow,(105,82,68),(130,255,255)))>glow.shape[0]*glow.shape[1]*.05):
                        forest_checkpoint=(cx,top+label.shape[0]//2)
                        radius=round(w*.075)
                        cv2.rectangle(wp_mask,(cx-radius,top-round(21*scale)),(cx+radius,top+round(130*scale)),255,-1)
            if cv2.countNonZero(pad) > pad.size*0.20:
                left, right = cx-r, cx+r
                upper, lower = top-5, top+round(115*scale)
                cv2.rectangle(wp_mask, (left, upper), (right, lower), 255, -1)
                if left <= px <= right and upper <= py <= lower:
                    if px > cx+r//2:
                        right = px-1
                    elif px < cx-r//2:
                        left = px+1
                    if py < (upper+lower)//2:
                        upper = py+1
                    else:
                        lower = py-1
                cv2.rectangle(transit, (left, upper), (right, lower), 255, -1)
    forbidden = wp_mask.copy()
    for nx,ny in camp_npcs:
        cv2.rectangle(forbidden,(nx-43,ny-12),(nx+43,ny+105),255,-1)
    cx, cy = w * 0.5, h * 0.47
    radius = math.ceil(w * 0.10)
    exit_forbidden = np.zeros((h, w), np.uint8)
    for x, y in exits:
        dx, dy = x - cx, y - cy
        dist = math.hypot(dx, dy)
        cv2.circle(exit_forbidden, (x, y), radius, 255, -1)
        if dist > radius:
            cv2.circle(transit, (x, y), radius, 255, -1)
        elif dist > 0:
            cv2.circle(transit, (x, y), max(1, int(dist) - 1), 255, -1)
        if 0 < dist <= w * 0.24 and len(exits) <= 2:
            angle = math.atan2(dy, dx)
            triangle = np.int32([(round(cx), round(cy))] + [
                (round(cx + 2*w*math.cos(a)), round(cy + 2*w*math.sin(a)))
                for a in (angle - math.radians(28), angle + math.radians(28))
            ])
            cv2.fillConvexPoly(exit_forbidden, triangle, 255)
            cv2.ellipse(transit, (round(cx), round(cy)), (round(w*0.065),)*2, math.degrees(angle), -28, 28, 255, -1)
    # Cap portal/exit forbidden coverage so lantern/floor false positives can never lock out the combat screen
    if float(np.mean(exit_forbidden > 0)) > 0.28:
        exit_forbidden.fill(0)
        small_r = max(18, math.ceil(w * 0.055))
        for x, y in exits:
            cv2.circle(exit_forbidden, (x, y), small_r, 255, -1)
    forbidden = cv2.bitwise_or(forbidden, exit_forbidden)
    forbidden = cv2.dilate(forbidden, np.ones((3, 3), np.uint8))
    if exits and all(math.hypot(x-cx, y-cy) > radius+2 for x, y in exits):
        root = np.s_[round(cy)-1:round(cy)+2, round(cx)-1:round(cx)+2]
        transit[root] = wp_mask[root]
    attack_mask = wp_mask.copy()
    for px, py in list(portals) + exits + [(gx, gy) for gx, gy, _ in goals]:
        cv2.circle(attack_mask, (int(px), int(py)), max(5, round(h*.023)), 255, -1)
    for rect in avoid:
        if "x" in rect and "y" in rect:
            ax, ay = int(rect["x"]), int(rect["y"])
            cv2.rectangle(attack_mask, (ax, ay), (ax+int(rect.get("w",0)), ay+int(rect.get("h",0))), 255, -1)
    gray_text = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for lx, ly, lw, lh in extract_dark_label_boxes_bgr(img):
        patch = gray_text[ly:ly+lh,lx:lx+lw]
        bright = patch > 95
        if lw >= 2*lh and .035 < bright.mean() < .62 and np.count_nonzero(bright[:,1:] != bright[:,:-1]) >= lw:
            cv2.rectangle(attack_mask, (lx-3,ly-3), (lx+lw+3,ly+lh+3), 255, -1)
    return InteractionZones(waypoints, exits, goals, wp_mask, forbidden, transit, forest_checkpoint, attack_mask)


def _join_aligned_walls(walls: np.ndarray, max_gap: int) -> Tuple[np.ndarray, int]:
    outlines = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(outlines, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    curves = [cv2.approxPolyDP(c, 3.2, True).reshape(-1, 2) for c in contours if cv2.arcLength(c, True) >= 12]
    if len(curves) < 1:
        return walls, len(contours)
    points = np.vstack(curves).astype(np.float32)
    end = np.cumsum([len(c) for c in curves])-1
    start = np.r_[0, end[:-1]+1]
    lhs = np.roll(points, 1, axis=0)
    rhs = np.roll(points, -1, axis=0)
    lhs[start], rhs[end] = points[end], points[start]
    a, b = points - lhs, points - rhs
    lengths = np.sqrt((a*a).sum(1) * (b*b).sum(1))
    tips = ((a*b).sum(1) > lengths*0.65) & (lengths >= 24)
    pts, direction = points[tips], (a+b)[tips]
    if len(pts) < 2:
        return walls, len(contours)
    direction /= np.sqrt((direction*direction).sum(1))[:, None]
    dx = pts[:, 0] - pts[:, 0, None]
    dy = pts[:, 1] - pts[:, 1, None]
    distance = dx*dx + dy*dy
    along = dx*direction[:, 0, None] + dy*direction[:, 1, None]
    across = abs(dy*direction[:, 0, None] - dx*direction[:, 1, None])
    aligned = (along > 0) & (across <= 2.6) & (along*along >= 0.80*distance)
    pairs = aligned & aligned.T & (distance <= (max_gap+1)**2)
    i, j = np.nonzero(np.triu(pairs))
    points_int = pts.astype(np.int32)
    for first, second in zip(i, j):
        cv2.line(walls, tuple(points_int[first]), tuple(points_int[second]), 255, 1)
    return walls, len(contours)


def extract_tab_fog_bgr(hsv: np.ndarray, full_w: int) -> np.ndarray:
    roi_h, roi_w = hsv.shape[:2]
    is_full = roi_w >= full_w * 0.9
    hud_y = round(roi_h * (0.79 if is_full else 0.94))
    boss_y = round(roi_h * (0.14 if is_full else 0.06))
    if is_full:
        boss_x0, boss_x1 = round(roi_w * 0.25), round(roi_w * 0.75)
    else:
        boss_x0 = max(0, round(full_w * 0.25) - round(full_w * 0.15))
        boss_x1 = min(roi_w, round(full_w * 0.75) - round(full_w * 0.15))
    mask = cv2.inRange(hsv, (90, 43, 92), (114, 194, 222))
    mask[hud_y:, :] = 0
    mask[:boss_y, boss_x0:boss_x1] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask[hud_y:, :] = 0
    mask[:boss_y, boss_x0:boss_x1] = 0
    out = np.zeros_like(mask)
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) < full_w*0.013 or cv2.contourArea(c) < max(10, full_w*0.017):
            continue
        short, long = sorted(cv2.minAreaRect(c)[1])
        if long < max(full_w*0.015, short*(2.0 if long < full_w*0.025 else 1.65)):
            continue
        hue = cv2.mean(hsv[y:y+h, x:x+w], mask=mask[y:y+h, x:x+w])[0]
        if hue <= 110:
            cv2.drawContours(out, [c], -1, 255, -1)
    fog = cv2.bitwise_and(out, mask)
    if cv2.countNonZero(fog):
        weak = cv2.inRange(hsv, (90, 29, 92), (117, 199, 222))
        weak[hud_y:, :] = 0
        weak[:boss_y, boss_x0:boss_x1] = 0
        cv2.bitwise_and(weak, cv2.dilate(fog, np.ones((25, 25), np.uint8)), weak)
        cv2.bitwise_or(fog, weak, fog)
        fog = cv2.morphologyEx(fog, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        fog[hud_y:, :] = 0
        fog[:boss_y, boss_x0:boss_x1] = 0
    if cv2.countNonZero(fog):
        n_fg, fg_lbl = cv2.connectedComponents((fog > 0).astype(np.uint8), connectivity=8)
        dt_px = cv2.distanceTransform((fog > 0).astype(np.uint8), cv2.DIST_L2, 3)
        for fid in range(1, n_fg):
            fm = fg_lbl == fid
            if float(dt_px[fm].max()) >= 4.2:
                fog[fm] = 0
    return fog


def extract_tab_minimap_walls_bgr(
    roi_bgr: np.ndarray,
    roi_x0: int = 0,
    roi_y0: int = 0,
    full_w: int = 0,
    full_h: int = 0,
    buffers: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    if roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8), 0
    if buffers is None:
        buffers = np.empty((12, *roi_bgr.shape[:2]), np.uint8)
    b, g, r, tint, local, ridge, rg, thin, tmp, mask, blue, joined = buffers
    for channel, dst in enumerate((b, g, r)):
        cv2.extractChannel(roi_bgr, channel, dst)
    cv2.addWeighted(b, 1, g, -1, 128, tint)
    cv2.subtract(tint, cv2.blur(tint, (13, 13), tmp), local)
    cv2.morphologyEx(b, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8), ridge)
    cv2.addWeighted(r, 1, g, -1, 128, rg)
    cv2.inRange(b, 98, 212, thin)
    cv2.bitwise_and(thin, cv2.inRange(tint, 117, 178, tmp), thin)
    cv2.bitwise_and(thin, cv2.inRange(rg, 115, 170, tmp), thin)
    cv2.bitwise_and(thin, cv2.inRange(ridge, 32, 255, tmp), thin)
    cv2.inRange(local, 3, 255, mask)
    cv2.bitwise_or(mask, cv2.inRange(tint, 146, 255, tmp), mask)
    cv2.bitwise_and(thin, mask, thin)
    cv2.inRange(roi_bgr, (111, 80, 0), (255, 231, 155), blue)
    cv2.bitwise_and(blue, cv2.inRange(tint, 143, 255, tmp), blue)
    cv2.subtract(b, r, mask)
    cv2.bitwise_and(blue, cv2.inRange(mask, 35, 255, tmp), blue)
    cv2.inRange(ridge, 20, 255, mask)
    cv2.bitwise_or(mask, cv2.inRange(rg, 0, 68, tmp), mask)
    cv2.bitwise_and(blue, mask, blue)
    cv2.bitwise_or(thin, blue, thin)
    cv2.inRange(b, 111, 255, mask)
    cv2.bitwise_and(mask, cv2.inRange(tint, 139, 255, tmp), mask)
    cv2.bitwise_or(mask, thin, mask)
    k4 = np.ones((4, 4), np.uint8)
    cv2.erode(mask, k4, tmp, anchor=(1, 1))
    cv2.dilate(tmp, k4, mask, anchor=(2, 2))
    edge = np.array([[1, 0, 0, 0, 1]], np.uint8)
    cv2.dilate(b, edge, tmp)
    cv2.dilate(b, edge.T, blue)
    cv2.min(tmp, blue, tmp)
    cv2.subtract(b, tmp, blue)
    cv2.subtract(mask, cv2.inRange(blue, 32, 255, tmp), mask)
    cv2.subtract(thin, mask, thin)
    if full_w and full_h:
        top = max(0, int(full_h * 0.16) - roi_y0)
        thin[:top, max(0, int(full_w * 0.34) - roi_x0):max(0, int(full_w * 0.66) - roi_x0)] = 0
    k3 = np.ones((3, 3), np.uint8)
    cv2.dilate(thin, k3, joined)
    mask.fill(0)
    for kernel in (np.ones((1, 11), np.uint8), np.ones((11, 1), np.uint8), np.eye(11, dtype=np.uint8), np.fliplr(np.eye(11, dtype=np.uint8))):
        cv2.bitwise_or(mask, cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel, tmp), mask)
    cv2.bitwise_and(thin, cv2.dilate(mask, k3, tmp), thin)
    walls = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, k3)
    cv2.inRange(ridge, 12, 255, mask)
    for kernel in (np.eye(7, dtype=np.uint8), np.fliplr(np.eye(7, dtype=np.uint8))):
        cv2.morphologyEx(walls, cv2.MORPH_CLOSE, kernel, tmp, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cv2.bitwise_and(tmp, mask, tmp)
        cv2.bitwise_or(walls, tmp, walls)
    cv2.dilate(cv2.inRange(ridge, 100, 255, tmp), k3, mask)
    for support_shape, reach, gap in (((7, 1), (25, 1), (13, 1)), ((1, 7), (1, 17), (1, 9))):
        cv2.morphologyEx(walls, cv2.MORPH_OPEN, np.ones(support_shape, np.uint8), tmp)
        cv2.dilate(tmp, np.ones(reach, np.uint8), joined)
        cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones(gap, np.uint8), tmp, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cv2.bitwise_and(tmp, joined, tmp)
        cv2.bitwise_and(tmp, mask, tmp)
        cv2.bitwise_or(walls, tmp, walls)
    return _join_aligned_walls(walls, max(16, round((full_w or roi_bgr.shape[1])*0.021)))


@lru_cache(maxsize=1)
def _corridor_kernels():
    kernels = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        step = np.zeros((5, 5), np.uint8)
        cv2.line(step, (2-2*dx, 2-2*dy), (2+2*dx, 2+2*dy), 1)
        ends = np.zeros((7, 7), np.uint8)
        ends[3+3*dy, 3+3*dx] = ends[3-3*dy, 3-3*dx] = 1
        rays = []
        for size in (2, 4, 10, 17):
            ray = np.zeros((size*2 + 1, size*2 + 1), np.uint8)
            cv2.line(ray, (size-dy, size+dx), (size-size*dy, size+size*dx), 1)
            rays.append((ray, cv2.flip(ray, -1)))
        kernels.append((step, ends, rays))
    return kernels


def _corridor_mouths(walls: np.ndarray, free: np.ndarray) -> np.ndarray:
    mouths = np.zeros_like(walls)
    wide = cv2.dilate(walls, np.ones((3, 3), np.uint8))
    for step, cross, rays in _corridor_kernels():
        parallel = cv2.bitwise_and(cv2.morphologyEx(wide, cv2.MORPH_OPEN, step), walls)
        for ray, reverse in rays:
            left = cv2.dilate(parallel, ray)
            right = cv2.dilate(parallel, reverse)
            tunnel = cv2.erode(cv2.bitwise_and(left, right, mask=free), step)
            wider = cv2.subtract(free, cv2.bitwise_or(left, right))
            ends = cv2.dilate(wider, cross)
            cv2.bitwise_or(mouths, cv2.bitwise_and(tunnel, ends), mouths)
    mouths[:4] = mouths[-4:] = 0
    mouths[:, :4] = mouths[:, -4:] = 0
    return mouths


def _trace_grid_path(free: np.ndarray, start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:
    sx, sy = start
    gx, gy = end
    padded = cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    width = padded.shape[1]
    passable = int.from_bytes(np.packbits(padded, bitorder="little"), "little")
    reached = 1 << ((sy + 1)*width + sx + 1)
    goal = 1 << ((gy + 1)*width + gx + 1)
    layers = []
    while not reached & goal:
        neighbors = (reached << 1) | (reached >> 1) | (reached << width) | (reached >> width)
        expanded = reached | (neighbors & passable)
        if expanded == reached:
            return []
        layers.append(reached)
        reached = expanded
    x, y = end
    path = []
    for layer in reversed(layers):
        path.append((x, y))
        choices = [(u, v) for u, v in ((x+1, y), (x-1, y), (x, y+1), (x, y-1))
                   if layer & (1 << ((v+1)*width + u+1))]
        x, y = min(choices, key=lambda p: abs((p[0]-sx)*(gy-sy) - (p[1]-sy)*(gx-sx)))
    return path[::-1]


class TabMapHistory:
    _DECAY = np.maximum(np.arange(256)-1, 0).astype(np.uint8)
    _REFRESH = np.minimum(np.arange(256)+3, 5).astype(np.uint8)
    _OFFSETS = np.mgrid[-3:4, -3:4].reshape(2, -1)

    def __init__(self):
        self.reset()

    def reset(self):
        self.sample = None
        self.points = None
        self.life = None
        self.shift = None
        self.remainder = (0.0, 0.0)

    def _translation(self, sample, walls):
        if self.sample is None or self.sample.shape != sample.shape or len(self.points) < 50:
            return None
        (dx, dy), strength = cv2.phaseCorrelate(self.sample, sample)
        if not strength >= 0.14 or not math.isfinite(dx+dy):
            return None
        h, w = walls.shape
        ys, xs = self._OFFSETS
        vx = xs + round(dx * w/sample.shape[1])
        vy = ys + round(dy * h/sample.shape[0])
        x, y = self.points.T
        x = x[None, :] + vx[:, None]
        y = y[None, :] + vy[:, None]
        valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        hits = valid & (walls[y.clip(0, h-1), x.clip(0, w-1)] > 0)
        counts = hits.sum(axis=1)
        i = int(counts.argmax())
        if counts[i] < max(30, 0.29 * valid[i].sum()):
            return None
        return int(vx[i]), int(vy[i])

    def update(self, walls, fog, visited):
        h, w = walls.shape
        sample = cv2.resize(walls, (w//4, h//4), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.shift = self._translation(sample, walls)
        self.sample = sample
        pixels = cv2.findNonZero(walls)
        self.points = pixels[::max(1, len(pixels)//256), 0] if pixels is not None else []
        kernel = np.ones((5, 5), np.uint8)
        if self.shift is None:
            self.life = cv2.threshold(walls, 0, 3, cv2.THRESH_BINARY)[1]
            cv2.subtract(self.life, cv2.dilate(fog, kernel), self.life)
            self.remainder = (0.0, 0.0)
            return walls
        dx, dy = self.shift
        if dx or dy:
            self.life = cv2.warpAffine(self.life, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST)
            if visited is not None:
                vh, vw = visited.shape
                vx = dx*vw/w + self.remainder[0]
                vy = dy*vh/h + self.remainder[1]
                self.remainder = (vx-round(vx), vy-round(vy))
                visited[:] = cv2.warpAffine(visited, np.float32([[1, 0, round(vx)], [0, 1, round(vy)]]),
                                            (vw, vh), flags=cv2.INTER_NEAREST)
        cv2.LUT(self.life, self._DECAY, self.life)
        cv2.copyTo(cv2.LUT(self.life, self._REFRESH), walls, self.life)
        cv2.subtract(self.life, cv2.dilate(fog, kernel), self.life)
        remembered = cv2.inRange(self.life, 1, 5)
        missing = cv2.subtract(remembered, cv2.dilate(walls, kernel))
        if not cv2.countNonZero(missing):
            return walls
        anchor = cv2.dilate(walls, np.ones((3, 3), np.uint8))
        links = np.zeros_like(walls)
        for contour in cv2.findContours(missing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, cw, ch = cv2.boundingRect(contour)
            if max(cw, ch) < 4:
                continue
            (cx, cy), (a, b), angle = cv2.minAreaRect(contour)
            width, length = sorted((a, b))
            if width > 4 or length < 2*width:
                continue
            angle = math.radians(angle + (90 if a < b else 0))
            vx, vy = math.cos(angle)*(length/2+3), math.sin(angle)*(length/2+3)
            x1, y1, x2, y2 = round(cx-vx), round(cy-vy), round(cx+vx), round(cy+vy)
            if min(x1, y1, x2, y2) < 0 or max(x1, x2) >= w or max(y1, y2) >= h:
                continue
            if anchor[y1, x1] and anchor[y2, x2]:
                cv2.line(links, (x1, y1), (x2, y2), 255, 1)
        return cv2.bitwise_or(walls, cv2.subtract(links, fog))


def _map_bounds(w: int, h: int) -> Tuple[int, int, int, int]:
    return int(w*0.15), int(w*0.85), int(h*0.10)//4*4, int(h*0.82)//4*4


def _tab_origin(hsv, walls, offset):
    h, w = hsv.shape[:2]
    center = cx, cy = round(w*0.50), round(h*0.47)
    u, v = cx-offset[0], cy-offset[1]
    if cv2.countNonZero(walls[v-2:v+3, u-2:u+3]) < 4:
        return center
    r = max(6, round(h*0.018))
    patch = hsv[cy-r:cy+r+1, cx-r:cx+r+1]
    blue = cv2.inRange(patch, (96, 120, 90), (112, 255, 222))
    points = cv2.findNonZero(blue)
    if points is None or not 3 <= len(points) <= 12:
        return center
    _, _, width, height = cv2.boundingRect(points)
    if min(width, height) < 2 or max(width, height) > 4:
        return center
    x, y = map(round, points[:, 0].mean(axis=0))
    if max(abs(x-r), abs(y-r)) > r-3 or patch[y, x, 1] < 150 or patch[y, x, 2] < 100:
        return center
    px, py = cx+x-r, cy+y-r
    halo = hsv[py-3:py+4, px-3:px+4]
    if cv2.countNonZero(cv2.inRange(halo, (96, 45, 88), (112, 255, 222))) < 18:
        return center
    local = walls[v-r:v+r+1, u-r:u+r+1].copy()
    if local.shape != blue.shape or local[y, x]:
        return center
    cv2.floodFill(local, None, (x, y), 128, flags=4)
    near = local[r-2:r+3, r-2:r+3]
    if np.any(near == 0) or not np.any(near == 128):
        return center
    return px, py


def choose_bfs_frontier_direction_from_map_bgr(
    img_bgr: np.ndarray,
    current_dir_idx: int,
    blocked_until: Dict[int, float],
    now: float,
    prefer_escape: bool = False,
    grid_w: int = 0,
    grid_h: int = 0,
    return_debug: bool = False,
    goal_points: Optional[List[Tuple[int, int, str]]] = None,
    avoid_boxes: Optional[List[Dict[str, Any]]] = None,
    zone_name: str = "",
    goal_text: str = "",
    visited_grid: Optional[np.ndarray] = None,
    zones: Optional[InteractionZones] = None,
    hsv: Optional[np.ndarray] = None,
    tab_history: Optional[TabMapHistory] = None,
    prepared_walls: Optional[np.ndarray] = None,
    prepared_fog: Optional[np.ndarray] = None,
) -> Any:
    if img_bgr is None or img_bgr.ndim != 3:
        return None
    h, w = img_bgr.shape[:2]
    if h < 80 or w < 120:
        return None
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if zones is None:
        zones = build_interaction_zones_bgr(img_bgr, goal_points, avoid_boxes, zone_name, goal_text, hsv)
    x0, x1, y0, y1 = _map_bounds(w, h)
    grid_w = grid_w or (x1-x0)//4
    grid_h = grid_h or (y1-y0)//4
    crop = np.s_[y0:y1, x0:x1]
    roi = img_bgr[crop]
    scale_x, scale_y = (x1-x0) / grid_w, (y1-y0) / grid_h

    def grid(x, y):
        return int((x-x0) / scale_x), int((y-y0) / scale_y)

    def pixel(x, y):
        return int(x0+(x+0.5)*scale_x), int(y0+(y+0.5)*scale_y)

    def pool(mask):
        return cv2.threshold(cv2.resize(mask, (grid_w, grid_h), interpolation=cv2.INTER_AREA), 0, 1, cv2.THRESH_BINARY)[1]

    walls = prepared_walls
    if walls is None:
        walls, _ = extract_tab_minimap_walls_bgr(roi, x0, y0, w, h)
    fog = prepared_fog if prepared_fog is not None else extract_tab_fog_bgr(hsv[crop], w)
    walls = cv2.subtract(walls, fog)
    observed = walls
    if tab_history is not None:
        walls = tab_history.update(walls, fog, visited_grid)
    centered=zone_name=="모래에 휩쓸린 습지" and (w,h)==(960,576) and tab_history is not None
    center = (480,288) if centered else _tab_origin(hsv, walls, (x0, y0))
    recovered = cv2.subtract(walls, observed)
    if centered or center == (round(w*.5), round(h*.47)):
        walls = walls.copy()
        cv2.circle(walls, (center[0]-x0, center[1]-y0), max(8, round(h * 0.015)), 0, -1)
    sx, sy = grid(*center)
    tab = pool(walls)
    blocked = tab | pool(zones.transit_blocked[crop])
    forbidden = zones.forbidden[crop]
    click_blocked = pool(forbidden)
    gray = cv2.resize(cv2.extractChannel(hsv[crop], 2), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    void = cv2.inRange(gray, 0, 21)
    if 0 < cv2.countNonZero(void) < 0.65 * void.size:
        blocked |= cv2.morphologyEx(void, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) // 255
    dirs = [d for d in range(8) if blocked_until.get(d, 0.0) > now]
    for i in dirs:
        angles = (math.radians(i * 45 - 112.5), math.radians(i * 45 - 67.5))
        triangle = np.int32([(sx, sy)] + [(round(sx + 6*math.cos(a)), round(sy + 6*math.sin(a))) for a in angles])
        cv2.fillConvexPoly(blocked, triangle, 1)
    movement_grid = blocked.copy()
    mass = cv2.morphologyEx(tab | pool(fog), cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    outside = cv2.copyMakeBorder(mass, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(outside, None, (0, 0), 2)
    envelope = (outside[1:-1, 1:-1] != 2).astype(np.uint8)
    if envelope[sy, sx]:
        blocked |= 1 - envelope
    blocked[sy, sx] = 0
    free = 1 - blocked
    flooded = free.copy()
    cv2.floodFill(flooded, None, (sx, sy), 2, flags=4)
    reachable = (flooded == 2).astype(np.uint8)
    valid = reachable & (1 - click_blocked)
    valid[:3] = valid[-3:] = 0
    valid[:, :3] = valid[:, -3:] = 0
    valid[:max(0, math.ceil((h*0.14-y0)/scale_y)), grid(w*0.28, 0)[0]:grid(w*0.72, 0)[0]+1] = 0
    mouths = _corridor_mouths(tab, 1 - tab) & valid if cv2.countNonZero(valid) else np.zeros_like(tab)
    if not envelope[sy, sx] and cv2.countNonZero(tab) > 10:
        hull = cv2.convexHull(cv2.findNonZero(tab))
        gaps = np.zeros_like(tab)
        cv2.polylines(gaps, [hull], True, 1)
        gaps &= 1 - cv2.dilate(tab, np.ones((3, 3), np.uint8))
        mouths.fill(0)
        for contour in cv2.findContours(gaps, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, width, height = cv2.boundingRect(contour)
            if max(width, height) >= 6:
                points = contour[:, 0]
                axis = 0 if width >= height else 1
                first, last = points[points[:, axis].argmin()], points[points[:, axis].argmax()]
                for fraction in ((0.25, 0.5, 0.75) if max(width, height) >= 18 else (0.5,)):
                    gx, gy = np.rint(first + (last - first)*fraction).astype(int)
                    mouths[gy, gx] = valid[gy, gx]
    clearance = cv2.distanceTransform(1 - tab, cv2.DIST_L2, 3)
    yy, xx = np.indices(tab.shape, dtype=np.float32)
    dist = cv2.magnitude(xx - sx, yy - sy)
    mouths[dist < 4] = 0
    markers = np.zeros_like(tab)
    fog_targets = []
    for c in cv2.findContours(fog, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        fx, fy, fw, fh = cv2.boundingRect(c)
        px, py = x0+fx+fw//2, y0+fy+fh//2
        if max(fw, fh) < w*0.013 or zones.waypoint_mask[py, px] or _is_in_hud_mask(px/w, py/h):
            continue
        if .02*w <= max(fw, fh) <= .075*w and math.dist(center, (px, py)) > .028*h:
            patch = hsv[y0+fy:y0+fy+fh, x0+fx:x0+fx+fw]
            mean, spread = cv2.meanStdDev(patch, mask=fog[fy:fy+fh, fx:fx+fw])
            if mean[0, 0] < 106 and spread[0, 0] < 7 and mean[2, 0] >= 110:
                fog_targets.append((px, py))
        pad = int(w*0.02)
        area = hsv[y0+fy-pad:y0+fy+fh+pad, x0+fx-pad:x0+fx+fw+pad]
        glare = cv2.inRange(area, (0, 0, 160), (180, 74, 255))
        if cv2.countNonZero(glare) < 0.05*glare.size:
            cv2.circle(markers, grid(px, py), 1, 1, -1)
    nearness = cv2.distanceTransform(1 - markers, cv2.DIST_L2, 3)
    front = (nearness <= 7) & (clearance > 1.05) & (dist > 5) & (valid > 0)
    mouths[front] = 1
    if visited_grid is not None:
        seen = cv2.resize(visited_grid, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
        mouths[seen > 0] = 0
    co_x, co_y = EXPLORE_DIRS[current_dir_idx]
    gain = ((xx - sx)*co_x + (yy - sy)*co_y) / np.maximum(dist, 1)
    horizon = grid_w * 0.25
    score = np.minimum(dist, horizon)*0.65 - np.maximum(0, dist-horizon)*0.25 + np.minimum(clearance, 1.5)*0.55
    if not prefer_escape:
        score += gain
    score[front] += 42 - nearness[front] * 1.9 + dist[front] * 0.35 + gain[front] * 8
    peaks = np.where(mouths, score, -1e4)
    ys, xs = np.nonzero(mouths & (peaks == cv2.dilate(peaks, np.ones((7, 7), np.uint8))))
    candidates = sorted(zip(xs.tolist(), ys.tolist()), key=lambda p: -peaks[p[1], p[0]])
    target = candidates[0] if candidates else None
    matched = ""
    objective = "corridor" if target else ""
    gold = cv2.inRange(hsv[crop], (18, 145, 180), (34, 255, 255))
    gold[:int(h * 0.07)] = 0
    gold_pts = []
    for contour in cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(contour)
        if 0.007*w <= min(bw, bh) and max(bw, bh) <= w*0.027 and cv2.contourArea(contour) >= bw*bh*0.42:
            gold_pts.append((x0+x+bw//2, y0+y+bh//2, ""))
    best_distance = math.inf
    for gx, gy, label in zones.goals or gold_pts:
        # Exit captions and Tab pins must not bypass atlas steering via local BFS.
        if label and zone_name and normalize_ko_text(label) != build_goal_profile(zone_name, goal_text).get("questInteraction"):
            continue
        if not (x0 <= gx < x1 and y0 <= gy < y1):
            continue
        if walls[gy-y0, gx-x0]:
            continue
        tx, ty = grid(gx, gy)
        close = valid & (cv2.magnitude(xx-tx, yy-ty) <= grid_w * 0.045)
        if not cv2.countNonZero(close):
            continue
        _, _, nearest, _ = cv2.minMaxLoc((xx-tx)**2 + (yy-ty)**2, mask=close)
        dest_x, dest_y = pixel(*nearest)
        ray = np.zeros_like(walls)
        cv2.line(ray, (gx-x0, gy-y0), (dest_x-x0, dest_y-y0), 255)
        if cv2.countNonZero(ray & walls):
            continue
        d = math.dist(nearest, (sx, sy))
        if d < best_distance:
            best_distance = d
            target, matched = nearest, label
            objective = "label" if label else "gold"

    path = _trace_grid_path(free, (sx, sy), target) if target is not None else []
    blocked |= click_blocked
    blocked[sy, sx] = 0
    first_forbidden = next((i for i, (x, y) in enumerate(path) if blocked[y, x]), None)
    if first_forbidden is not None:
        strict = 1 - blocked
        available = strict.copy()
        cv2.floodFill(available, None, (sx, sy), 2, flags=4)
        route = _trace_grid_path(strict, (sx, sy), target) if available[target[1], target[0]] == 2 else []
        path = route or path[:first_forbidden]
    path_img = [center] + [pixel(x, y) for x, y in path] if path else []
    move = None
    padded = None
    if path_img and not centered and center != (round(w*0.50), round(h*0.47)):
        padded = cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)))
        u, v = center[0]-x0, center[1]-y0
        cv2.circle(padded, (u, v), round(h*0.01), 0, -1)
        cv2.bitwise_or(walls, padded, padded)
    for point in reversed(path_img[1:49]):
        x, y = point
        if not 0.14*h < y < 0.76*h or zones.forbidden[y, x] or _is_in_hud_mask(x/w, y/h):
            continue
        if _nearest_explore_dir_idx(x-center[0], y-center[1]) in dirs:
            continue
        if _clear_segment(center, point, walls, (x0, y0)) and _clear_segment(center, point, zones.transit_blocked):
            if padded is not None:
                move = move or point
                if math.dist(center, point) < 14 or not _clear_segment(center, point, padded, (x0, y0)):
                    continue
            move = point
            break
    if move is None and len(path_img) >= 2:
        cu, cv_y = center[0] - x0, center[1] - y0
        near_center = walls[max(0, cv_y - 5):cv_y + 6, max(0, cu - 5):cu + 6]
        if cv2.countNonZero(near_center) > 0:
            ray_origin = next(
                (pt for pt in path_img[1:12] if 0 <= pt[0] - x0 < walls.shape[1] and 0 <= pt[1] - y0 < walls.shape[0] and walls[pt[1] - y0, pt[0] - x0] == 0 and math.dist(center, pt) >= 12),
                path_img[1],
            )
            for point in reversed(path_img[1:33]):
                x, y = point
                if not 0.14*h < y < 0.76*h or zones.forbidden[y, x] or _is_in_hud_mask(x/w, y/h):
                    continue
                if _nearest_explore_dir_idx(x-center[0], y-center[1]) in dirs:
                    continue
                if _clear_segment(center, point, zones.transit_blocked) and _clear_segment(ray_origin, point, walls, (x0, y0)):
                    move = point
                    break
    if move:
        heading = path_img[min(len(path_img) - 1, max(10, path_img.index(move)))]
        dx, dy = heading[0]-center[0], heading[1]-center[1]
        norm = math.hypot(dx, dy)
        vx, vy = dx * 0.90 / norm, dy * 0.90 / norm
        idx = _nearest_explore_dir_idx(vx, vy, current_dir_idx)
        if idx in dirs:
            idx = _nearest_explore_dir_idx(move[0]-center[0], move[1]-center[1])
    else:
        vx, vy, idx = 0.0, 0.0, current_dir_idx
    if not return_debug:
        return (idx, DIR_NAMES[idx], vx, vy) if move else None
    return idx, DIR_NAMES[idx] if move else "HOLD", vx, vy, {
        "originImg": center,
        "centeredTab": centered,
        "fogTargets": fog_targets,
        "pathImg": path_img,
        "goalImg": pixel(*target) if target else None,
        "moveImg": move,
        "goalKind": objective,
        "blockedDirs": [DIR_NAMES[i] for i in dirs],
        "zone": zone_name,
        "goalText": matched or goal_text,
        "matchedGoalText": matched,
        "renderInfo": {
            "roiRect": (x0, y0, x1, y1),
            "gridW": grid_w, "gridH": grid_h, "sx": sx, "sy": sy,
            "wallGrid": blocked, "movementGrid": movement_grid, "wallMaskRoi": walls, "forbiddenMaskRoi": forbidden,
            "fogMaskRoi": fog,
            "recoveredMaskRoi": recovered,
            "usedTabRidge": bool(cv2.countNonZero(tab)),
            "portalCells": [grid(*p) for p in zones.exits],
            "wpCells": [grid(b["cx"], b["cy"]) for b in zones.waypoints],
            "frontierCells": candidates, "pathCells": path, "bestCell": target,
        },
    }


def choose_open_direction_from_map_bgr(
    img_bgr: np.ndarray,
    current_dir_idx: int,
    blocked_until: Dict[int, float],
    now: float,
    prefer_escape: bool = False,
    return_vec: bool = False,
    return_debug: bool = False,
    goal_points: Optional[List[Tuple[int, int, str]]] = None,
    avoid_boxes: Optional[List[Dict[str, Any]]] = None,
    zone_name: str = "",
    goal_text: str = "",
    visited_grid: Optional[np.ndarray] = None,
) -> Any:
    """순수 로컬 BFS 미탐험 프론티어 경로 탐색을 우선 사용하고 실패 시 8방향 폴백을 반환합니다."""
    bfs_res = choose_bfs_frontier_direction_from_map_bgr(
        img_bgr,
        current_dir_idx,
        blocked_until,
        now,
        prefer_escape=prefer_escape,
        return_debug=return_debug,
        goal_points=goal_points,
        avoid_boxes=avoid_boxes,
        zone_name=zone_name,
        goal_text=goal_text,
        visited_grid=visited_grid,
    )
    if bfs_res is not None:
        if return_debug:
            return bfs_res
        idx, name, vx, vy = bfs_res
        return (idx, name, vx, vy) if return_vec else (idx, name)
    idx, name = _fallback_open_direction_from_map_bgr(
        img_bgr, current_dir_idx, blocked_until, now, prefer_escape=prefer_escape
    )
    if return_debug:
        return idx, "HOLD", 0.0, 0.0, {"pathImg": [], "goalImg": None, "moveImg": None}
    return (idx, name, 0.0, 0.0) if return_vec else (idx, name)


pick_open_corridor_dir = choose_open_direction_from_map_bgr


_NAV_PIL_FONT: Any = None


def _get_nav_pil_font() -> Any:
    global _NAV_PIL_FONT
    if _NAV_PIL_FONT is False:
        return None
    if _NAV_PIL_FONT is not None:
        return _NAV_PIL_FONT
    try:
        from PIL import ImageFont

        font_path = r"C:\Windows\Fonts\malgunbd.ttf"
        if not os.path.exists(font_path):
            font_path = r"C:\Windows\Fonts\malgun.ttf"
        _NAV_PIL_FONT = ImageFont.truetype(font_path, 12)
        return _NAV_PIL_FONT
    except Exception:
        _NAV_PIL_FONT = False
        return None


@lru_cache(maxsize=1)
def _thinning_tables():
    tables = []
    for step in (0, 1):
        keep = np.ones(256, np.uint8)
        for code in range(256):
            ring = [(code >> bit) & 1 for bit in range(8)]
            n, e, s, w = ring[::2]
            starts = sum(not p and q for p, q in zip(ring, ring[1:]+ring[:1]))
            junction = (n*e*s or e*s*w) if step == 0 else (n*e*w or n*s*w)
            if 2 <= sum(ring) <= 6 and starts == 1 and not junction:
                keep[code] = 0
        tables.append(keep)
    return tables


def _thin_view_lines(lines: np.ndarray) -> np.ndarray:
    kernel = np.float32([[128, 1, 2], [64, 0, 4], [32, 16, 8]])
    for _ in range(3):
        for table in _thinning_tables():
            flags = cv2.filter2D(lines, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            cv2.bitwise_and(lines, cv2.LUT(flags, table), lines)
    return lines


def compose_map_pair(local, atlas, status):
    width, height, header, gap = 720, 432, 20, 8
    dark = (18, 18, 18)
    out = np.full((height, width * 2 + gap, 3), dark, dtype=np.uint8)
    out[:, :width] = local
    right = out[:, width + gap:]

    if atlas is None or atlas.size == 0:
        label = "ATLAS  |  WAIT"
        color = (160, 160, 160)
    else:
        if status == "stale":
            label = "ATLAS  |  LAST ALIGNED"
            color = (80, 190, 245)
        else:
            label = "ATLAS  |  SYNC"
            color = (120, 225, 150)

        ah, aw = atlas.shape[:2]
        scale = min(width / aw, (height - header) / ah)
        rw = max(1, round(aw * scale))
        rh = max(1, round(ah * scale))
        interpolation = cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA
        resized = cv2.resize(atlas, (rw, rh), interpolation=interpolation)
        x = (width - rw) // 2
        y = header + (height - header - rh) // 2
        right[y:y + rh, x:x + rw] = resized

    right[:header] = (24, 24, 24)
    cv2.putText(
        right, label, (7, 14), cv2.FONT_HERSHEY_SIMPLEX,
        0.43, color, 1, cv2.LINE_AA
    )
    cv2.line(right, (0, header - 1), (width - 1, header - 1),
             (70, 70, 70), 1)
    return out


def render_nav_debug_view_bgr(
    img_bgr: np.ndarray,
    nav_info: Optional[Dict[str, Any]],
    *,
    visited_grid: Optional[np.ndarray] = None,
    move_xy_img: Optional[Tuple[int, int]] = None,
    zone_name: str = "",
    goal_text: str = "",
    monster_count: int = 0,
    out_w: int = 360,
    out_h: int = 216,
    threat: Optional[AttackPattern] = None,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    nav = nav_info or {}
    ri = nav.get("renderInfo") or {}
    x0, y0, x1, y1 = ri.get("roiRect", (int(w*0.15), int(h*0.10), int(w*0.85), int(h*0.82)))
    gw, gh = ri.get("gridW", 120), ri.get("gridH", 72)
    size = (out_w, out_h)
    roi = img_bgr[y0:y1, x0:x1]
    canvas = cv2.convertScaleAbs(cv2.resize(roi, size, interpolation=cv2.INTER_AREA), alpha=0.58)

    def grid(x, y):
        return round((x+0.5)*out_w/gw), round((y+0.5)*out_h/gh)

    def pixel(x, y):
        return round((x-x0)*out_w/(x1-x0)), round((y-y0)*out_h/(y1-y0))

    if visited_grid is not None:
        visited = cv2.resize(visited_grid, size, interpolation=cv2.INTER_NEAREST)
        canvas[visited > 0] = (156, 103, 64)
    forbidden = ri.get("forbiddenMaskRoi")
    if forbidden is not None:
        danger = cv2.resize(forbidden, size, interpolation=cv2.INTER_AREA)
        tint = cv2.addWeighted(canvas, 0.65, np.full_like(canvas, (32, 27, 213)), 0.35, 0)
        cv2.copyTo(tint, danger, canvas)
        edges = cv2.findContours(danger, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(canvas, edges, -1, (60, 56, 224), 1, cv2.LINE_AA)
    walls = ri.get("wallMaskRoi", ri.get("wallGrid"))
    if walls is not None:
        lines = cv2.resize(walls, size, interpolation=cv2.INTER_AREA)
        binary = cv2.threshold(lines, 28 if "wallMaskRoi" in ri else 0, 1, cv2.THRESH_BINARY)[1]
        canvas[_thin_view_lines(binary) > 0] = (255, 216, 15)
    baked = ri.get("bakedMaskRoi")
    if baked is not None:
        baked_lines = cv2.resize(baked, size, interpolation=cv2.INTER_AREA)
        canvas[baked_lines > 20] = (45, 75, 245)
    if ri.get("fogMaskRoi") is not None:
        fog = cv2.resize(ri["fogMaskRoi"], size, interpolation=cv2.INTER_AREA)
        canvas[fog > 20] = (255, 132, 64)
    for x, y in ri.get("frontierCells", []):
        cv2.circle(canvas, grid(x, y), 2, (22, 213, 255), -1, cv2.LINE_AA)
    path = [pixel(*p) for p in nav.get("pathImg", [])] if threat is None else []
    if path:
        pts = np.int32(path)
        cv2.polylines(canvas, [pts], False, (21, 38, 29), 4, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, (146, 255, 62), 2, cv2.LINE_AA)
    center = pixel(*nav.get("originImg", (round(w*0.50), round(h*0.47))))
    labels = []
    if threat is not None:
        polygon = np.int32([pixel(*p) for p in threat.area.reshape(-1, 2)])
        fill = canvas.copy()
        cv2.fillPoly(fill, [polygon], (35, 110, 249))
        cv2.addWeighted(canvas, 0.74, fill, 0.26, 0, canvas)
        cv2.polylines(canvas, [polygon], True, (78, 191, 255), 1, cv2.LINE_AA)
    elif nav.get("goalImg"):
        dest = pixel(*nav["goalImg"])
        cv2.circle(canvas, dest, 6, (160, 48, 255), 2, cv2.LINE_AA)
        g_tag = "GOAL?" if nav.get("alignmentStatus") in ("lost_hold", "relocalizing") else "GOAL"
        labels.append((g_tag, dest, (196, 125, 255), -1, -1))
    if move_xy_img:
        move = pixel(*move_xy_img)
        if threat is not None:
            cv2.arrowedLine(canvas, center, move, (143, 255, 91), 2, cv2.LINE_AA, tipLength=0.18)
            labels.append(("EVADE", move, (143, 255, 91), -1, -1))
        else:
            cv2.circle(canvas, move, 4, (253, 253, 253), 1, cv2.LINE_AA)
            labels.append(("MOVE", move, (255, 255, 255), -1, 1))
    cv2.drawMarker(canvas, center, (104, 255, 138), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
    labels.append(("CENTER", center, (133, 255, 159), 1, 1))
    if path:
        labels.append(("PATH", path[len(path)//2], (146, 255, 62), 1, -1))
    for key, label in (("portalCells", "EXIT"), ("wpCells", "WP")):
        shown = []
        for x, y in ri.get(key, []):
            point = grid(x, y)
            if not 0 <= x < gw or not 0 <= y < gh or any(math.dist(point, p) < 12 for p in shown):
                continue
            shown.append(point)
            cv2.drawMarker(canvas, point, (70, 76, 255), cv2.MARKER_TILTED_CROSS, 8, 2, cv2.LINE_AA)
            labels.append((label, point, (125, 144, 255), -1, -1))

    used = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, (x, y), color, dx, dy in labels:
        width = cv2.getTextSize(text, font, 0.32, 1)[0][0]+6
        for distance in (9, 23, 37):
            for sign_x, sign_y in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
                left = min(out_w-width-1, max(1, x+sign_x*distance-(width if sign_x < 0 else 0)))
                top = min(out_h-15, max(22, y+sign_y*distance-(13 if sign_y < 0 else 0)))
                if all(left+width < l or left > r or top+13 < t or top > b for l, t, r, b in used):
                    break
            else:
                continue
            break
        used.append((left, top, left+width, top+13))
        cv2.line(canvas, (x, y), (left if sign_x > 0 else left+width, top+6), color, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (left+width, top+13), (19, 18, 20), -1)
        cv2.putText(canvas, text, (left+3, top+10), font, 0.32, color, 1, cv2.LINE_AA)

    canvas[:20] = (24, 18, 16)
    zone_name = zone_name or nav.get("zone") or "-"
    goal_text = goal_text or nav.get("goalText") or "미탐험 통로"
    if threat is not None:
        goal_text = "위험 회피" if move_xy_img else "회피 보류"
    pil_font = _get_nav_pil_font()
    if pil_font is not None:
        from PIL import Image, ImageDraw

        header = Image.new("RGB", (out_w, 20), (16, 18, 24))
        draw = ImageDraw.Draw(header)
        title = f"Zone {zone_name[:10]}  |  Goal {goal_text[:11]}  |  Mon {monster_count}"
        draw.text((6, 1), title, font=pil_font, fill=(234, 245, 255))
        canvas[:20] = cv2.cvtColor(np.asarray(header), cv2.COLOR_RGB2BGR)
    else:
        cv2.putText(canvas, f"Zone -  |  Goal -  |  Mon {monster_count}", (6, 14), font, 0.40, (235, 245, 255), 1, cv2.LINE_AA)
    return canvas


def save_nav_debug_view_jpg(
    view_bgr: np.ndarray,
    output_path: Path = NAV_DEBUG_VIEW_FILE,
    quality: int = 82,
) -> bool:
    """원자적 임시 파일 쓰기 + os.replace로 깜빡임 없이 라이브 맵 디버그 이미지를 저장합니다."""
    if view_bgr is None or view_bgr.size == 0:
        return False
    tmp_path = output_path.with_suffix(".tmp.jpg")
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ok, enc = cv2.imencode(".jpg", view_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return False
        tmp_path.write_bytes(enc.tobytes())
        os.replace(tmp_path, output_path)
        return True
    except Exception:
        return False


def diagnose_and_tune_on_death(
    history: List[Dict[str, Any]],
    tuning: Dict[str, float],
    last_screenshot: str,
    *, unique: bool = False,
) -> Dict[str, Any]:
    """사망 직전 12틱 기록을 분석해 원인을 판정하고 reflex_tuning.json과 학습 노트를 자동 수정합니다."""
    before = tuning.copy()
    recent_melee = sum(1 for h in history if h.get("surrounded"))
    recent_stuck = sum(1 for h in history if h.get("stuck"))
    changes: List[str] = []

    if not history or history[-1].get("t", 0) < time.time()-6:
        cause = "최근 관측 부족"
    elif unique:
        cause = "고유 몬스터 교전 중 사망 추정 · 공통 설정 유지"
    elif recent_melee >= 2:
        cause = "근접 몬스터 접근/포위"
        tuning["w_escape_dist_ratio"] = min(MAX_MELEE_ESCAPE_DIST_RATIO, round(tuning["w_escape_dist_ratio"] + 0.015, 3))
        tuning["w_cooldown"] = max(2.6, round(tuning["w_cooldown"] - 0.25, 2))
        changes.append(f"탈출 스킬 거리 {tuning['w_escape_dist_ratio']}로 확대, 쿨 {tuning['w_cooldown']}s로 단축")
    elif recent_stuck >= 2 and history[0]["hp"] > history[-1]["hp"] + 0.1:
        cause = "벽/지형 끼임 중 피격"
        tuning["dodge_hp_drop"] = max(0.09, round(tuning["dodge_hp_drop"] - 0.02, 2))
        changes.append(f"급감 구르기 민감도 {int(tuning['dodge_hp_drop']*100)}%로 강화")
    else:
        cause = "원인 미확정"

    if before != tuning:
        write_json_safe(TUNING_FILE, tuning)
    else:
        changes.clear()
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cause": cause,
        "tuningChanges": changes,
        "newTuning": dict(tuning),
        "lastScreenshot": last_screenshot,
        "recentHistory": history[-6:],
    }
    write_json_safe(DEATH_LOG_FILE, report)
    try:
        note = f"\n- [사망 자동 학습 {report['timestamp']}] 원인: {cause} -> 조치: {', '.join(changes)}"
        with LESSONS_FILE.open("a", encoding="utf-8") as fp:
            fp.write(note)
    except Exception:
        pass
    return report


def img_to_screen_xy(ix: int, iy: int, shot: Dict[str, Any]) -> Tuple[int, int]:
    img_w = max(1, int(shot.get("imageWidth") or 640))
    img_h = max(1, int(shot.get("imageHeight") or 384))
    crop_x = int(shot.get("cropX", shot.get("originX", 0)))
    crop_y = int(shot.get("cropY", shot.get("originY", 0)))
    crop_w = int(shot.get("cropWidth") or shot.get("screenWidth") or 2560)
    crop_h = int(shot.get("cropHeight") or shot.get("screenHeight") or 1440)
    return crop_x + round(ix*crop_w/img_w), crop_y + round(iy*crop_h/img_h)


def img_box_to_screen_box(raw_box: Dict[str, Any], shot: Dict[str, Any]) -> Dict[str, Any]:
    """이미지 좌표계 디버그 박스를 실제 가상 화면 좌표(px) 박스로 변환."""
    sx0, sy0 = img_to_screen_xy(int(raw_box["x"]), int(raw_box["y"]), shot)
    sx1, sy1 = img_to_screen_xy(int(raw_box["x"]) + int(raw_box["w"]), int(raw_box["y"]) + int(raw_box["h"]), shot)
    ax, ay = img_to_screen_xy(int(raw_box["aimX"]), int(raw_box["aimY"]), shot)
    out = {
        "x": sx0,
        "y": sy0,
        "w": max(4, sx1 - sx0),
        "h": max(4, sy1 - sy0),
        "kind": str(raw_box.get("kind") or "hp_bar"),
        "aimX": ax,
        "aimY": ay,
        "frozen": bool(raw_box.get("frozen", False)),
        "marked": bool(raw_box.get("marked", False)),
    }
    for key in ("trackId", "state", "sourceLabel", "promoted", "confidence", "attackAllowed", "isTarget"):
        if key in raw_box and raw_box[key] is not None:
            out[key] = raw_box[key]
    return out


def detect_danger_hazards_bgr(
    img_bgr: np.ndarray,
    prev_proj_centers: Optional[List[Tuple[int, int]]] = None,
    monster_targets: Optional[List[Tuple[int, int, float, bool]]] = None,
    ignore_mask: Optional[np.ndarray] = None,
    hsv: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """바닥 장판(aoe), 날아오는 적 투사체(proj), 예상 공격/착탄 위치(predicted)를 이미지 좌표로 추출."""
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return []

    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    min_aoe_area = max(650, int(w * h * 0.0026))
    min_proj_area = max(80, int(w * h * 0.00032))
    field = hsv[int(h*0.06):int(h*0.78), int(w*0.04):int(w*0.96)]
    warm = cv2.inRange(field, (0, 175, 145), (20, 255, 255))
    magenta = cv2.inRange(field, (142, 165, 140), (178, 255, 255))
    merged = cv2.bitwise_or(warm, magenta)
    shapes = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not any(cv2.contourArea(c) >= min_proj_area for c in shapes):
        joined = cv2.dilate(merged, np.ones((7, 7), np.uint8))
        regions = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not any(cv2.contourArea(c) >= min_aoe_area for c in regions):
            return _add_melee_predictions([], monster_targets, w, h)
    fx_mask = _build_skill_effect_mask_bgr(img_bgr, hsv)
    valid = np.zeros((h, w), dtype=np.uint8)
    valid[int(h * 0.06):int(h * 0.78), int(w * 0.04):int(w * 0.96)] = 255
    valid[:int(h * 0.16), :int(w * 0.16)] = 0
    valid[int(h * 0.12):int(h * 0.50), :int(w * 0.18)] = 0
    valid[:int(h * 0.45), int(w * 0.78):] = 0
    cv2.subtract(valid, fx_mask, valid)
    if ignore_mask is not None and ignore_mask.shape[:2] == (h, w):
        cv2.subtract(valid, ignore_mask, valid)

    px, py = w * 0.50, h * 0.47
    hazards: List[Dict[str, Any]] = []

    m_red = cv2.inRange(hsv, np.array([0, 175, 145]), np.array([8, 255, 255]))
    m_mag = cv2.inRange(hsv, np.array([142, 165, 140]), np.array([178, 255, 255]))
    aoe_mask = cv2.bitwise_and(cv2.bitwise_or(m_red, m_mag), valid)
    aoe_mask = cv2.morphologyEx(aoe_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    aoe_cnts, _ = cv2.findContours(aoe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_aoe_area = int(w * h * 0.25)
    for c in aoe_cnts:
        area = float(cv2.contourArea(c))
        if area < min_aoe_area or area > max_aoe_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < max(12, int(h * 0.022)) and (bw / float(max(1, bh))) >= 3.0:
            continue
        cx, cy = x + bw // 2, y + bh // 2
        hazards.append({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "cx": int(cx), "cy": int(cy),
                        "kind": "aoe", "outline": cv2.approxPolyDP(c, 2, True)})

    m_proj1 = cv2.inRange(hsv, np.array([0, 195, 195]), np.array([20, 255, 255]))
    m_proj2 = cv2.inRange(hsv, np.array([144, 185, 185]), np.array([178, 255, 255]))
    proj_mask = cv2.bitwise_and(cv2.bitwise_or(m_proj1, m_proj2), valid)
    proj_mask = cv2.morphologyEx(proj_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    proj_cnts, _ = cv2.findContours(proj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_proj_area = max(650, int(w * h * 0.0026))
    proj_items: List[Dict[str, Any]] = []
    for c in proj_cnts:
        area = float(cv2.contourArea(c))
        if area < min_proj_area or area > max_proj_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / float(max(1, bh))
        if aspect < 0.35 or aspect > 2.8:
            continue
        cx, cy = x + bw // 2, y + bh // 2
        if math.hypot(cx - px, cy - py) < min(w, h) * 0.06:
            continue
        if any(a["x"] <= cx <= a["x"] + a["w"] and a["y"] <= cy <= a["y"] + a["h"] for a in hazards):
            continue
        item = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "cx": int(cx), "cy": int(cy), "kind": "proj"}
        proj_items.append(item)
        hazards.append(item)

    if prev_proj_centers and proj_items:
        max_match_d = min(w, h) * 0.18
        for p in proj_items:
            best_prev = None
            best_d = max_match_d
            for ox, oy in prev_proj_centers:
                d = math.hypot(p["cx"] - ox, p["cy"] - oy)
                if 4.0 <= d < best_d:
                    best_d = d
                    best_prev = (ox, oy)
            if best_prev is not None:
                vx = p["cx"] - best_prev[0]
                vy = p["cy"] - best_prev[1]
                pred_cx = int(max(12, min(w - 12, p["cx"] + vx * 1.8)))
                pred_cy = int(max(12, min(h - 12, p["cy"] + vy * 1.8)))
                pw = max(24, p["w"] + 12)
                ph = max(24, p["h"] + 12)
                hazards.append({
                    "x": int(max(0, pred_cx - pw // 2)),
                    "y": int(max(0, pred_cy - ph // 2)),
                    "w": int(pw),
                    "h": int(ph),
                    "cx": pred_cx,
                    "cy": pred_cy,
                    "fromX": int(p["cx"]),
                    "fromY": int(p["cy"]),
                    "kind": "predicted",
                })
    return _add_melee_predictions(hazards, monster_targets, w, h)


def _add_melee_predictions(hazards, monster_targets, w, h):
    pred_count = sum(hz["kind"] == "predicted" for hz in hazards)
    px, py = w*0.5, h*0.47
    if monster_targets:
        near_r = min(w, h) * 0.34
        for mx, my, mdist, _ in monster_targets[:2]:
            if pred_count >= 4:
                break
            if mdist > near_r or mdist < 18.0:
                continue
            pred_cx = int(max(12, min(w - 12, mx + (px - mx) * 0.45)))
            pred_cy = int(max(12, min(h - 12, my + (py - my) * 0.45)))
            pw = max(28, int(w * 0.048))
            ph = max(28, int(h * 0.068))
            hazards.append({
                "x": int(max(0, pred_cx - pw // 2)),
                "y": int(max(0, pred_cy - ph // 2)),
                "w": int(pw),
                "h": int(ph),
                "cx": pred_cx,
                "cy": pred_cy,
                "fromX": int(mx),
                "fromY": int(my),
                "kind": "predicted",
            })
            pred_count += 1

    return hazards


def compute_evade_target_xy(
    hazards: List[Dict[str, Any]],
    w: int,
    h: int,
    threat_radius_ratio: float = 0.26,
) -> Optional[Tuple[int, int, str]]:
    """캐릭터 주변 위험(AOE/PROJ/PRED) 감지 시 가장 가까운 위험의 반대편 안전 회피 좌표 반환."""
    if not hazards or w <= 0 or h <= 0:
        return None
    px, py = w * 0.50, h * 0.47
    threat_r = min(w, h) * threat_radius_ratio

    closest: Optional[Tuple[float, Dict[str, Any]]] = None
    for hz in hazards:
        cx, cy = float(hz["cx"]), float(hz["cy"])
        in_box = (hz["x"] - 10 <= px <= hz["x"] + hz["w"] + 10) and (hz["y"] - 10 <= py <= hz["y"] + hz["h"] + 10)
        d = 0.0 if in_box else math.hypot(cx - px, cy - py)
        if d <= threat_r:
            if closest is None or d < closest[0]:
                closest = (d, hz)

    if closest is None:
        return None
    hz = closest[1]
    dx = px - float(hz["cx"])
    dy = py - float(hz["cy"])
    norm = math.hypot(dx, dy)
    if norm < 6.0:
        ang = random.uniform(0.0, 2.0 * math.pi)
        ux, uy = math.cos(ang), math.sin(ang)
    else:
        ux, uy = dx / norm, dy / norm
    step = min(w, h) * 0.28
    ex = int(max(w * 0.14, min(w * 0.86, px + ux * step)))
    ey = int(max(h * 0.16, min(h * 0.74, py + uy * step)))
    return ex, ey, str(hz.get("kind") or "aoe")


def can_trigger_dodge(now: float, last_dodge_ts: float, min_cooldown: float = 2.2) -> bool:
    """구르기(Space) 최소 쿨다운(>=2.2초) 경과 여부를 반환합니다."""
    return (float(now) - float(last_dodge_ts)) >= float(min_cooldown)


def retreat_landing(aim,w,h):
    cx,cy=round(w*.5),round(h*.47)
    length=math.dist((cx,cy),aim)
    if length < 6:
        return None
    return round(cx+(cx-aim[0])*h*.21/length),round(cy+(cy-aim[1])*h*.21/length)


def pack_retreat(analysis, group, skills, now):
    key=next((k for k,skill in skills.slots.items() if k in skills.ready and
              skills.role(k)=="retreat" and now>=skills.until.get(skill,0)),None)
    if not key or not group:
        return None
    h,w=analysis.hsv.shape[:2]
    center=(w*.5,h*.47)
    if min((math.dist(center,p) for p in group),default=math.inf)>h*0.18:
        return None
    best,score=None,.08
    for target in analysis.boxes:
        if target["kind"]!="hp_bar" or (target["aimX"],target["aimY"]) not in group:
            continue
        box,aim=_aim_for_target([target],analysis.zones)
        if not box:
            continue
        landing=retreat_landing(aim,w,h)
        gap=_pack_exit_score(group,(w*.5,h*.47),landing,h) if landing else 0
        if gap>score and clear_retreat(analysis,aim):
            best,score=(box,aim,key,landing),gap
    return best


def clear_retreat(analysis, aim, fresh_hsv=None, fresh_zones=None):
    h, w = analysis.hsv.shape[:2]
    center = round(w*.5),round(h*.47)
    point = retreat_landing(aim,w,h)
    if point is None:
        return False
    if fresh_zones is not None:
        return (_clear_segment(center, point, fresh_zones.transit_blocked)
                and _escape_floor_score(fresh_hsv, fresh_zones, center, point) > 0)
    nav = analysis.navigation
    previous_scale=nav.get("mapScale")
    if nav.get("fogTargets"):
        nav["mapScale"] = .125
    try:
        return safe_move_point(analysis, point) and _escape_floor_score(analysis.hsv, analysis.zones, center, point) > 0
    finally:
        if previous_scale is None:
            nav.pop("mapScale",None)
        else:
            nav["mapScale"]=previous_scale


def can_trigger_escape(
    target_kind: str,
    dist_ratio: float,
    w_escape_dist_ratio: float,
    now: float,
    last_w_ts: float,
    w_cooldown: float,
) -> bool:
    if str(target_kind) != "hp_bar":
        return False
    effective_limit = min(float(w_escape_dist_ratio), MAX_MELEE_ESCAPE_DIST_RATIO)
    return float(dist_ratio) < effective_limit and (float(now) - float(last_w_ts)) >= float(w_cooldown)


def strong_approach(track, det, dx, dy, width, height, observation_valid):
    try:
        if not observation_valid or width <= 0 or height <= 0:
            return False
        if track["kind"] != "motion" or det["kind"] != "motion":
            return False
        if track["misses"] != 0 or track["largeBody"] or det.get("largeBody",False):
            return False
        if not (track["flowMag"] >= 1.6 and det["flowMag"] >= 1.6):
            return False
        if not (det["coherence"] >= 0.80 and det["blobArea"] >= 10):
            return False

        distance = math.hypot(dx, dy)
        scale = width / 960.0
        if not 2.0 * scale <= distance <= 30.0 * scale:
            return False

        fx, fy = det["flowX"], det["flowY"]
        flow_length = math.hypot(fx, fy)
        tx = width * 0.5 - det["aimX"]
        ty = height * 0.47 - det["aimY"]
        target_length = math.hypot(tx, ty)
        if distance == 0 or flow_length == 0 or target_length == 0:
            return False

        flow_cos = (dx * fx + dy * fy) / (distance * flow_length)
        approach_cos = (dx * tx + dy * ty) / (distance * target_length)
        return bool(flow_cos >= 0.75 and approach_cos >= 0.6)
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False


class MonsterTracker:
    """개별 몬스터 9단계 생존 상태 머신 및 다중 프레임 추적기."""

    _KIND_PRIO = {"hp_bar": 0, "ai_mob": 1, "motion": 2}
    _NON_ATTACK_STATES = frozenset({"DISCOVERED", "CANDIDATE", "OCCLUDED", "LOST", "DYING_SUSPECT", "DEAD_CONFIRMED"})

    def __init__(self, confirm_hits: int = 3, max_miss_frames: int = 3, ai_mob_ttl_sec: float = 1.2) -> None:
        self.confirm_hits = max(1, int(confirm_hits))
        self.max_miss_frames = max(0, int(max_miss_frames))
        self.ai_mob_ttl_sec = max(0.2, float(ai_mob_ttl_sec))
        self._next_id = 1
        self._tracks: List[Dict[str, Any]] = []
        self._suppressed_zones: List[Dict[str, Any]] = []
        self._dead_hp_zones: List[Dict[str, Any]] = []
        self.debug_tracks: List[Dict[str, Any]] = []

    def discard(self, track_id):
        self._tracks = [track for track in self._tracks if track["id"] != track_id]

    def clear_motion_tracks(self) -> None:
        self._tracks = [t for t in self._tracks if t.get("kind") in ("hp_bar", "ai_mob")]

    def record_motion_shot(
        self,
        track_id: int,
        now: float,
        max_shots_without_hp: int = 1,
        cooldown_sec: float = 2.5,
    ) -> bool:
        """개별 motion 트랙에만 사격 실패를 누적해 한도 도달 시 해당 ID와 주변 사체 좌표만 억제합니다(타 적 B 보존)."""
        for t in self._tracks:
            if int(t.get("id", -1)) == int(track_id) and t.get("kind") == "motion":
                shots = int(t.get("motionFailShots", 0)) + 1
                t["motionFailShots"] = shots
                if shots >= max(1, int(max_shots_without_hp)):
                    until = float(now) + float(cooldown_sec)
                    t["cooldownUntil"] = until
                    t["state"] = "LOST"
                    t["attackAllowed"] = False
                    self._suppressed_zones.append({
                        "x": float(t["cx"]),
                        "y": float(t["cy"]),
                        "radius": 36.0,
                        "until": until,
                    })
                    return True
                return False
        return False

    def clear_suppression_near(self, x: float, y: float, radius: float = 42.0) -> None:
        self._suppressed_zones = [
            z for z in self._suppressed_zones
            if math.hypot(float(x) - z["x"], float(y) - z["y"]) > radius
        ]
        self._dead_hp_zones = [
            z for z in self._dead_hp_zones
            if math.hypot(float(x) - z["x"], float(y) - z["y"]) > radius
        ]

    def _is_suppressed_zone(self, x: float, y: float, now: float) -> bool:
        self._suppressed_zones = [z for z in self._suppressed_zones if now < z["until"]]
        return any(math.hypot(float(x) - z["x"], float(y) - z["y"]) <= z["radius"] for z in self._suppressed_zones)

    def _is_dead_hp_zone(self, x: float, y: float, now: float) -> bool:
        self._dead_hp_zones = [z for z in self._dead_hp_zones if now < z["until"]]
        return any(math.hypot(float(x) - z["x"], float(y) - z["y"]) <= z["radius"] for z in self._dead_hp_zones)

    def record_ai_shot(self, track_id: int, max_shots_without_hp: int = 2) -> bool:
        """ai_mob 트랙에 사격 횟수를 누적하고 max_shots_without_hp회 이상 hp_bar 미승격 시 즉시 제거(True 반환)."""
        for idx, t in enumerate(self._tracks):
            if int(t.get("id", -1)) == int(track_id) and t.get("kind") == "ai_mob":
                shots = int(t.get("ai_shots", 0)) + 1
                t["ai_shots"] = shots
                if shots >= max_shots_without_hp:
                    self._tracks.pop(idx)
                    return True
                return False
        return False

    def reset(self) -> None:
        self._tracks.clear()
        self._suppressed_zones.clear()
        self._dead_hp_zones.clear()
        self.debug_tracks.clear()

    @staticmethod
    def _box_from_track(t: Dict[str, Any]) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "x": int(t["x"]),
            "y": int(t["y"]),
            "w": int(t["w"]),
            "h": int(t["h"]),
            "kind": str(t["kind"]),
            "aimX": int(t["aimX"]),
            "aimY": int(t["aimY"]),
            "trackId": int(t["id"]),
            "vx": float(t["vx"]),
            "vy": float(t["vy"]),
            "barPixels": t.get("barPixels"),
            "barLeft": t.get("barLeft"), "barTop": t.get("barTop"),
            "hits": int(t["hits"]),
            "misses": int(t["misses"]),
            "confirmed": bool(t["confirmed"]),
            "state": str(t.get("state") or ("ALIVE_CONFIRMED" if t["confirmed"] else "CANDIDATE")),
            "confidence": round(float(t.get("confidence", 0.5)), 2),
            "sourceLabel": "promoted" if t.get("promoted") else ("hp" if t["kind"] == "hp_bar" else ("mot" if t["kind"] == "motion" else str(t["kind"]))),
            "promoted": bool(t.get("promoted")),
            "attackAllowed": bool(t.get("attackAllowed", bool(t["confirmed"] and t["misses"] == 0))),
            "lastAliveEvidenceTs": float(t.get("lastAliveEvidenceTs", 0.0)),
            "lastObsTs": float(t.get("lastObsTs", 0.0)),
            "motionFailShots": int(t.get("motionFailShots", 0)),
        }
        if t.get("blobArea") is not None:
            item["blobArea"] = int(t["blobArea"])
        if t.get("largeBody"):
            item["largeBody"] = True
        if t.get("kind") == "motion" or t.get("flowMag"):
            item["flowMag"] = float(t.get("flowMag", 0.0))
        return item

    def update(
        self,
        detections: List[Dict[str, Any]],
        bg_dx: float = 0.0,
        bg_dy: float = 0.0,
        img_w: int = 640,
        img_h: int = 384,
        now: Optional[float] = None,
        *,
        observation_valid: bool = True,
        fx_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        cur_now = time.time() if now is None else float(now)
        match_r = max(48.0, min(float(img_w), float(img_h)) * 0.12)
        for z in self._suppressed_zones:
            z["x"] += float(bg_dx)
            z["y"] += float(bg_dy)
        self._suppressed_zones = [z for z in self._suppressed_zones if cur_now < z["until"]]
        for z in self._dead_hp_zones:
            z["x"] += float(bg_dx)
            z["y"] += float(bg_dy)
        self._dead_hp_zones = [z for z in self._dead_hp_zones if cur_now < z["until"]]

        def _overlaps_fx(px: float, py: float, bw: int, bh: int) -> bool:
            if not fx_boxes:
                return False
            x0, y0, x1, y1 = px - bw * 0.5, py - bh * 0.5, px + bw * 0.5, py + bh * 0.5
            for ef in fx_boxes:
                ex0 = float(ef.get("x", 0)) - 12.0
                ey0 = float(ef.get("y", 0)) - 12.0
                ex1 = ex0 + float(ef.get("w", 0)) + 24.0
                ey1 = ey0 + float(ef.get("h", 0)) + 24.0
                if min(x1, ex1) > max(x0, ex0) and min(y1, ey1) > max(y0, ey0):
                    return True
            return False

        predicted: List[Tuple[float, float]] = []
        for t in self._tracks:
            px = float(t["cx"]) + float(bg_dx) + float(t["vx"])
            py = float(t["cy"]) + float(bg_dy) + float(t["vy"])
            predicted.append((px, py))

        pairs: List[Tuple[float, int, int]] = []
        for ti, (px, py) in enumerate(predicted):
            track = self._tracks[ti]
            for di, det in enumerate(detections):
                if track.get("state") in ("DYING_SUSPECT", "DEAD_CONFIRMED") and det.get("kind") != "hp_bar":
                    continue
                dcx = float(det.get("aimX", det.get("x", 0) + det.get("w", 0) * 0.5))
                dcy = float(det.get("aimY", det.get("y", 0) + det.get("h", 0) * 0.5))
                d = math.hypot(dcx - px, dcy - py)
                if det.get("kind") == "motion":
                    if track.get("kind") != "motion" or int(track.get("misses", 0)) > self.max_miss_frames:
                        continue
                    vx, vy = dcx - track["cx"] - bg_dx, dcy - track["cy"] - bg_dy
                    step_dist = math.hypot(vx, vy)
                    is_large_motion = bool(det.get("largeBody") or track.get("largeBody"))
                    max_step = max(36.0, match_r) if is_large_motion else max(28.0, min(match_r, max(track["w"], track["h"]) * 1.5))
                    if step_dist > max_step:
                        continue
                    if "flowX" in det and not is_large_motion and step_dist >= 5.0:
                        fx, fy = float(det["flowX"]), float(det["flowY"])
                        fmag = math.hypot(fx, fy)
                        if fmag >= 1.5 and (vx * fx + vy * fy < 0.0):
                            continue
                        t_speed = math.hypot(float(track["vx"]), float(track["vy"]))
                        if t_speed >= 3.0 and int(track.get("misses", 0)) == 0:
                            if vx * track["vx"] + vy * track["vy"] < -0.5 * step_dist * t_speed:
                                continue
                if d <= match_r:
                    pairs.append((d, ti, di))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        det_match_for_track: Dict[int, int] = {}
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            det_match_for_track[ti] = di

        next_tracks: List[Dict[str, Any]] = []
        debug_extra: List[Dict[str, Any]] = []
        for ti, t in enumerate(self._tracks):
            if ti in det_match_for_track:
                det = detections[det_match_for_track[ti]]
                dcx = float(det.get("aimX", det.get("x", 0) + det.get("w", 0) * 0.5))
                dcy = float(det.get("aimY", det.get("y", 0) + det.get("h", 0) * 0.5))
                meas_vx = max(-55.0, min(55.0, dcx - (float(t["cx"]) + float(bg_dx))))
                meas_vy = max(-55.0, min(55.0, dcy - (float(t["cy"]) + float(bg_dy))))
                new_vx = 0.5 * float(t["vx"]) + 0.5 * meas_vx
                new_vy = 0.5 * float(t["vy"]) + 0.5 * meas_vy

                det_kind = str(det.get("kind") or "motion")
                cur_kind = str(t.get("kind") or "motion")
                origin_kind = str(t.get("originKind") or cur_kind)
                kind = det_kind if self._KIND_PRIO.get(det_kind, 9) <= self._KIND_PRIO.get(cur_kind, 9) else cur_kind
                promoted = bool(t.get("promoted")) or (origin_kind == "motion" and kind == "hp_bar")
                if det_kind == "hp_bar":
                    self.clear_suppression_near(dcx, dcy)

                hits = int(t["hits"]) + 1
                approaching = strong_approach(t,det,meas_vx,meas_vy,img_w,img_h,observation_valid)
                req_hits = 2 if det.get("spectralBoss") or approaching else self.confirm_hits
                confirmed = bool(t["confirmed"]) or (kind in ("hp_bar", "ai_mob")) or (hits >= req_hits)

                cooldown_until = 0.0 if kind == "hp_bar" else float(t.get("cooldownUntil", 0.0))
                motion_fails = 0 if kind == "hp_bar" else int(t.get("motionFailShots", 0))
                in_cooldown = (kind == "motion") and (motion_fails > 0 or cur_now < cooldown_until or self._is_suppressed_zone(dcx, dcy, cur_now))

                if in_cooldown:
                    state = "LOST"
                    conf = 0.25
                    atk_ok = False
                elif confirmed:
                    state = "ALIVE_CONFIRMED"
                    conf = 0.94 if kind == "hp_bar" else min(0.95, 0.72 + 0.06 * max(0, hits - req_hits))
                    atk_ok = True
                else:
                    state = "CANDIDATE" if hits >= 2 else "DISCOVERED"
                    conf = 0.60 if hits >= 2 else 0.35
                    atk_ok = False

                bw = max(10, int(det.get("w", t["w"])))
                bh = max(12, int(det.get("h", t["h"])))
                bx = int(det.get("x", round(dcx - bw * 0.5)))
                by = int(det.get("y", round(dcy - bh * 0.5)))
                ev_ts = cur_now if (kind in ("hp_bar", "ai_mob") or confirmed) else float(t.get("lastAliveEvidenceTs", 0.0))
                ev_kind = "hp_bar" if kind == "hp_bar" else ("motion_flow" if confirmed else str(t.get("lastEvidenceKind", "none")))
                next_tracks.append({
                    "id": t["id"],
                    "cx": dcx,
                    "cy": dcy,
                    "x": bx,
                    "y": by,
                    "w": bw,
                    "h": bh,
                    "vx": new_vx,
                    "vy": new_vy,
                    "kind": kind,
                    "originKind": origin_kind,
                    "promoted": promoted,
                    "barLeft": det.get("barLeft"), "barTop": det.get("barTop"),
                    "barPixels": det.get("barPixels"),
                    "lastBarPixels": det.get("barPixels") if det.get("barPixels") is not None else t.get("lastBarPixels"),
                    "blobArea": det.get("blobArea", t.get("blobArea")),
                    "largeBody": bool(det.get("largeBody") or t.get("largeBody")),
                    "flowMag": float(det.get("flowMag", 0.0)),
                    "hits": hits,
                    "misses": 0,
                    "confirmed": confirmed,
                    "state": state,
                    "confidence": conf,
                    "attackAllowed": atk_ok,
                    "created_at": float(t.get("created_at", cur_now)),
                    "lastObsTs": cur_now,
                    "lastAliveEvidenceTs": ev_ts,
                    "lastEvidenceKind": ev_kind,
                    "motionFailShots": motion_fails,
                    "cooldownUntil": cooldown_until,
                    "occludedCount": 0,
                    "dyingFrames": 0,
                    "ai_shots": 0 if kind == "hp_bar" else int(t.get("ai_shots", 0)),
                    "aimX": int(round(dcx)),
                    "aimY": int(round(dcy)),
                })
            else:
                # 정렬 실패/관측 불가 프레임에서는 misses를 소진해 삭제하지 않고 OCCLUDED 예측 보존
                prev_misses = int(t["misses"])
                misses = prev_misses if (not observation_valid and t["confirmed"]) else (prev_misses + 1)
                unconfirmed_tol = (
                    t.get("kind") == "motion"
                    and (misses <= 2 if int(t.get("hits", 0)) >= 2 else misses <= 1)
                )
                if not t["confirmed"] and not unconfirmed_tol:
                    continue
                if misses > self.max_miss_frames:
                    is_dying_hp = t.get("state") == "DYING_SUSPECT" or t.get("kind") == "hp_bar"
                    if t.get("kind") == "hp_bar":
                        self._dead_hp_zones.append({"x": float(t["cx"]), "y": float(t["cy"]), "radius": 36.0, "until": cur_now + 2.0})
                    lost_item = self._box_from_track(dict(t, misses=misses, state="DEAD_CONFIRMED" if is_dying_hp else "LOST", attackAllowed=False))
                    debug_extra.append(lost_item)
                    continue
                if t.get("kind") == "ai_mob" and (cur_now - float(t.get("created_at", cur_now))) >= self.ai_mob_ttl_sec:
                    continue
                px, py = predicted[ti]
                if not (4.0 <= px <= img_w - 4.0 and 4.0 <= py <= img_h - 4.0):
                    continue
                if _is_in_hud_mask(px / float(max(1, img_w)), py / float(max(1, img_h))):
                    continue
                bw, bh = int(t["w"]), int(t["h"])
                bx = max(0, min(img_w - bw, int(round(px - bw * 0.5))))
                by = max(0, min(img_h - bh, int(round(py - bh * 0.5))))
                last_bp = t.get("lastBarPixels")
                occluded_fx = _overlaps_fx(px, py, bw, bh)
                dying_frames = int(t.get("dyingFrames", 0))
                if not t["confirmed"]:
                    m_state = "CANDIDATE" if int(t.get("hits", 0)) >= 2 else "DISCOVERED"
                    m_conf = max(0.20, float(t.get("confidence", 0.35)) * 0.80)
                    occ_cnt = int(t.get("occludedCount", 0)) + 1
                elif not observation_valid or occluded_fx:
                    m_state = "OCCLUDED"
                    m_conf = max(0.35, float(t.get("confidence", 0.70)) * 0.88)
                    occ_cnt = int(t.get("occludedCount", 0)) + 1
                elif t.get("kind") == "hp_bar" and last_bp is not None and last_bp <= 14 and not occluded_fx:
                    m_state = "DYING_SUSPECT"
                    m_conf = 0.25
                    occ_cnt = int(t.get("occludedCount", 0))
                    dying_frames += 1
                    self._dead_hp_zones.append({"x": float(px), "y": float(py), "radius": 36.0, "until": cur_now + 2.0})
                else:
                    m_state = "OCCLUDED"
                    m_conf = max(0.30, float(t.get("confidence", 0.65)) * 0.80)
                    occ_cnt = int(t.get("occludedCount", 0)) + 1
                next_tracks.append({
                    "id": t["id"],
                    "cx": px,
                    "cy": py,
                    "x": bx,
                    "y": by,
                    "w": bw,
                    "h": bh,
                    "vx": float(t["vx"]) * 0.85,
                    "vy": float(t["vy"]) * 0.85,
                    "kind": t["kind"],
                    "originKind": str(t.get("originKind") or t["kind"]),
                    "promoted": bool(t.get("promoted")),
                    "barPixels": None,
                    "lastBarPixels": last_bp,
                    "blobArea": t.get("blobArea"),
                    "largeBody": bool(t.get("largeBody")),
                    "flowMag": float(t.get("flowMag", 0.0)),
                    "hits": int(t["hits"]),
                    "misses": misses,
                    "confirmed": bool(t["confirmed"]),
                    "state": m_state,
                    "confidence": m_conf,
                    "attackAllowed": False,
                    "created_at": float(t.get("created_at", cur_now)),
                    "lastObsTs": float(t.get("lastObsTs", cur_now)),
                    "lastAliveEvidenceTs": float(t.get("lastAliveEvidenceTs", 0.0)),
                    "lastEvidenceKind": str(t.get("lastEvidenceKind", "none")),
                    "motionFailShots": int(t.get("motionFailShots", 0)),
                    "cooldownUntil": float(t.get("cooldownUntil", 0.0)),
                    "occludedCount": occ_cnt,
                    "dyingFrames": dying_frames,
                    "ai_shots": int(t.get("ai_shots", 0)),
                    "aimX": int(round(px)),
                    "aimY": int(round(py)),
                })

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            det_kind = str(det.get("kind") or "motion")
            dcx = float(det.get("aimX", det.get("x", 0) + det.get("w", 0) * 0.5))
            dcy = float(det.get("aimY", det.get("y", 0) + det.get("h", 0) * 0.5))
            if det_kind == "hp_bar":
                self.clear_suppression_near(dcx, dcy)
            elif det_kind == "motion":
                if self._is_dead_hp_zone(dcx, dcy, cur_now):
                    continue
                if self._is_suppressed_zone(dcx, dcy, cur_now):
                    continue
            bw = max(10, int(det.get("w", 24)))
            bh = max(12, int(det.get("h", 30)))
            bx = int(det.get("x", round(dcx - bw * 0.5)))
            by = int(det.get("y", round(dcy - bh * 0.5)))
            confirmed = det_kind in ("hp_bar", "ai_mob")
            next_tracks.append({
                "id": self._next_id,
                "cx": dcx,
                "cy": dcy,
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "vx": 0.0,
                "vy": 0.0,
                "kind": det_kind,
                "originKind": det_kind,
                "promoted": False,
                "barLeft": det.get("barLeft"), "barTop": det.get("barTop"),
                "barPixels": det.get("barPixels"),
                "lastBarPixels": det.get("barPixels"),
                "blobArea": det.get("blobArea"),
                "largeBody": bool(det.get("largeBody")),
                "flowMag": float(det.get("flowMag", 0.0)),
                "hits": 1,
                "misses": 0,
                "confirmed": confirmed,
                "state": "ALIVE_CONFIRMED" if confirmed else "DISCOVERED",
                "confidence": 0.90 if det_kind == "hp_bar" else (0.75 if det_kind == "ai_mob" else 0.35),
                "attackAllowed": confirmed,
                "created_at": cur_now,
                "lastObsTs": cur_now,
                "lastAliveEvidenceTs": cur_now if confirmed else 0.0,
                "lastEvidenceKind": det_kind if confirmed else "none",
                "motionFailShots": 0,
                "cooldownUntil": 0.0,
                "occludedCount": 0,
                "dyingFrames": 0,
                "ai_shots": 0,
                "aimX": int(round(dcx)),
                "aimY": int(round(dcy)),
            })
            self._next_id += 1

        self._tracks = [
            t for t in next_tracks
            if not (t.get("kind") == "ai_mob" and (cur_now - float(t.get("created_at", cur_now))) >= self.ai_mob_ttl_sec)
        ]

        center_x, center_y = img_w * 0.50, img_h * 0.47
        confirmed_boxes: List[Dict[str, Any]] = []
        debug_all: List[Dict[str, Any]] = []
        for t in self._tracks:
            box_item = self._box_from_track(t)
            debug_all.append(box_item)
            if not t["confirmed"]:
                continue
            if t.get("state") in self._NON_ATTACK_STATES and int(t.get("misses", 0)) == 0:
                continue
            confirmed_boxes.append(box_item)
        debug_all.extend(debug_extra)
        self.debug_tracks = debug_all
        confirmed_boxes.sort(
            key=lambda b: (
                self._KIND_PRIO.get(str(b["kind"]), 9),
                math.hypot(float(b["aimX"]) - center_x, float(b["aimY"]) - center_y),
            )
        )
        return confirmed_boxes


def load_fresh_ai_boxes(
    w: int,
    h: int,
    now: Optional[float] = None,
    ai_boxes_file: Path = AI_BOXES_FILE,
    max_age_sec: float = AI_BOXES_MAX_AGE_SEC,
    last_consumed_ts: Optional[float] = None,
    return_ts: bool = False,
) -> Any:
    """[비활성화] 순수 로컬 OpenCV 알고리즘 전용 모드 — 클라우드 Vision AI 박스 주입을 영구 차단합니다."""
    return ([], [], 0.0) if return_ts else ([], [])


def sample_aim_point_in_box(box: Dict[str, Any]) -> Tuple[int, int]:
    """사각형 내부 안전 범위(중심 기준 가로 ±0.28*w, 세로 ±0.28*h 클램프, 가우스 분포)에서 매번 랜덤 에임 좌표 추출."""
    bx = float(box.get("x", 0))
    by = float(box.get("y", 0))
    bw = max(6.0, float(box.get("w", 24)))
    bh = max(6.0, float(box.get("h", 24)))
    cx = bx + bw * 0.5
    cy = by + bh * 0.5

    rx = bw * 0.28
    ry = bh * 0.28
    if box.get("kind")=="hp_bar":
        rx=min(rx,bh*.22)
        cy=by+min(bh*.5,bw*.55)
        ry=min(ry,(cy-by)*.42)
    min_x = max(bx + 1.0, cx - rx)
    max_x = min(bx + bw - 1.0, cx + rx)
    min_y = max(by + 1.0, cy - ry)
    max_y = min(by + bh - 1.0, cy + ry)

    if max_x < min_x:
        min_x = max_x = cx
    if max_y < min_y:
        min_y = max_y = cy

    px = max(math.ceil(min_x), min(math.floor(max_x), round(random.gauss(cx, rx * 0.55))))
    py = max(math.ceil(min_y), min(math.floor(max_y), round(random.gauss(cy, ry * 0.55))))
    return px, py


class MarkTracker:
    """카메라 이동 보정 기반 저격수의 징표(role == 'mark') 타겟 상태 추적기."""

    TTL_SEC = 8.0
    MATCH_RADIUS_PX = 46.0

    def __init__(self) -> None:
        self.state: Optional[Dict[str, Any]] = None

    def clear(self) -> None:
        self.state = None

    @staticmethod
    def is_boss_target(box: Optional[Dict[str, Any]], boss_active: bool = False) -> bool:
        if not box or not boss_active:
            return False
        return bool("bossTitle" in box or box.get("largeBody") or box.get("kind") == "boss_hold")

    def record(self, box: Optional[Dict[str, Any]], sent: float, boss_active: bool = False) -> None:
        if not box:
            return
        ax = float(box.get("aimX", box.get("x", 0) + box.get("w", 0) * 0.5))
        ay = float(box.get("aimY", box.get("y", 0) + box.get("h", 0) * 0.5))
        tid = box.get("trackId")
        self.state = {
            "track_id": None if tid is None else int(tid),
            "x": ax,
            "y": ay,
            "boss_target": self.is_boss_target(box, boss_active),
            "expires": float(sent) + self.TTL_SEC,
        }

    def advance(self, bg_dx: float = 0.0, bg_dy: float = 0.0) -> None:
        """estimate_background_shift_vec의 배경 이동량 (bg_dx, bg_dy = -camera_dx)으로 좌표 보정."""
        if self.state is None:
            return
        self.state["x"] += float(bg_dx)
        self.state["y"] += float(bg_dy)

    def matches(self, box: Optional[Dict[str, Any]], now: float, boss_active: bool = False) -> bool:
        if self.state is None or not box:
            return False
        if float(now) >= float(self.state["expires"]):
            self.clear()
            return False
        if self.state["boss_target"] and self.is_boss_target(box, boss_active):
            return True
        tid = box.get("trackId")
        mark_tid = self.state["track_id"]
        if tid not in (None, -1) and mark_tid not in (None, -1) and int(tid) == int(mark_tid):
            return True
        ax = float(box.get("aimX", box.get("x", 0) + box.get("w", 0) * 0.5))
        ay = float(box.get("aimY", box.get("y", 0) + box.get("h", 0) * 0.5))
        return math.hypot(ax - float(self.state["x"]), ay - float(self.state["y"])) <= self.MATCH_RADIUS_PX


def detect_mark_emblem_bgr(
    img: Optional[np.ndarray],
    hsv: Optional[np.ndarray],
    box: Optional[Dict[str, Any]],
) -> bool:
    """타겟 상단/몸통 ROI에서 PoE2 저격수의 징표 고채도 연두/초록 엠블럼 군집 여부를 순수 로컬 판별."""
    if img is None or box is None or getattr(img, "ndim", 0) != 3:
        return False
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return False
    ax = int(round(float(box.get("aimX", box.get("x", 0) + box.get("w", 0) * 0.5))))
    by = int(round(float(box.get("y", box.get("aimY", 0)))))
    x0 = max(0, ax - 28)
    x1 = min(w, ax + 28)
    y0 = max(0, by - 34)
    y1 = min(h, by + 42)
    if x1 <= x0 or y1 <= y0:
        return False
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    roi_bgr = img[y0:y1, x0:x1]
    roi_hsv = hsv[y0:y1, x0:x1]
    if roi_bgr.size == 0 or roi_hsv.size == 0:
        return False
    hsv_mask = cv2.inRange(roi_hsv, (42, 120, 145), (78, 255, 255))
    b_ch = roi_bgr[:, :, 0].astype(np.int16)
    g_ch = roi_bgr[:, :, 1].astype(np.int16)
    r_ch = roi_bgr[:, :, 2].astype(np.int16)
    emblem = ((hsv_mask > 0) & ((g_ch - r_ch) >= 28) & ((g_ch - b_ch) >= 35)).astype(np.uint8)
    if int(np.count_nonzero(emblem)) < 10:
        return False
    # 1px 간격의 엠블럼 호/십자선을 동일 군집으로 묶어 산발적 풀잎 노이즈를 제외합니다.
    grouped = cv2.dilate(emblem, np.ones((3, 3), np.uint8))
    n_labels, labels = cv2.connectedComponents(grouped, connectivity=8)
    if n_labels <= 1:
        return False
    counts = np.bincount(labels[emblem > 0])
    return int(counts[1:].max(initial=0)) >= 10


def _slice_tab_wall_roi(
    tab_walls: Optional[np.ndarray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    full_w: int,
    full_h: int,
    tab_roi_offset: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    if tab_walls is None or getattr(tab_walls, "ndim", 0) != 2 or tab_walls.size == 0:
        return None
    th, tw = tab_walls.shape[:2]
    if tab_roi_offset is not None:
        ox, oy = int(tab_roi_offset[0]), int(tab_roi_offset[1])
    elif (th, tw) == (full_h, full_w):
        ox, oy = 0, 0
    else:
        mx0, mx1, my0, my1 = _map_bounds(full_w, full_h)
        if (th, tw) == (my1 - my0, mx1 - mx0):
            ox, oy = mx0, my0
        else:
            return None
    wx0 = x0 - ox
    wy0 = y0 - oy
    wx1 = x1 - ox
    wy1 = y1 - oy
    sx0 = max(0, wx0 - 3)
    sy0 = max(0, wy0 - 3)
    sx1 = min(tw, wx1 + 3)
    sy1 = min(th, wy1 + 3)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    patch = (tab_walls[sy0:sy1, sx0:sx1] > 0).astype(np.uint8)
    if not np.any(patch):
        return None
    dilated = cv2.dilate(patch, np.ones((7, 7), np.uint8))
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    dx0 = max(0, wx0) - wx0
    dy0 = max(0, wy0) - wy0
    ix0 = max(0, wx0) - sx0
    iy0 = max(0, wy0) - sy0
    cw = min(wx1, tw) - max(0, wx0)
    ch = min(wy1, th) - max(0, wy0)
    if cw > 0 and ch > 0:
        out[dy0:dy0 + ch, dx0:dx0 + cw] = dilated[iy0:iy0 + ch, ix0:ix0 + cw]
    return out


def detect_frozen_state_bgr(
    img: Optional[np.ndarray],
    hsv: Optional[np.ndarray],
    box: Optional[Dict[str, Any]],
    bg_dx: float = 0.0,
    bg_dy: float = 0.0,
    prev_tracks: Optional[Any] = None,
    boss_active: bool = False,
    recent_ice_hit: bool = False,
    tab_walls: Optional[np.ndarray] = None,
    tab_roi_offset: Optional[Tuple[int, int]] = None,
    require_ice_hit: bool = False,
    allow_blind_boss_hold: bool = True,
) -> bool:
    """순수 로컬 OpenCV 색상·정지 판정으로 대상 몬스터의 동결(Freeze) 상태를 판별합니다."""
    if img is None or box is None or getattr(img, "ndim", 0) != 3:
        return False
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return False
    kind = str(box.get("kind") or "")
    if boss_active and recent_ice_hit and kind == "boss_hold" and allow_blind_boss_hold:
        return True
    if require_ice_hit and not recent_ice_hit:
        return False
    if float(box.get("flowMag", 0.0) or 0.0) >= 1.35:
        return False

    ax = int(round(float(box.get("aimX", box.get("x", 0) + box.get("w", 0) * 0.5))))
    ay = int(round(float(box.get("aimY", box.get("y", 0) + box.get("h", 0) * 0.5))))
    if kind != "boss_hold":
        if not prev_tracks:
            return False
        cur_x = float(box.get("cx", box.get("aimX", ax)))
        cur_y = float(box.get("cy", box.get("aimY", ay)))
        tid = box.get("trackId")
        prev_pt: Optional[Tuple[float, float]] = None
        if isinstance(prev_tracks, dict):
            if tid is not None and tid in prev_tracks:
                val = prev_tracks[tid]
                if isinstance(val, dict):
                    prev_pt = (
                        float(val.get("cx", val.get("aimX", 0.0))),
                        float(val.get("cy", val.get("aimY", 0.0))),
                    )
                elif isinstance(val, (tuple, list)) and len(val) >= 2:
                    prev_pt = (float(val[0]), float(val[1]))
        else:
            if tid is not None:
                for t in prev_tracks:
                    if isinstance(t, dict) and t.get("trackId", t.get("id")) == tid:
                        prev_pt = (
                            float(t.get("cx", t.get("aimX", t.get("x", 0) + t.get("w", 0) * 0.5))),
                            float(t.get("cy", t.get("aimY", t.get("y", 0) + t.get("h", 0) * 0.5))),
                        )
                        break
            if prev_pt is None and (
                tid is None or tid == -1 or all(isinstance(t, (tuple, list)) for t in prev_tracks)
            ):
                best_d = 36.0
                exp_x, exp_y = cur_x - float(bg_dx), cur_y - float(bg_dy)
                for t in prev_tracks:
                    if isinstance(t, dict):
                        px = float(t.get("cx", t.get("aimX", t.get("x", 0) + t.get("w", 0) * 0.5)))
                        py = float(t.get("cy", t.get("aimY", t.get("y", 0) + t.get("h", 0) * 0.5)))
                    elif isinstance(t, (tuple, list)) and len(t) >= 2:
                        px, py = float(t[0]), float(t[1])
                    else:
                        continue
                    d = math.hypot(px - exp_x, py - exp_y)
                    if d < best_d:
                        best_d = d
                        prev_pt = (px, py)
        if prev_pt is None:
            return False
        disp = math.hypot(cur_x - (prev_pt[0] + float(bg_dx)), cur_y - (prev_pt[1] + float(bg_dy)))
        if disp > 3.2:
            return False

    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if kind == "hp_bar":
        by = int(box.get("y", ay))
        x0 = max(0, ax - 22)
        x1 = min(w, ax + 22)
        y0 = max(0, by + 4)
        y1 = min(h, by + 52)
    else:
        bx = int(box.get("x", 0))
        by = int(box.get("y", 0))
        bw = max(1, int(box.get("w", 0)))
        bh = max(1, int(box.get("h", 0)))
        pad_x = int(bw * 0.15) if bw >= 18 else 0
        pad_y = int(bh * 0.15) if bh >= 18 else 0
        x0 = max(0, bx + pad_x)
        x1 = min(w, bx + bw - pad_x)
        y0 = max(0, by + pad_y)
        y1 = min(h, by + bh - pad_y)
    if x1 <= x0 or y1 <= y0:
        return False

    roi_bgr = img[y0:y1, x0:x1]
    roi_hsv = hsv[y0:y1, x0:x1]
    if roi_bgr.size == 0 or roi_hsv.size == 0:
        return False
    hsv_mask = cv2.inRange(roi_hsv, (82, 25, 125), (118, 235, 255))
    b_ch = roi_bgr[:, :, 0].astype(np.int16)
    r_ch = roi_bgr[:, :, 2].astype(np.int16)
    ice_mask = (hsv_mask > 0) & ((b_ch - r_ch) >= 16)
    if float(np.count_nonzero(ice_mask)) / float(ice_mask.size) < 0.085:
        return False

    wall_roi = _slice_tab_wall_roi(tab_walls, x0, y0, x1, y1, w, h, tab_roi_offset)
    if wall_roi is None and tab_walls is None:
        px0, py0 = max(0, x0 - 24), max(0, y0 - 24)
        px1, py1 = min(w, x1 + 24), min(h, y1 + 24)
        local_walls, _ = extract_tab_minimap_walls_bgr(img[py0:py1, px0:px1], px0, py0, w, h)
        if local_walls.shape[:2] == (py1 - py0, px1 - px0) and cv2.countNonZero(local_walls) > 0:
            dilated = cv2.dilate((local_walls > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
            wall_roi = dilated[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
    if wall_roi is not None:
        ice_mask &= (wall_roi == 0)

    # 탭 지도 파란 윤곽선이나 포털 아이콘 테두리 같은 1~2px 얇은 선형 윤곽은 서리 덩어리에서 제외합니다.
    ice_u8 = ice_mask.astype(np.uint8)
    core = cv2.dilate(cv2.erode(ice_u8, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
    local_density = cv2.boxFilter(ice_u8.astype(np.float32), -1, (7, 7), normalize=True)
    thin_outline = (ice_u8 > 0) & (core == 0) & (local_density < 0.36)
    ice_mask &= ~thin_outline

    ice_ratio = float(np.count_nonzero(ice_mask)) / float(ice_mask.size)
    return ice_ratio >= 0.085


_KIND_ATTACK_PRIO = {"hp_bar": 0, "motion": 1, "boss_hold": 2}


def _is_boss_grade_box(box: Dict[str, Any]) -> bool:
    return bool(
        "bossTitle" in box
        or box.get("largeBody")
        or (box.get("barPixels") or 0) >= 105
    )


def _attack_box_priority_key(box: Dict[str, Any]) -> Tuple[int, int, int]:
    tier = (
        0 if "bossTitle" in box
        else 1 if (box.get("largeBody") or (box.get("barPixels") or 0) >= 105)
        else 2 if box.get("bossHold")
        else 3
    )
    return (
        tier,
        0 if box.get("frozen") else 1,
        _KIND_ATTACK_PRIO.get(str(box.get("kind")), 9),
    )


def select_attack_box(raw_boxes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [
        box for box in raw_boxes
        if box.get("kind") in ("hp_bar", "motion", "boss_hold", "hover")
        and box.get("confirmed", True)
        and box.get("attackAllowed", True)
        and str(box.get("state") or "").upper() not in ("DISCOVERED", "CANDIDATE", "OCCLUDED", "LOST", "DYING_SUSPECT", "DEAD_CONFIRMED")
        and not box.get("misses")
    ]
    if not valid:
        return None
    return min(valid, key=_attack_box_priority_key)


def _point_hits_hazard(px: float, py: float, raw_hazards: List[Dict[str, Any]], margin: int = 14) -> bool:
    for hz in raw_hazards:
        if "outline" in hz:
            if cv2.pointPolygonTest(hz["outline"], (float(px), float(py)), True) >= -margin:
                return True
            continue
        if (hz["x"] - margin <= px <= hz["x"] + hz["w"] + margin) and (
            hz["y"] - margin <= py <= hz["y"] + hz["h"] + margin
        ):
            return True
    return False


def adjust_move_point_avoiding_hazards(
    ix: int,
    iy: int,
    raw_hazards: List[Dict[str, Any]],
    w: int,
    h: int,
    margin: int = 14,
) -> Tuple[int, int]:
    """이동/회전 클릭 후보 좌표가 위험 사각형(AOE/PROJ/PRED)과 겹치면 안전 방향으로 자동 보정."""
    if not raw_hazards or w <= 0 or h <= 0:
        return int(ix), int(iy)
    cx, cy = w * 0.50, h * 0.47
    mid_x, mid_y = 0.5 * (cx + ix), 0.5 * (cy + iy)
    if (not _point_hits_hazard(ix, iy, raw_hazards, margin)) and (
        not _point_hits_hazard(mid_x, mid_y, raw_hazards, margin // 2)
    ):
        return int(ix), int(iy)

    base_ang = math.atan2(iy - cy, ix - cx)
    step = max(min(w, h) * 0.20, math.hypot(ix - cx, iy - cy))
    best_pt: Tuple[int, int] = (int(ix), int(iy))
    best_clear = -1.0

    for deg in (45, -45, 90, -90, 135, -135, 180):
        ang = base_ang + math.radians(deg)
        cand_x = int(max(w * 0.11, min(w * 0.89, cx + math.cos(ang) * step)))
        cand_y = int(max(h * 0.14, min(h * 0.76, cy + math.sin(ang) * step)))
        c_mid_x, c_mid_y = 0.5 * (cx + cand_x), 0.5 * (cy + cand_y)
        if (not _point_hits_hazard(cand_x, cand_y, raw_hazards, margin)) and (
            not _point_hits_hazard(c_mid_x, c_mid_y, raw_hazards, margin // 2)
        ):
            return cand_x, cand_y
        min_d = min(math.hypot(cand_x - hz["cx"], cand_y - hz["cy"]) for hz in raw_hazards)
        if min_d > best_clear:
            best_clear = min_d
            best_pt = (cand_x, cand_y)
    return best_pt


def img_hazard_to_screen_box(raw_hz: Dict[str, Any], shot: Dict[str, Any]) -> Dict[str, Any]:
    """이미지 좌표계 위험/예상 공격 박스를 실제 가상 화면 좌표(px)로 변환."""
    sx0, sy0 = img_to_screen_xy(int(raw_hz["x"]), int(raw_hz["y"]), shot)
    sx1, sy1 = img_to_screen_xy(int(raw_hz["x"]) + int(raw_hz["w"]), int(raw_hz["y"]) + int(raw_hz["h"]), shot)
    scx, scy = img_to_screen_xy(int(raw_hz["cx"]), int(raw_hz["cy"]), shot)
    out: Dict[str, Any] = {
        "x": sx0,
        "y": sy0,
        "w": max(6, sx1 - sx0),
        "h": max(6, sy1 - sy0),
        "cx": scx,
        "cy": scy,
        "kind": str(raw_hz.get("kind") or "aoe"),
    }
    if "fromX" in raw_hz and "fromY" in raw_hz:
        fx, fy = img_to_screen_xy(int(raw_hz["fromX"]), int(raw_hz["fromY"]), shot)
        out["fromX"] = fx
        out["fromY"] = fy
    return out


def detect_my_attack_effects_bgr(
    img_bgr: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    hsv: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """플레이어 얼음 화살/얼음 전령 폭발·투사체 영역(MY_ATK)을 이미지 좌표 박스로 추출 (회피 제외, 표시 전용).

    MORPH_OPEN(5x5)으로 두께 1~4px의 얇은 전체맵(Tab) 파란 벽선을 먼저 제거해 실제 넓은 얼음 폭발만 추출합니다.
    """
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return []
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.extractChannel(img_bgr, 0)
    red = cv2.extractChannel(img_bgr, 2)
    ice_blue = cv2.bitwise_and(cv2.inRange(blue, 155, 255), cv2.inRange(cv2.subtract(blue, red), 28, 255))
    bright_flash = cv2.inRange(hsv, (0, 0, 220), (180, 85, 255))
    raw_fx = cv2.bitwise_or(ice_blue, bright_flash)
    fx_mask = cv2.morphologyEx(raw_fx, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    valid = np.zeros((h, w), dtype=np.uint8)
    valid[int(h * 0.06):int(h * 0.78), int(w * 0.04):int(w * 0.96)] = 255
    valid[:int(h * 0.16), :int(w * 0.16)] = 0
    valid[int(h * 0.12):int(h * 0.50), :int(w * 0.18)] = 0
    valid[:int(h * 0.45), int(w * 0.78):] = 0
    if ignore_mask is not None and ignore_mask.shape[:2] == (h, w):
        cv2.subtract(valid, ignore_mask, valid)
    mask = cv2.bitwise_and(fx_mask, valid)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(90, int(w * h * 0.00035))
    max_area = int(w * h * 0.18)
    rects: List[Tuple[float, Dict[str, Any]]] = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        rects.append((area, {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "kind": "my_atk"}))
    rects.sort(key=lambda item: item[0], reverse=True)
    return [r for _, r in rects[:8]]


def img_rect_to_screen_rect(raw_rect: Dict[str, Any], shot: Dict[str, Any]) -> Dict[str, Any]:
    """이미지 좌표 사각형을 실제 가상 화면 좌표(px) 사각형으로 변환."""
    sx0, sy0 = img_to_screen_xy(int(raw_rect["x"]), int(raw_rect["y"]), shot)
    sx1, sy1 = img_to_screen_xy(int(raw_rect["x"]) + int(raw_rect["w"]), int(raw_rect["y"]) + int(raw_rect["h"]), shot)
    return {
        "x": sx0,
        "y": sy0,
        "w": max(6, sx1 - sx0),
        "h": max(6, sy1 - sy0),
    }


def build_nav_debug_payload(
    shot: Dict[str, Any],
    nav_info: Optional[Dict[str, Any]],
    move_xy_img: Optional[Tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """BFS 이동 경로·목표 프론티어·클릭 이동점·차단 방향을 가상 화면 좌표 navDebug 페이로드로 변환합니다."""
    if not isinstance(nav_info, dict):
        return None
    path_pts = []
    for ix, iy in nav_info.get("pathImg") or []:
        sx, sy = img_to_screen_xy(int(ix), int(iy), shot)
        path_pts.append({"x": sx, "y": sy})
    goal_obj = None
    g_raw = nav_info.get("goalImg")
    if isinstance(g_raw, (list, tuple)) and len(g_raw) == 2:
        gx, gy = img_to_screen_xy(int(g_raw[0]), int(g_raw[1]), shot)
        goal_obj = {"x": gx, "y": gy}
    goal_proj_obj = None
    gp_raw = nav_info.get("goalProjectedImg")
    if isinstance(gp_raw, (list, tuple)) and len(gp_raw) == 2:
        px_g, py_g = img_to_screen_xy(int(gp_raw[0]), int(gp_raw[1]), shot)
        goal_proj_obj = {"x": px_g, "y": py_g}
    world_goal_obj = None
    wg_raw = nav_info.get("worldGoal")
    if isinstance(wg_raw, (list, tuple)) and len(wg_raw) == 2:
        world_goal_obj = {"x": int(wg_raw[0]), "y": int(wg_raw[1])}
    route_end_obj = None
    re_raw = nav_info.get("routeEndImg")
    if isinstance(re_raw, (list, tuple)) and len(re_raw) == 2:
        rx_e, ry_e = img_to_screen_xy(int(re_raw[0]), int(re_raw[1]), shot)
        route_end_obj = {"x": rx_e, "y": ry_e}
    move_obj = None
    if isinstance(move_xy_img, (list, tuple)) and len(move_xy_img) == 2:
        mx, my = img_to_screen_xy(int(move_xy_img[0]), int(move_xy_img[1]), shot)
        move_obj = {"x": mx, "y": my}
    return {
        "path": path_pts,
        "goal": goal_obj,
        "goalProjected": goal_proj_obj,
        "goalClamped": bool(nav_info.get("goalClamped", False)),
        "worldGoal": world_goal_obj,
        "destinationId": nav_info.get("destinationId"),
        "alignmentStatus": str(nav_info.get("alignmentStatus") or "local"),
        "routeEnd": route_end_obj,
        "movePoint": move_obj,
        "blockedDirs": [str(d) for d in (nav_info.get("blockedDirs") or [])],
        "zone": str(nav_info.get("zone") or ""),
        "goalText": str(nav_info.get("goalText") or ""),
        "matchedGoalText": str(nav_info.get("matchedGoalText") or ""),
        "goalCodePath": str(nav_info.get("goalCodePath") or ""),
    }


def write_debug_boxes(
    boxes: List[Dict[str, Any]],
    active_aim: Optional[Dict[str, Any]],
    mode: str,
    detected_monsters: int,
    hazards: Optional[List[Dict[str, Any]]] = None,
    my_attacks: Optional[List[Dict[str, Any]]] = None,
    nav_debug: Optional[Dict[str, Any]] = None,
    misbehavior: Optional[str] = None,
    zone: str = "",
    goal_text: str = "",
    ts: Optional[float] = None,
    stuck_count: int = 0,
    boss_pattern: Optional[Dict[str, Any]] = None,
    game_frame: Optional[Dict[str, Any]] = None,
    frame_id: Optional[int] = None,
    rmb_state: Optional[str] = None,
    worker_confirmed: Optional[bool] = None,
    stop_reason: Optional[str] = None,
    align_ok: Optional[bool] = None,
) -> bool:
    """실시간 디버그 오버레이용 박스·위험·예상공격·내 공격·이동 경로(reflex_debug_boxes.json)를 고속 기록."""
    from .frame_cache import debug_game_frame

    payload: Dict[str, Any] = {
        "ts": float(ts if ts is not None else time.time()),
        "mode": str(mode),
        "detectedMonsters": int(detected_monsters),
        "frozenTargets": sum(1 for b in boxes if b.get("frozen")),
        "markedTargets": sum(1 for b in boxes if b.get("marked")),
        "stuckCount": int(stuck_count),
        "bossPattern": boss_pattern,
        "gameFrame": debug_game_frame(BASE_DIR, game_frame),
        "boxes": boxes,
        "hazards": list(hazards) if hazards else [],
        "myAttacks": list(my_attacks) if my_attacks else [],
        "activeAim": active_aim if detected_monsters > 0 else None,
        "navDebug": nav_debug if str(mode) == "MOVE" else None,
        "zone": str(zone or ""),
        "goalText": str(goal_text or ""),
    }
    if frame_id is not None:
        payload["frameId"] = int(frame_id)
    if rmb_state is not None:
        payload["rmbState"] = str(rmb_state)
    if worker_confirmed is not None:
        payload["workerConfirmed"] = bool(worker_confirmed)
    if stop_reason:
        payload["stopReason"] = str(stop_reason)
    if align_ok is not None:
        payload["alignOk"] = bool(align_ok)
    if misbehavior:
        payload["misbehavior"] = str(misbehavior)
    return write_json_safe(DEBUG_BOXES_FILE, payload)


def foreground_game_hwnd() -> int:
    if os.name != "nt":
        return 0
    user32 = ctypes.windll.user32
    user32.FindWindowW.restype = ctypes.wintypes.HWND
    user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
    hwnd = user32.FindWindowW(None, "Path of Exile 2")
    if not hwnd or hwnd != user32.GetForegroundWindow() or user32.IsIconic(ctypes.wintypes.HWND(hwnd)):
        return 0
    return int(hwnd)


def game_window_matches(shot: Dict[str, Any]) -> bool:
    hwnd = foreground_game_hwnd()
    if not hwnd or shot.get("cropFallback") or hwnd != shot.get("gameHwnd"):
        return False
    rect = ctypes.wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(ctypes.wintypes.HWND(hwnd), ctypes.byref(rect)):
        return False
    return (rect.left, rect.top, rect.right-rect.left, rect.bottom-rect.top) == tuple(
        shot.get(k) for k in ("cropX", "cropY", "cropWidth", "cropHeight")
    )


_live_slots = cycle(range(12))


def _native_frames():
    from .game_frames import GameFrames
    return GameFrames(foreground_game_hwnd, _next_frame_id)


def _preview_cache():
    from .frame_cache import FrameCache
    return FrameCache(BASE_DIR / "live_capture_cache")


def _validate_native_frame(shot, img):
    if STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot):
        return shot, None, None, "LOADING_SAFE_PAUSE"
    return _validate_game_frame(shot, img)


def capture_game_frame(live=False, secondary=False):
    hwnd = foreground_game_hwnd()
    if not hwnd:
        return {"ok": False, "error": "GAME_NOT_FOREGROUND"}, None, None, "LOADING_SAFE_PAUSE"
    params = {"hwnd": hwnd, "maxWidth": 960, "quality": 90, "inline": False}
    if live:
        params["savePath"] = str(BASE_DIR / "reflex_live_frames" / f"frame_{next(_live_slots)}.jpg")
    capture_start = time.monotonic()
    shot = call_worker("capture_secondary", params, timeout=1.10) if secondary else call_worker("screenshot", params, timeout=1.10)
    shot["captureStart"] = capture_start
    shot["scanTime"] = time.monotonic()
    shot["gameHwnd"] = hwnd
    shot["frameId"] = _next_frame_id()
    if not shot.get("ok") or not shot.get("path") or not game_window_matches(shot):
        return shot, None, None, "LOADING_SAFE_PAUSE"
    return _validate_game_frame(shot, cv2.imread(shot["path"]), live)


def _validate_game_frame(shot, img, live=True):
    if img is None or img.shape[:2] != (shot.get("imageHeight"), shot.get("imageWidth")):
        return shot, None, None, "LOADING_SAFE_PAUSE"
    if not is_active_ingame_hud_bgr(img):
        if live:
            from ui_header_detector import detect_ui_headers
            if detect_ui_headers(img).visible_panels:
                return shot, None, None, "UI_OPEN_SAFE_PAUSE"
        return shot, img, None, "LOADING_SAFE_PAUSE"
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if detect_any_ui_panel_open_bgr(img, hsv):
        return shot, None, None, "UI_OPEN_SAFE_PAUSE"
    return shot, img, hsv, ""


def _zones_for_frame(img, hsv, goal):
    avoid = goal.get("avoidBoxes")
    points = goal.get("goalPoints")
    if avoid and (goal.get("goalProfile") or {}).get("questInteraction"):
        target = quest_interaction(img, hsv, goal)
        if target:
            # Promote only the exact matched OCR box before constructing masks.
            if not any(p[:2] == target[:2] for p in points or ()):
                points = [*(points or ()), target]
            avoid = [b for b in avoid if (b.get("cx"), b.get("cy"), normalize_ko_text(b.get("label"))) != target]
    return build_interaction_zones_bgr(img, points, avoid,
                                       goal.get("currentZone", ""), goal.get("goalText", ""), hsv)


def _map_step(nav, center, point):
    scale = .08 if nav.get("atlasGuidance") else nav.get("mapScale", 1.)
    return (round(center[0]+(point[0]-center[0])*scale), round(center[1]+(point[1]-center[1])*scale))


def _clear_segment(start, end, mask, offset=(0, 0)):
    x, y = start
    ex, ey = end
    x0, x1 = min(x, ex), max(x, ex) + 1
    y0, y1 = min(y, ey), max(y, ey) + 1
    if x0 < offset[0] or y0 < offset[1] or x1 > offset[0]+mask.shape[1] or y1 > offset[1]+mask.shape[0]:
        return False
    line = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.line(line, (x-x0, y-y0), (ex-x0, ey-y0), 255, 1, cv2.LINE_4)
    cv2.line(line, (x-x0, y-y0), (ex-x0, ey-y0), 255, 1, cv2.LINE_8)
    line[y-y0, x-x0] = 0
    return not cv2.countNonZero(line & mask[y0-offset[1]:y1-offset[1], x0-offset[0]:x1-offset[0]])


def ambient_label_motion(gray, box):
    if box.get("kind") != "motion":
        return False

    if box.get("aimX") is None or box.get("aimY") is None:
        return False

    h, w = gray.shape
    ax, ay = int(box["aimX"]), int(box["aimY"])
    if not (0 <= ax < w and 0 <= ay < h):
        return False

    x0 = max(0, ax - int(w * 0.13))
    x1 = min(w, ax + int(w * 0.13) + 1)
    y1 = min(h, ay + int(h * 0.14) + 1)
    roi = gray[ay:y1, x0:x1]
    if roi.size == 0:
        return False

    dark = cv2.inRange(roi, 0, 35)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(3, int(w * 0.009) | 1), max(3, int(h * 0.012) | 1)),
    )
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (0.014 * h <= bh <= 0.053 * h):
            continue
        if not (0.036 * w <= bw <= 0.22 * w):
            continue
        if not (2.2 <= bw / bh <= 12):
            continue
        if abs(x0 + x + bw * 0.5 - ax) > 0.8 * bw:
            continue
        if y > 5.5 * bh:
            continue
        if cv2.contourArea(contour) < 0.70 * bw * bh:
            continue

        band = roi[y:y + bh, x:x + bw]
        bright = band > 90
        ratio = np.count_nonzero(bright) / band.size
        if not (0.025 <= ratio <= 0.55):
            continue

        transitions = np.count_nonzero(bright[:, 1:] != bright[:, :-1])
        if transitions >= 0.6 * bw:
            return True

    return False


def attack_marker(zones, point):
    mask = getattr(zones, "attack_mask", None)
    if mask is None:
        mask = getattr(zones, "waypoint_mask", None)
    if mask is None:
        return False
    x, y = map(int,point)
    return not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]) or bool(mask[y,x])


def hover_target(frame, shot, zones, bar, previous, now):
    if bar is None or bar[0] != 'rare' or not bar[1] > 0:
        return None, None

    try:
        cx = float(shot['cursorX'])
        cy = float(shot['cursorY'])
        crop_x = float(shot['cropX'])
        crop_y = float(shot['cropY'])
        crop_w = float(shot['cropWidth'])
        crop_h = float(shot['cropHeight'])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, None

    if not all(math.isfinite(v) for v in (cx, cy, crop_x, crop_y, crop_w, crop_h)):
        return None, None
    if crop_w <= 0 or crop_h <= 0:
        return None, None

    nx = (cx - crop_x) / crop_w
    ny = (cy - crop_y) / crop_h
    if not (0 <= nx < 1 and 0 <= ny < 1):
        return None, None

    h, w = frame.shape[:2]
    x = min(w-1,round(nx * w))
    y = min(h-1,round(ny * h))

    if (_is_in_hud_mask(nx, ny)
            or attack_marker(zones, (x, y))
            or zones.forbidden[y, x]
            or ground_label_at(frame, (x, y))):
        return None, None

    obs = (now, x, y, bar[2])
    if previous is None:
        return None, obs

    t, px, py, mask = previous
    if not (0 < now - t < 0.65):
        return None, obs
    if math.hypot(x - px, y - py) > 6:
        return None, obs
    if not same_title(bar, mask):
        return None, obs

    return dict(
        kind='hover',
        x=x-8,
        y=y-10,
        w=16,
        h=20,
        aimX=x,
        aimY=y,
        trackId=-77,
        confirmed=True,
        misses=0,
        attackAllowed=True,
        state='ALIVE_CONFIRMED',
        hoverTitle=bar[2],
        hits=2,
    ), obs


def _map_priority(box):
    if _is_boss_grade_box(box) or box.get("markLocked") or box.get("kind") == "boss_hold":
        return 3
    if box.get("mapTemplate"):
        return 1
    return 0 if (box.get("kind") in ("hp_bar", "hover") or box.get("outlineVerified")
                 or box.get("damageConfirmed")) else 2


def _hybrid_order(boxes):
    from itertools import groupby

    def rank(b):
        return (_map_priority(b), _attack_box_priority_key(b), bool(b.get("bodySearch")))

    return [b for _, peers in groupby(boxes, rank)
            for b in sorted(peers, key=lambda item: not item.get("aiMatch"))]


def _hybrid_hint(frame, zones, points):
    for x, y in points:
        if _map_point(frame, zones, (x, y)):
            return dict(kind="motion", mapTemplate=True, aiOnly=True, trackId=-200000-y*960-x,
                        aimX=x, aimY=y, x=x-12, y=y-12, w=24, h=24)


def _hybrid_feedback(detector, stats, box, reply):
    if not box or not box.get("aiOnly"):
        return
    accepted = bool(reply.get("ok") and box.get("aiFresh"))
    if accepted or reply.get("error") == "NO_HOVER_OUTLINE":
        detector.feedback((box["aimX"], box["aimY"]), accepted)
        stats["aiHoverAccepted" if accepted else "aiHoverRejected"] += 1


def _map_point(frame, zones, point):
    h, w = frame.shape[:2]
    x, y = point
    return (24 <= x <= w-24 and 90 <= y <= min(460, h-28) and not _is_in_hud_mask(x/w, y/h)
            and math.dist(point, (w*.5, h*.47)) > h*.07
            and not zones.forbidden[y, x] and not attack_marker(zones, point)
            and not ground_label_at(frame, point))


_outline_log_times = {}


def _outline_event(stage, **fields):
    now = time.monotonic()
    if now - _outline_log_times.get(stage, -float("inf")) >= 1:
        _outline_log_times[stage] = now
        log_event("agent", "cursor_outline", stage=stage, **fields)


def _outline_safe(zones, point, frame=None):
    h, w = zones.forbidden.shape
    x, y = point
    return (0 <= x < w and 0 <= y < h and not _is_in_hud_mask(x/w, y/h)
            and math.dist(point, (w*.5, h*.47)) > h*.07
            and not zones.forbidden[y, x] and not attack_marker(zones, point)
            and (frame is None or not ground_label_at(frame, point)))


def _cursor_outline(frame, zones, cursor, boxes, bar, volley, tracker, audit, now):
    if not _outline_safe(zones, cursor, frame):
        return
    unique = bool(bar and bar[0] == "boss")
    center = outline_center(frame, cursor, unique)
    if center is None and not red_outline(frame, cursor):
        return
    _outline_event("recognized", cursor=cursor, center=center)
    center = center or cursor
    if not _outline_safe(zones, center, frame):
        return
    for point in {cursor, center}:
        if ((tracker and (tracker._is_dead_hp_zone(*point, now) or tracker._is_suppressed_zone(*point, now)))
                or (audit and audit.is_corpse_suppressed(point, now))):
            return
    nearby = [b for b in boxes if b.get("kind") in ("hp_bar", "motion", "hover")
              and min(math.dist(p, (b["aimX"], b["aimY"])) for p in (center, cursor)) < 30]
    bars = [b for b in nearby if b["kind"] == "hp_bar"]
    if len(bars) > 1:
        return
    for b in bars or nearby:
        if (not select_attack_box([b]) or not _is_attack_eligible(b, volley, audit, now)[0]
                or b.get("stale") or b.get("dead") or b.get("finalShot")):
            return
    if bars:
        original = bars[0]
        if not _outline_safe(zones, (original["aimX"], original["aimY"]), frame):
            return
        body = dict(original, outlineVerified=True, hoverCursor=cursor)
        boxes[:] = [body] + [b for b in boxes if b is not original]
    else:
        ax, ay = center
        resumed = volley.active and getattr(volley, "outline_lock", False) and math.dist(cursor, volley.aim) < 6
        body = dict(trackId=volley.target if resumed else -81, kind="motion",
                    x=min(ax-30, cursor[0]), y=min(ay-40, cursor[1]),
                    w=60, h=80, aimX=ax, aimY=ay, confirmed=True, hits=2, misses=0,
                    attackAllowed=True, state="ALIVE_CONFIRMED", marked=False, frozen=False,
                    outlineVerified=True, hoverCursor=cursor)
        body["w"] = max(ax+30, cursor[0]+1) - body["x"]
        body["h"] = max(ay+40, cursor[1]+1) - body["y"]
        _inherit_outline(body, boxes, acquire=not volley.active)
        if unique and (not resumed or volley.boss_lock):
            body["bossTitle"] = bar[2]
        boxes[:] = [body] + [b for b in boxes if b["trackId"] != body["trackId"]]
    _outline_event("acquired", target=body["trackId"], kind=body["kind"], cursor=cursor)
    return body


def _prefer_cursor(ordered, current):
    for i, candidate in enumerate(ordered):
        if candidate.get("frozen") or candidate.get("rollRelock") or candidate.get("rollPrediction"):
            break
        if (candidate.get("trackId") == current["trackId"] and candidate.get("outlineVerified")
                and candidate.get("hoverCursor") == current["hoverCursor"]):
            return [candidate, *ordered[:i], *ordered[i+1:]]
    return ordered


def _fresh_cursor(shot, sx, sy):
    stamp = shot.get("scanTime")
    return (isinstance(stamp, (int, float)) and 0 <= time.monotonic()-stamp <= .150
            and (shot.get("cursorX"), shot.get("cursorY")) == (sx, sy))


def _ready_cursor_click(scan, shot, sx, sy, guard):
    if scan is None or "frameId" not in shot or not _fresh_cursor(shot, sx, sy):
        return None
    fresh = scan.next_attack_frame(shot["frameId"], timeout=.055, after=shot["scanTime"])
    if fresh is None or fresh[0].get("frameId", -1) <= shot["frameId"]:
        return {"ok": False, "error": "SCAN_FRAME_TIMEOUT"}
    if not _fresh_cursor(fresh[0], sx, sy) or fresh[0]["scanTime"] <= shot["scanTime"]:
        return {"ok": False, "error": "CURSOR_CHANGED"}
    return guard("click", dict(x=sx, y=sy, button="right", holdMs=14, aimed=True),
                 hover_retry=fresh, stationary=True)


def _hover_outline_matches(frame, aim, box):
    if red_outline(frame, aim):
        return True
    if box.get("mapTemplate") or box.get("aiOnly"):
        return False
    if box.get("bodySearch"):
        if outline_center(frame, aim, True) is None:
            return False
        bar = special_bar(frame)
        return bool(bar and bar[0] == "boss" and bar[1] > 0 and same_title(bar, box.get("bossTitle")))
    return outline_center(frame, aim, bool(special_bar(frame))) is not None


def _first_map_sample(local, box, volley):
    return bool(local and local.enabled and box and _map_priority(box) != 3
                and not box.get("mapTemplate") and not box.get("finalShot")
                and not getattr(volley, "active", False))


class _MapTargets:
    """Own the area lifetime. Only the input path sees these transient hints."""
    def __init__(self, memory, stats):
        self.memory, self.stats = memory, stats
        self.identity = None
        self.enabled = False
        stats.update(mapMonsterCount=0, mapMonsterOffers=0, mapTemplateAccepted=0)

    def scope(self, goal, invalid=False):
        zone = goal.get("currentZone") or ""
        key = goal.get("instanceKey") or ""
        seed = goal.get("instanceSeed")
        identity = (zone, key, seed)
        changed = bool(invalid or goal.get("zoneChanged") or goal.get("instanceChanged")
                       or (self.identity is not None and identity != self.identity))
        self.identity = identity
        if seed not in (None, "") and key.split(":")[-1] != str(seed):
            key = f"{key}:{seed}" if key else str(seed)
        self.memory.scope(zone, key, changed=changed)
        self.enabled = bool(zone and key and not invalid and not _is_town_or_camp_zone(zone))
        self.stats["mapMonsterCount"] = self.memory.count
        if changed:
            self.stats["mapTemplateAccepted"] = 0
        return changed

    def hints(self, frame, zones, boxes, now):
        if not self.enabled or STOP_FLAG.exists() or PAUSE_FLAG.exists():
            return []
        result = []
        for raw in self.memory.candidates(frame, now, zones.forbidden):
            if raw.get("kind") != "motion" or not raw.get("mapTemplate"):
                continue
            point = int(raw["aimX"]), int(raw["aimY"])
            if not _map_point(frame, zones, point):
                continue
            if any(math.dist(point, (b["aimX"], b["aimY"])) <= max(20, b.get("w", 0)*.5)
                   for b in (*boxes, *result)):
                continue
            # Do not inherit proof, labels or sample data from a match.
            hint = {k: int(raw[k]) for k in ("x", "y", "w", "h")}
            hint.update(kind="motion", mapTemplate=True, aimX=point[0], aimY=point[1],
                        trackId=raw.get("trackId", -90000-len(result)), attackAllowed=True)
            result.append(hint)
        self.stats["mapTemplateAccepted"] = len(result)
        return result

    def on_target(self, frame, shot, zones, aim):
        return (self.enabled and not shot.get("emergencyStopped")
                and not STOP_FLAG.exists() and not PAUSE_FLAG.exists()
                and "cursorX" in shot and "cursorY" in shot
                and math.dist((shot["cursorX"], shot["cursorY"]), img_to_screen_xy(*aim, shot)) <= 4
                and _map_point(frame, zones, aim) and red_outline(frame, aim))

    def observe(self, frame, shot, zones, box, aim, now):
        if (not self.enabled or not box or _map_priority(box) == 3 or box.get("finalShot")
                or box.get("mapTemplate") or not self.on_target(frame, shot, zones, aim)):
            return
        from .map_monsters import _header
        bar = special_bar(frame)
        if (frame.shape == (576, 960, 3) and _header(frame, bar) is not None
                and self.memory.offer(frame, aim, bar, now) is True):
            self.stats["mapMonsterOffers"] += 1


def _aim_for_target(boxes, zones):
    h, w = zones.forbidden.shape
    for box in boxes:
        if not select_attack_box([box]) or attack_marker(zones, (box["aimX"], box["aimY"])):
            continue
        if box.get("hoverCursor") and box.get("outlineVerified"):
            if not _outline_safe(zones, box["hoverCursor"]) or box.get("stale") or box.get("dead"):
                continue
            _outline_event("selected", target=box.get("trackId"), cursor=box["hoverCursor"])
            return box,box["hoverCursor"]
        if box["kind"]=="hover" or box.get("rollRelock") or box.get("mapTemplate") or box.get("bodySearch"):
            return box,(box["aimX"],box["aimY"])
        for _ in range(8):
            x, y = sample_aim_point_in_box(box)
            if 0 <= x < w and 0 <= y < h and not _is_in_hud_mask(x/w, y/h) and not attack_marker(zones, (x,y)):
                return box, (x, y)
    return None, None


def damaged_bar(box, hits, shift):
    if box.get("kind") != "hp_bar":
        return None

    required = ("barLeft", "barTop", "barPixels", "aimX", "aimY", "w")
    if any(box.get(key) is None for key in required):
        return None

    dx, dy = shift
    left = box["barLeft"] + dx
    top = box["barTop"] + dy
    aim_x = box["aimX"] + dx
    aim_y = box["aimY"] + dy

    candidates = []
    for hit in hits:
        if hit.get("kind") != "hp_bar":
            continue
        if any(hit.get(key) is None for key in ("barLeft", "barTop", "barPixels", "aimX", "aimY")):
            continue
        if not hit["barPixels"] > 0:
            continue
        if not abs(hit["barLeft"] - left) <= 15:
            continue
        if not abs(hit["barTop"] - top) <= 8:
            continue
        if not math.hypot(hit["aimX"] - aim_x, hit["aimY"] - aim_y) <= box["w"]:
            continue

        candidates.append(hit)
        if len(candidates) > 1:
            return None

    if len(candidates) != 1:
        return None

    hit = candidates[0]
    if not box["barPixels"] - hit["barPixels"] > 6:
        return None
    if abs(hit["barLeft"] - left) > 9:
        return None
    if abs(hit["barTop"] - top) > 5:
        return None

    return hit


def lost_hold_aim(volley, boxes, now, frame_shape, zones):
    if not volley.active:
        return None

    box = volley.last_box
    if not isinstance(box, dict) or box.get("kind") != "hp_bar":
        return None
    if not box.get("barPixels") or box.get("misses") or not box.get("attackAllowed", True):
        return None

    aim = volley.aim
    if not isinstance(aim, (tuple, list)) or len(aim) != 2:
        return None

    if any(b.get("trackId") == volley.target for b in boxes):
        return None

    if volley.last_seen is None or not 0 <= now - volley.last_seen <= 0.55:
        return None

    h, w = frame_shape[:2]
    x, y = aim
    if not (0 <= x < w and 0 <= y < h):
        return None
    if zones.forbidden[int(y), int(x)]:
        return None

    return {**box, "finalShot": True}, aim


def finish_pending_shot(action, event, params, box, age, volley, skills):
    if not skills or not isinstance(params, dict) or not isinstance(box, dict):
        return False
    return bool(
        action == "RMB"
        and event == "click"
        and params.get("button", "right") == "right"
        and skills.role(action) == "primary"
        and isinstance(age, (int, float))
        and 0 <= age <= 0.55
        and not getattr(volley, "active", False)
        and (
            box.get("kind") == "hp_bar"
            or (
                box.get("kind") == "motion"
                and (box.get("hits") or 0) >= 2
            )
        )
        and box.get("misses", 0) == 0
        and box.get("attackAllowed", True)
        and not box.get("bossHold", False)
    )


def reacquire_bar(box,hits,shift):
    if box.get("kind")!="hp_bar" or not box.get("barPixels") or "bossTitle" in box:
        return None
    damaged = damaged_bar(box,hits,shift)
    if damaged is not None:
        return damaged
    expected=box["aimX"]+shift[0],box["aimY"]+shift[1]
    radius=max(28,min(68,round(box["w"]*1.3)))
    nearby=[b for b in hits if b.get("kind")=="hp_bar" and b.get("barPixels") and
            math.dist(expected,(b["aimX"],b["aimY"]))<=radius and
            abs((b.get("barPixels") or 0)-box["barPixels"])<=6]
    if not nearby:
        return None
    if len(nearby)==1:
        return nearby[0]
    def cost(b):
        return math.dist(expected,(b["aimX"],b["aimY"]))+abs((b.get("barPixels") or 0)-box["barPixels"])*1.5
    ranked=sorted(nearby,key=cost)
    if cost(ranked[1])-cost(ranked[0])>=8.0:
        return ranked[0]
    return None


def _match_motion_template(before, current, box, shift=(0.0, 0.0)):
    ch, cw = current.shape[:2]
    bh_img, bw_img = before.shape[:2]
    x0 = max(0, min(bw_img - 1, int(box["x"])))
    y0 = max(0, min(bh_img - 1, int(box["y"])))
    bw = max(8, min(bw_img - x0, int(box["w"])))
    bh = max(8, min(bh_img - y0, int(box["h"])))
    if bw < 8 or bh < 8:
        return None
    before_g = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY) if before.ndim == 3 else before
    current_g = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY) if current.ndim == 3 else current
    template = before_g[y0:y0 + bh, x0:x0 + bw]
    if template.size == 0 or float(np.std(template)) < 2.0:
        return None
    vx = max(-18.0, min(18.0, float(box.get("vx", 0.0))))
    vy = max(-18.0, min(18.0, float(box.get("vy", 0.0))))
    exp_dx = float(shift[0]) + vx
    exp_dy = float(shift[1]) + vy
    pad = max(24, min(68, int(round(max(bw, bh) * 0.65 + math.hypot(exp_dx, exp_dy) * 0.5))))
    cx0 = max(0, int(round(x0 + exp_dx)) - pad)
    cy0 = max(0, int(round(y0 + exp_dy)) - pad)
    cx1 = min(cw, int(round(x0 + exp_dx)) + bw + pad)
    cy1 = min(ch, int(round(y0 + exp_dy)) + bh + pad)
    if cx1 - cx0 < bw or cy1 - cy0 < bh:
        return None
    area = current_g[cy0:cy1, cx0:cx1]
    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED))
    return float(score), int(cx0 + dx), int(cy0 + dy), bw, bh


def rigid_background_match(before, current, box, exp_dx, exp_dy):
    if before is None or current is None:
        return False
    if before.ndim != 3 or current.ndim != 3:
        return False
    if before.shape[2] != 3 or current.shape[2] != 3:
        return False

    x, y, w, h = map(int, (box["x"],box["y"],box["w"],box["h"]))
    bh, bw = before.shape[:2]
    ch, cw = current.shape[:2]

    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(bw, x + w), min(bh, y + h)
    w, h = x1 - x0, y1 - y0
    if w < 16 or h < 20 or w > cw or h > ch:
        return False
    if not np.isfinite(exp_dx) or not np.isfinite(exp_dy):
        return False

    radius = int(ch * 0.08)
    cx, cy = x0 + exp_dx, y0 + exp_dy
    sx = max(0, int(np.ceil(cx - radius)))
    sy = max(0, int(np.ceil(cy - radius)))
    ex = min(cw - w, int(np.floor(cx + radius)))
    ey = min(ch - h, int(np.floor(cy + radius)))
    if sx > ex or sy > ey:
        return False

    patch = cv2.cvtColor(before[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if patch.std() <= 5:
        return False

    search = cv2.cvtColor(
        current[sy:ey + h, sx:ex + w], cv2.COLOR_BGR2GRAY
    )
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(scores)
    if not np.isfinite(score) or score < 0.84:
        return False

    mx, my = location
    matched = search[my:my + h, mx:mx + w]
    error = cv2.absdiff(patch, matched)
    if np.median(error) >= 12:
        return False

    stable = 0
    for top, bottom in ((0, h // 2), (h // 2, h)):
        for left, right in ((0, w // 2), (w // 2, w)):
            a = patch[top:bottom, left:right]
            b = matched[top:bottom, left:right]
            if a.std() <= 5 or b.std() <= 5:
                continue
            corr = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]
            if corr >= 0.80 and np.median(error[top:bottom, left:right]) < 12:
                stable += 1

    return stable >= 3


def _has_motion_foreground_change(
    before: np.ndarray,
    current: np.ndarray,
    box: Dict[str, Any],
    exp_dx: float,
    exp_dy: float,
    bg_mag: float,
) -> bool:
    """카메라 이동 보정 후 대상 영역에 실제 전경 변화가 있는지 검사해 정지 사체 오인을 차단합니다."""
    if bg_mag >= 2.5 and box.get("largeBody") and rigid_background_match(before, current, box, exp_dx, exp_dy):
        return False
    ch, cw = current.shape[:2]
    bh_img, bw_img = before.shape[:2]
    x0 = max(0, min(bw_img - 1, int(box["x"])))
    y0 = max(0, min(bh_img - 1, int(box["y"])))
    rw = max(8, min(bw_img - x0, int(box["w"])))
    rh = max(8, min(bh_img - y0, int(box["h"])))
    sx0 = max(0, min(cw - rw, int(round(x0 + float(exp_dx)))))
    sy0 = max(0, min(ch - rh, int(round(y0 + float(exp_dy)))))
    roi_b = before[y0:y0 + rh, x0:x0 + rw]
    roi_c = current[sy0:sy0 + rh, sx0:sx0 + rw]
    if roi_b.shape == roi_c.shape and roi_b.size > 0:
        if float(np.mean(cv2.absdiff(roi_b, roi_c) >= 15)) >= 0.05:
            return True
    if bg_mag < 3.0:
        uy0, ux0 = max(0, box["y"]), max(0, box["x"])
        ub = before[uy0:box["y"] + box["h"], ux0:box["x"] + box["w"]]
        uc = current[uy0:box["y"] + box["h"], ux0:box["x"] + box["w"]]
        if ub.shape == uc.shape and ub.size > 0 and float(np.mean(cv2.absdiff(ub, uc) >= 18)) >= 0.08:
            return True
    return False


def reacquire_motion(before, current, hsv, zones, box, shift):
    if box.get("kind") != "motion" or box.get("bossHold") or "bossTitle" in box:
        return None
    ch, cw = current.shape[:2]
    exp_x = float(box.get("aimX", box["x"] + box["w"] * 0.5)) + float(shift[0])
    exp_y = float(box.get("aimY", box["y"] + box["h"] * 0.5)) + float(shift[1])
    _, hits = detect_monsters_with_boxes_bgr(current, zones.waypoint_mask, hsv=hsv)
    hp_radius = max(34.0, min(78.0, max(float(box["w"]), float(box["h"])) * 1.1))
    hp_near = [
        b for b in hits
        if b.get("kind") == "hp_bar" and math.dist((exp_x, exp_y), (b["aimX"], b["aimY"])) <= hp_radius
    ]
    if hp_near:
        hp_near.sort(key=lambda b: math.dist((exp_x, exp_y), (b["aimX"], b["aimY"])))
        return hp_near[0]
    matched = _match_motion_template(before, current, box, shift=shift)
    if matched is None:
        return None
    score, bx, by, bw, bh = matched
    bg_mag = math.hypot(float(shift[0]), float(shift[1]))
    min_score = 0.45 if (box.get("largeBody") or bg_mag >= 6.0) else 0.52
    if score < min_score:
        return None
    if not (box.get("frozen") or box.get("damageConfirmed")):
        if not _has_motion_foreground_change(before, current, box, float(shift[0]), float(shift[1]), bg_mag):
            return None
    ax = max(0, min(cw - 1, bx + bw // 2))
    ay = max(0, min(ch - 1, by + bh // 2))
    if _is_in_hud_mask(ax / float(cw), ay / float(ch)):
        return None
    return {
        "x": bx, "y": by, "w": bw, "h": bh,
        "kind": "motion", "aimX": ax, "aimY": ay,
    }


def _current_target_present(before, current, hsv, zones, box, aim):
    x, y = aim
    if box["kind"] == "hover":
        return same_title(special_bar(current),box.get("hoverTitle")) and not ground_label_at(current,aim)
    if box["kind"] == "boss_hold":
        current_bar = special_bar(current)
        if not detect_top_boss_bar_bgr(current) and not (current_bar and current_bar[0] == "boss"):
            return False
        if box.get("bossTitle") is not None:
            if current_bar is not None and not same_title(current_bar, box["bossTitle"]):
                return False
        return True
    if box["kind"] == "hp_bar":
        _, hits = detect_monsters_with_boxes_bgr(current, zones.waypoint_mask, hsv=hsv)
        return any(b["x"]-8 <= x <= b["x"]+b["w"]+8 and b["y"]-10 <= y <= b["y"]+b["h"]+10 for b in hits)
    if "bossTitle" in box:
        if not same_title(special_bar(current),box["bossTitle"]):
            return False
        if box.get("confirmed") and box.get("hits",0) >= 2:
            match = _match_motion_template(before,current,box)
            if match:
                score,bx,by,bw,bh = match
                if score >= .75 and bx <= x < bx+bw and by <= y < by+bh:
                    return True
    _, hits = detect_monsters_with_boxes_bgr(current, zones.waypoint_mask, hsv=hsv)
    if any(b["x"] - 10 <= x <= b["x"] + b["w"] + 10 and b["y"] - 12 <= y <= b["y"] + b["h"] + 12 for b in hits):
        return True
    shift = estimate_background_shift_vec(before, current)[:2]
    matched = _match_motion_template(before, current, box, shift=shift)
    if matched is None:
        return False
    score, bx, by, bw, bh = matched
    bg_mag = math.hypot(float(shift[0]), float(shift[1]))
    min_score = 0.48 if (box.get("largeBody") or bg_mag >= 6.0) else 0.56
    if score >= min_score and bx - 4 <= x <= bx + bw + 4 and by - 4 <= y <= by + bh + 4:
        if box.get("frozen") or box.get("damageConfirmed") or (before is current and box.get("reacquired")):
            return True
        return _has_motion_foreground_change(before, current, box, float(shift[0]), float(shift[1]), bg_mag)
    if bg_mag < 3.0 and score >= 0.42 and bx - 4 <= x <= bx + bw + 4 and by - 4 <= y <= by + bh + 4:
        return _has_motion_foreground_change(before, current, box, 0.0, 0.0, bg_mag)
    return False


def _surrounding_enemies(boxes, w, h):
    center = (w*.5, h*.47)
    nearby = [(b["aimX"], b["aimY"]) for b in boxes if b["kind"] == "hp_bar" and
              not b.get("misses") and math.dist(center, (b["aimX"], b["aimY"])) < h*.245]
    if len(nearby) < 3:
        return []
    if len(nearby) >= 5 and sum(math.dist(center, p) < h*.18 for p in nearby) >= 2:
        return nearby
    angles = sorted(math.atan2(y-center[1], x-center[0]) for x, y in nearby)
    gaps = [b-a for a, b in zip(angles, angles[1:]+[angles[0]+math.tau])]
    return nearby if max(gaps) < math.radians(205) else []


def _pack_exit_score(group, center, point, h):
    if not group or min(math.dist(point, p) for p in group) < h*.085:
        return 0
    dx, dy = point[0]-center[0], point[1]-center[1]
    size = math.hypot(dx, dy)
    return min(math.hypot(x-center[0]-dx*k, y-center[1]-dy*k)
               for x,y in group for k in (0.3, 0.55, 0.8, 1.0)) / size


def _verify_escape(analysis, frame, hsv, zones, point, dt):
    h, w = frame.shape[:2]
    center = round(w*0.50), round(h*0.47)
    if dt > 0.45 or not _escape_floor_score(hsv,zones,center,point,poison=analysis.danger.kind=="poison"):
        return False
    observed = detect_attack_cues(hsv, zones.waypoint_mask if zones.waypoints else None)
    threat = analysis.danger
    hp, boxes = detect_monsters_with_boxes_bgr(frame, zones.waypoint_mask, hsv=hsv)
    if any(b["x"] <= point[0] <= b["x"]+b["w"] and b["y"] <= point[1] <= b["y"]+b["h"] for b in boxes):
        return False
    if threat.kind == "charge" and any(t[3] for t in hp):
        near = min(boxes, key=lambda b: math.dist((b["aimX"], b["aimY"]), threat.center))
        observed.extend(charge_cues([dict(near, trackId=threat.track_id)]))
    shift = estimate_background_shift_vec(cv2.extractChannel(analysis.hsv, 2), cv2.extractChannel(hsv, 2))
    current = predict_attacks(observed, analysis.patterns, dt, w, h, shift[:2])
    if threat.kind != "surrounded":
        fresh = current or threat
        if fresh is not threat:
            fresh.boss_position = getattr(threat, "boss_position", None)
            fresh.last_away = getattr(threat, "last_away", None)
        boss = next((b for b in boxes if not b.get("misses") and _is_boss_grade_box(b)), None)
        if boss:
            fresh.boss_position = boss["aimX"], boss["aimY"]
        mode, axis, _ = roll_axis(fresh, center)
        if mode != roll_axis(threat, center)[0]:
            return False
        if axis is None:
            if mode == "lateral":
                return False
        else:
            dx, dy = point[0]-center[0], point[1]-center[1]
            projection = dx*math.cos(axis)+dy*math.sin(axis)
            if (abs(projection) > 1 if mode == "lateral" else projection <= 0):
                return False
    if threat.kind=="windup":
        if not same_title(special_bar(frame),getattr(threat,"title",None)):
            return False
        return _escape_clearance(observed+[threat],center,point,h*.038)>0
    if threat.kind == "surrounded":
        group = _surrounding_enemies(boxes, w, h)
        return bool(_pack_exit_score(group, center, point, h) > .08 and
                    _escape_clearance(observed, center, point, h*.038) > 0)
    if current is None:
        low_hp_poison = threat.kind=="poison" and .03<estimate_hp_mp_ratio_bgr(frame)[0]<.59
        if not low_hp_poison and (threat.forecast is None or not any(np.array_equal(c.outline, threat.outline) for c in observed)):
            return False
        observed.append(threat)
    return _escape_clearance(observed, center, point, h*0.038) > 0


def detect_ground_loot_label_candidates_bgr(
    img_bgr: np.ndarray,
    zones: Optional[InteractionZones] = None,
) -> List[Tuple[int, int, int, int]]:
    """전투 직후 바닥 전리품 이름표 후보가 화면에 존재하는지 가볍게 탐지."""
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 200:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    r = max(4, round(h * 0.0105))
    center = cv2.dilate(gray, np.ones((3, 5), np.uint8))
    line = np.zeros_like(gray)
    line[r:-r] = ((gray[:-2*r] < 61) & (gray[2*r:] < 61) & (center[r:-r] > 78)) * 255
    line = cv2.morphologyEx(line, cv2.MORPH_CLOSE, np.ones((1, 10), np.uint8))
    line = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((1, max(16, round(w * 0.02))), np.uint8))
    found: List[Tuple[int, int, int, int]] = []

    def _allowed(cx: float, cy: float) -> bool:
        if not (.08 * w < cx < .74 * w and .14 * h < cy < .75 * h):
            return False
        if cx < w * 0.39 and cy > h * 0.65:
            return False
        if _is_in_hud_mask(cx / float(w), cy / float(h)):
            return False
        if zones is not None and zones.forbidden[min(h - 1, max(0, int(cy))), min(w - 1, max(0, int(cx)))]:
            return False
        return True

    for c in cv2.findContours(line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        cy = y + bh // 2
        cx = x + bw // 2
        if not (w * .026 <= bw < w * .22 and bh <= r + 4) or not _allowed(cx, cy):
            continue
        top = max(0, cy - r)
        bot = min(h - 1, cy + r)
        mid = gray[top + 2:max(top + 3, bot - 1), x:x + bw]
        edges = gray[[top, min(h - 1, top + 1), max(0, bot - 1), bot], x:x + bw]
        lit = mid > 80
        if (edges < 61).mean() < .88 or not .1 < lit.mean() < .78 or lit.any(axis=0).mean() < .50:
            continue
        if np.count_nonzero(lit[:, 1:] != lit[:, :-1]) < bw * 1.10:
            continue
        found.append((x, top, bw, bot - top + 1))

    left, top_roi = round(.02 * w), round(.12 * h)
    crop = gray[top_roi:round(.78 * h), left:round(.74 * w)]
    edges_canny = cv2.morphologyEx(cv2.Canny(crop, 36, 85), cv2.MORPH_CLOSE, np.ones((2, 3), np.uint8))
    for c in cv2.findContours(edges_canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        x, y = x + left, y + top_roi
        cx, cy = x + bw / 2, y + bh / 2
        if not (.026 * w <= bw < .22 * w and 10 <= bh <= 24) or not _allowed(cx, cy):
            continue
        if cv2.contourArea(c) < bw * bh * .61:
            continue
        patch = gray[y + 2:y + bh - 2, x + 3:x + bw - 3].astype(np.int16)
        if patch.size == 0:
            continue
        fg = np.abs(patch - np.median(patch)) > 37
        if not .07 < fg.mean() < .55 or np.count_nonzero(fg[:, 1:] != fg[:, :-1]) < bw * .85:
            continue
        if not any(abs(cx - u - a / 2) < max(a, bw) * .40 and abs(cy - v - b / 2) < max(b, bh) * .50 for u, v, a, b in found):
            found.append((x, y, bw, bh))
    return found


def pick_nearest_ground_loot_point(
    img_bgr: np.ndarray,
    zones: Optional[InteractionZones] = None,
) -> Optional[Tuple[int, int]]:
    """비금지 안전 영역 내 화면 중앙에서 가장 가까운 바닥 전리품 이름표 중심 좌표 (cx, cy) 반환."""
    cands = detect_ground_loot_label_candidates_bgr(img_bgr, zones)
    if not cands:
        return None
    h, w = img_bgr.shape[:2]
    cx0, cy0 = w * 0.50, h * 0.47
    best_pt: Optional[Tuple[int, int]] = None
    best_dist = float("inf")
    for x, y, bw, bh in cands:
        cx = int(round(x + bw * 0.5))
        cy = int(round(y + bh * 0.5))
        if zones is not None:
            fy = min(h - 1, max(0, cy))
            fx = min(w - 1, max(0, cx))
            if zones.forbidden[fy, fx] or zones.waypoint_mask[fy, fx]:
                continue
        d = math.hypot(cx - cx0, cy - cy0)
        if d < best_dist:
            best_dist = d
            best_pt = (cx, cy)
    return best_pt


def boss_reapproach_point(
    analysis: FrameAnalysis,
    vision: "ReflexVision",
    boss_bar: Any,
    hp: float,
    now: float,
    w: int,
    h: int,
) -> Optional[Tuple[int, int]]:
    """상단 보스 체력바가 활성인 상태에서 보스가 화면 밖으로 벗어나면 마지막 관측 방향으로 재접근 좌표를 반환."""
    if not (boss_bar and boss_bar[0] == "boss"):
        return None
    if analysis.boxes or analysis.danger is not None or hp < 0.45:
        return None
    if vision.last_boss_seen_vec is None or (now - vision.last_boss_seen_ts) > 8.0:
        return None
    dx, dy = vision.last_boss_seen_vec
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    ux, uy = dx / length, dy / length
    nav = analysis.navigation or {}
    cx, cy = nav.get("originImg") or (round(w * 0.5), round(h * 0.47))
    base_angle = math.atan2(uy, ux)
    for ratio in (0.28, 0.22, 0.16):
        for deg in (0, 20, -20, 40, -40):
            if ratio == 0.28 and deg == 0:
                px = round(cx + ux * h * ratio)
                py = round(cy + uy * h * ratio)
            else:
                ang = base_angle + math.radians(deg)
                px = round(cx + math.cos(ang) * h * ratio)
                py = round(cy + math.sin(ang) * h * ratio)
            if 4 <= px < w - 4 and 4 <= py < h - 4 and safe_move_point(analysis, (px, py)):
                return (px, py)
    return None


def ground_label_gray(frame, point):
    if frame is None or point is None or frame.size == 0:
        return None
    if frame.ndim != 3 or frame.shape[2] != 3:
        return None

    x, y = point
    x, y = int(x), int(y)
    height, width = frame.shape[:2]

    if x < 32 or y < 17 or x + 33 > width or y + 18 > height:
        return None

    return cv2.cvtColor(frame[y-17:y+18, x-32:x+33], cv2.COLOR_BGR2GRAY)


def waypoint_destination(frame, point):
    """Check the actual steering frame, including the pad below a sign."""
    x,y=point
    h,w=frame.shape[:2]
    scale=h/576
    r=max(1,round(44*scale))
    crop=frame[max(0,y-round(118*scale)):y+round(24*scale),max(0,x-r):x+r+1]
    if not crop.size:
        return True
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    for key,feature in _label_features().items():
        if key.partition("_")[0] not in ("waypoint","checkpoint"):
            continue
        if scale!=1:
            feature=cv2.resize(feature,None,fx=scale,fy=scale)
        if all(a>=b for a,b in zip(gray.shape,feature.shape)):
            if cv2.minMaxLoc(cv2.matchTemplate(gray,feature,cv2.TM_CCOEFF_NORMED))[1]>=.68:
                return True
    pad=frame[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
    hsv=cv2.cvtColor(pad,cv2.COLOR_BGR2HSV)
    blue=cv2.inRange(hsv,(94,85,110),(130,255,255))
    center=(x-max(0,x-r),y-max(0,y-r))
    # Exposure can wash out the disk and leave only disconnected blue arcs.
    # Require bright pixels around the click itself to spare adjacent routes.
    bright=cv2.inRange(hsv,(0,0,220),(179,65,255))
    if cv2.countNonZero(bright)>=300*scale**2:
        dy,dx=np.ogrid[:pad.shape[0],:pad.shape[1]]
        dist2=(dx-center[0])**2+(dy-center[1])**2
        core=dist2<=(18*scale)**2
        rim=(dist2>=(20*scale)**2)&(dist2<=r*r)
        if (np.count_nonzero(bright[core])>=300*scale**2 and
                np.count_nonzero(blue[rim])>=120*scale**2):
            return True
    if cv2.countNonZero(blue)<420*scale**2:
        return False
    return any(cv2.contourArea(c)>=300*scale**2 and
               cv2.pointPolygonTest(c,center,True)>=-10*scale
               for c in cv2.findContours(cv2.morphologyEx(blue,cv2.MORPH_CLOSE,
                   np.ones((5,5),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0])


def ground_label_at(frame,point):
    value = ground_label_gray(frame,point)
    if value is None:
        return True
    for row in range(3,21):
        band=value[row:row+13]
        for col in (2,17,32):
            patch=band[:,col:col+31]
            lit=patch[2:11]>75
            if (patch[[0,1,-2,-1]]<61).mean()>.92 and .08<lit.mean()<.72:
                tr=int(np.count_nonzero(lit[:,1:]!=lit[:,:-1]))
                if tr>=54:
                    return True
                if tr>=31:
                    bg=patch[2:11][~lit]
                    if bg.size and float(np.median(bg))<=16.0:
                        return True
    return False


def extend_move(frame,analysis,point):
    nav=analysis.navigation
    if not point or nav["goalKind"] in ("label","gold","boss_chase") or analysis.boxes or analysis.hazards or analysis.patterns:
        return point
    cx,cy=nav["originImg"]
    dx,dy=point[0]-cx,point[1]-cy
    length=math.hypot(dx,dy)
    h,w=frame.shape[:2]
    if length<h*.06:
        return point
    ux,uy=dx/length,dy/length
    limit=w*.44
    if ux>1e-6:
        limit=min(limit,(w*.94-cx)/ux)
    elif ux<-1e-6:
        limit=min(limit,(cx-w*.06)/(-ux))
    if uy>1e-6:
        limit=min(limit,(h*.77-cy)/uy)
    elif uy<-1e-6:
        limit=min(limit,(cy-h*.13)/(-uy))
    if nav.get("directRoute") and length>=limit-24:
        return point
    route=nav.get("atlasPath") if nav.get("atlasGuidance") else nav.get("pathImg")
    if route and len(route)>=2:
        scale=.08 if nav.get("atlasGuidance") else nav.get("mapScale",1.)
        limit=min(limit,math.dist((cx,cy),route[-1])/scale)
        for x,y in route[1:]:
            if abs((x-cx)*dy-(y-cy)*dx)>length*max(3,h*.04*scale):
                limit=min(limit,math.dist((cx,cy),(x,y))/scale)
                break
    best=point
    for distance in range(round(length)+12,round(limit)+1,12):
        aim=(round(cx+dx*distance/length),round(cy+dy*distance/length))
        if not safe_move_point(analysis,aim) or ground_label_at(frame,aim):
            break
        best=aim
    return best


def _is_town_or_camp_zone(zone_name: str) -> bool:
    low = (zone_name or "").strip().lower()
    if not low:
        return False
    return any(k in low for k in ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout"))


def _town_preferred_exit_vector(zone_name: str) -> Tuple[float, float]:
    from .poe2_quest_goal_matcher import _load_zone_catalog, normalize_ko_text
    entry = _load_zone_catalog().get(normalize_ko_text(zone_name))
    if isinstance(entry, dict) and entry.get("nav_angle_deg") is not None:
        rad = math.radians(float(entry["nav_angle_deg"]))
        return math.cos(rad), math.sin(rad)
    return 0.0, -1.0


def detect_tab_exit_pins_bgr(img_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> List[Tuple[float, float, int]]:
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    x0, x1, y0, y1 = _map_bounds(w, h)
    orange = cv2.inRange(hsv[y0:y1, x0:x1], (6, 155, 160), (19, 255, 255))
    n_cc, _, stats_cc, centroids = cv2.connectedComponentsWithStats(orange)
    pins: List[Tuple[float, float, int]] = []
    for cid in range(1, n_cc):
        _, _, cw, ch, area = stats_cc[cid]
        if not (10 <= int(area) <= 72 and 3 <= int(cw) <= 10 and 3 <= int(ch) <= 10):
            continue
        px = float(centroids[cid][0] + x0)
        py = float(centroids[cid][1] + y0)
        if _is_in_hud_mask(px / float(w), py / float(h)):
            continue
        pins.append((px, py, int(area)))
    return pins


def _is_quest_exit_hud_blocked(nx: float, ny: float) -> bool:
    return (
        ny > 0.80
        or ny < 0.018
        or (nx < 0.22 and ny > 0.71)
        or (nx > 0.82 and ny > 0.71)
        or (nx > 0.72 and ny < 0.36)
        or (nx < 0.06 and 0.14 <= ny <= 0.50)
    )


InteractionScope = namedtuple("InteractionScope", "zone instance seed quest stage seq objective name")


def interaction_scope(goal):
    profile = goal.get("goalProfile") or {}
    return InteractionScope(
        goal.get("currentZone"), goal.get("instanceKey"), goal.get("instanceSeed"),
        goal.get("questName") or profile.get("questName"),
        goal.get("questStageId") or goal.get("confirmedStageId") or goal.get("stageId"),
        goal.get("stageSeq"), normalize_ko_text(goal.get("questObjective")), profile.get("questInteraction"))


def interaction_transition(old, new, goal):
    if (goal.get("farmingMode") or goal.get("zoneChanged") or goal.get("instanceChanged")
            or old[:4] != new[:4] or not old.stage or not new.stage or old.stage == new.stage
            or not new.objective or old.objective == new.objective):
        return False
    if old.quest:
        return True
    # The viewport tracker has no quest title. Require a known objective pair.
    if old.zone != "독액 지하실":
        return False
    if old.name == "시체" and old.objective.endswith(("조사", "조사하기", "살펴보기")):
        return new.name == "시체약병" and goal.get("actionKind") == "collect"
    return (old.name == "시체약병" and goal.get("actionKind") == "deliver"
            and bool(re.fullmatch(r"(?:서비|세르비)에게시체약병(?:을)?(?:반납|전달)(?:하기)?", new.objective)))


def interaction_allowed(analysis, manual, emergency):
    return not (manual or emergency or analysis.danger is not None or analysis.boxes
                or analysis.patterns or analysis.hazards)


def quest_interaction(frame, hsv, goal):
    profile = goal.get("goalProfile") or {}
    name = profile.get("questInteraction")
    zone = goal.get("currentZone")
    if (not name or not zone or profile.get("currentZone") != zone or goal.get("farmingMode")
            or _is_town_or_camp_zone(zone) or goal.get("instanceChanged") or goal.get("zoneChanged")
            or field_interaction_target(goal.get("questObjective"), zone) != name
            or (goal.get("rawQuestOcr") and field_interaction_target(goal["rawQuestOcr"], zone) != name)):
        return None
    h, w = frame.shape[:2]
    candidates = list(goal.get("goalPoints") or ())
    candidates.extend((b["cx"], b["cy"], b.get("label")) for b in goal.get("avoidBoxes") or ()
                      if "cx" in b and "cy" in b and normalize_ko_text(b.get("label")) == name)
    for x, y, text in candidates:
        if (normalize_ko_text(text) != name or classify_label_target(text, profile) != "goal"
                or not (0 <= x < w and 0 <= y < h) or _is_in_hud_mask(x/w, y/h)
                or _is_quest_exit_hud_blocked(x/w, y/h)):
            continue
        markers = list(detect_zone_portal_exits_bgr(frame, hsv))
        markers.extend((u, v) for u, v, _ in goal.get("portalPoints") or ())
        if any(math.hypot(x-u, y-v) <= w*.075 for u, v in markers):
            continue
        for bx, by, bw, bh in extract_dark_label_boxes_bgr(frame):
            if bx <= x < bx+bw and by <= y < by+bh and _has_dark_label_band(frame, bx, by, bw, bh):
                return x, y, name
    return None


class InteractionAttempts:
    def __init__(self):
        self.pending = None
        self.absent_since = None
        self.retry_at = 0.
        self.key = None

    def observe(self, goal, target, now):
        key = interaction_scope(goal)
        changed = key != self.key or goal.get("farmingMode") or goal.get("zoneChanged") or goal.get("instanceChanged")
        if target:
            self.absent_since = None
        elif self.absent_since is None:
            self.absent_since = now
        lost = self.absent_since is not None and now - self.absent_since >= 1.5
        if self.pending and (changed or lost or now >= self.retry_at):
            old = self.pending
            # Only a confirmed successor in the same instance is evidence.
            verified = interaction_transition(old, key, goal)
            log_event("audit", "quest_interaction_verified" if verified else "quest_interaction_unresolved",
                      scope=old, current=key, visible=bool(target))
            self.pending = None
        if changed or lost:
            self.retry_at = 0.
        self.key = key
        return bool(target and now >= self.retry_at)

    def issued(self, now, reply):
        accepted = bool(reply.get("ok") and not reply.get("emergencyStopped") and not reply.get("pause"))
        self.retry_at = now + (4. if accepted else 1.)
        if accepted:
            self.pending = self.key
        log_event("audit", "quest_interaction_issued" if accepted else "quest_interaction_blocked",
                  scope=self.key, reason=reply.get("error") or reply.get("pause"))


def _verified_exit_name(goal):
    profile = goal.get("goalProfile") or {}
    name = normalize_ko_text(profile.get("goalSummary"))
    if (not name or profile.get("questInteraction") or profile.get("fieldTalk")
            or not allowed_exit(name, goal)):
        return ""
    hop = profile.get("routeHop")
    target = normalize_ko_text(goal.get("goalText", name))
    if not hop:
        return name if target == name else ""
    objective = goal.get("questObjective", profile.get("questObjective", ""))
    if (normalize_ko_text(hop) != name
            or normalize_ko_text(profile.get("questObjective", objective)) != normalize_ko_text(objective)):
        return ""
    destination = _destination(objective)
    if not destination:
        return name if target == name else ""
    if (target == normalize_ko_text(destination)
            and _hop(_place(goal["currentZone"]), destination) == hop):
        return name
    return ""


def town_destination(goal):
    return _verified_exit_name(goal) if _is_town_or_camp_zone(goal.get("currentZone")) else ""


class TownGate:
    def __init__(self):
        self.scope = None
        self.steps = self.attempts = 0
        self.until = 0
        self.pending = False

    def observe(self, goal, now):
        zone = normalize_ko_text(goal.get("currentZone"))
        if not zone:
            return
        scope = (zone, goal.get("instanceKey"), town_destination(goal))
        result = None
        if self.pending and zone != self.scope[0]:
            result = "confirmed" if zone == self.scope[2] else "wrong_zone"
        elif self.pending and now >= self.until:
            result = "timeout"
        if result:
            log_event("audit", "town_exit_"+result, zone=zone, expected=self.scope[2])
            self.pending = False
        if scope != self.scope:
            self.steps = self.attempts = 0
            self.until = 0
            self.pending = False
            self.scope = scope
        return result

    def ready(self, now):
        return bool(self.scope and self.scope[2] and self.attempts < 3 and now >= self.until)

    def approach(self, fresh_pin):
        if not fresh_pin or self.steps >= 24 or self.attempts:
            return False
        self.steps += 1
        return True

    def issued(self, now, accepted):
        self.attempts += 1
        self.pending = accepted
        self.until = now + (5 if accepted else 1)


def _field_sign_still_safe(frame, hsv, zones, goal, latest):
    return (bool(latest.get("worldSigns"))
            and interaction_scope(latest) == interaction_scope(goal)
            and (latest.get("goalProfile") or {}).get("routeHop") == goal["goalProfile"]["routeHop"]
            and not detect_monsters_with_boxes_bgr(frame, zones.waypoint_mask, hsv=hsv)[1]
            and not detect_danger_hazards_bgr(frame, ignore_mask=zones.waypoint_mask, hsv=hsv))


def quest_exit(frame,hsv,goal):
    if frame is None or frame.ndim!=3:
        return None
    h,w=frame.shape[:2]
    profile=goal.get("goalProfile") or {}
    if not goal.get("currentZone") or profile.get("currentZone")!=goal["currentZone"]:
        return None
    town = _is_town_or_camp_zone(goal["currentZone"])
    # Tracker.step already rechecks the OCR glyph patch on this frame.
    # A failed recheck must not fall through to a cached goal point.
    if town or (profile.get("routeHop") and (goal.get("worldSigns") or goal.get("worldSignObserved"))):
        name = _verified_exit_name(goal)
        signs = goal.get("worldSigns") or []
        if (not name or len(signs) != 1 or goal.get("zoneChanged") or goal.get("instanceChanged")
                or goal.get("navigationPaused")):
            return None
        x, y, text = signs[0]
        if (not (0 <= x < w and 0 <= y < h)
                or normalize_ko_text(text) != name or _is_quest_exit_hud_blocked(x/w, y/h)
                or _is_in_hud_mask(x/w, y/h) or waypoint_destination(frame, (x, y))):
            return None
        # A Tab caption sits immediately above its icon. A steering pin above
        # a world plate is not itself a caption or an interaction target.
        markers = detect_zone_portal_exits_bgr(frame, hsv)
        markers.extend((u, v) for u, v, _ in goal.get("portalPoints") or ())
        if any(abs(x-u) <= w*.04 and -h*.01 <= v-y <= h*.06 for u, v in markers):
            return None
        return x, y, name
    labels=[(x,y,text) for x,y,text in goal.get("goalPoints") or []
            if allowed_exit(text,goal) and not _is_quest_exit_hud_blocked(x/w,y/h)]
    if not labels:
        return None
    markers=detect_zone_portal_exits_bgr(frame,hsv) + [(x,y) for x,y,_ in goal.get("portalPoints") or ()]
    dark_boxes=None
    for x,y,text in labels:
        if any(math.hypot(x-u,y-v)<=w*.075 for u,v in markers):
            continue
        nx,ny=x/float(w),y/float(h)
        if 0.018*w<=x<=0.97*w and 0.018*h<=y<=0.80*h and not _is_quest_exit_hud_blocked(nx,ny):
            if dark_boxes is None:
                dark_boxes=extract_dark_label_boxes_bgr(frame)
            for bx,by,bw,bh in dark_boxes:
                if (bx-6)<=x<=(bx+bw+6) and (by-6)<=y<=(by+bh+6) and _has_dark_label_band(frame,bx,by,bw,bh):
                    return x,y,text
    return None


def clear_move_target(frame, analysis, point, prefer_vec: Optional[Tuple[float, float]] = None):
    if not ground_label_at(frame,point):
        return point
    if analysis.navigation.get("temporaryBarrier"):
        return None
    cx,cy=analysis.navigation["originImg"]
    dx,dy=point[0]-cx,point[1]-cy
    turns=[-20,20,-35,35,-50,50]
    if prefer_vec is not None and math.hypot(prefer_vec[0],prefer_vec[1])>1e-6:
        px_v,py_v=prefer_vec
        cross=dx*py_v-dy*px_v
        if cross>0:
            turns=[20,-20,35,-35,50,-50]
    for turn in turns:
        a=math.radians(turn)
        aim=round(cx+dx*math.cos(a)-dy*math.sin(a)),round(cy+dx*math.sin(a)+dy*math.cos(a))
        if safe_move_point(analysis,aim) and not ground_label_at(frame,aim):
            return aim
    return None


class IceVolley:
    def __init__(self):
        self.active=False
        self.locked=False
        self.title=None
        self.target=None
        self.ice_epoch=0
        self._seq=0
        self.cmd_seq=0
        self.release_seq=0
        self._used_gen_seq=False
        self.rmb_state="OFF"
        self.worker_confirmed=True
        self.stop_reason=""

    def sync_seq(self, resp: Optional[Dict[str, Any]]) -> None:
        if not isinstance(resp, dict):
            return
        for key in ("releaseSeq", "cmdSeq"):
            val = resp.get(key)
            if isinstance(val, (int, float)) and int(val) > self._seq:
                self._seq = int(val)
        self.cmd_seq = max(self.cmd_seq, self._seq)
        self.release_seq = max(self.release_seq, self._seq)

    def next_cmd_seq(self) -> int:
        self._seq += 1
        self.cmd_seq = self._seq
        self.release_seq = self._seq
        self._used_gen_seq = True
        return self._seq

    @staticmethod
    def signature(frame):
        if frame is None or frame.shape[:2]!=(576,960):
            return None
        panel=frame[27:43,284:676]
        blue,green,red=cv2.split(panel)
        fill=(cv2.subtract(red,green)>36)&(green<70)
        if np.count_nonzero(fill[:,10:22]) >= 38 or np.count_nonzero(fill[:,103:115]) < 38:
            return None
        letters=cv2.inRange(panel[2:13,119:273],(0,68,107),(255,255,255))
        return letters if cv2.countNonZero(letters)>=18 else None

    def start(self,box,point,now,epoch=0,cmd_seq=0):
        self.active=True
        self.target=box["trackId"]
        self.aim=point
        self.last_box, self.last_seen = dict(box), now
        self.started=self.last_step=now
        self.title=None
        self.last_boss_bar=now
        self.boss_lock=bool(box.get("cursorBoss"))
        self.outline_lock=bool(box.get("outlineVerified") or self.boss_lock)
        self.locked=self.outline_lock
        self.ice_epoch=int(epoch or 0)
        if cmd_seq:
            self._seq=max(self._seq, int(cmd_seq))
            self.cmd_seq=self._seq
            self.release_seq=self._seq
            self._used_gen_seq=True
        self.rmb_state="HELD"
        self.worker_confirmed=True
        self.stop_reason=""

    def sustain_boss(self, bar, now):
        self.locked = False

        if not (
            self.active
            and self.boss_lock
            and self.rmb_state == "HELD"
            and self.worker_confirmed
        ):
            return False

        box = self.last_box or {}
        title = box.get("bossTitle")

        if not isinstance(title, np.ndarray) or title.shape != (11, 352):
            return False

        if (
            getattr(self, "state", None) == "DEAD_CONFIRMED"
            or getattr(self, "death_state", None) == "DEAD_CONFIRMED"
            or getattr(self, "dying", False)
            or box.get("state") == "DEAD_CONFIRMED"
            or box.get("dying", False)
        ):
            return False

        if bar is None:
            last = getattr(self, "last_boss_bar", None)
            self.locked = last is not None and last <= now <= last + 0.35
            return self.locked

        if not isinstance(bar, tuple) or len(bar) < 3 or bar[0] != "boss":
            return False

        hp = bar[1]
        if not isinstance(hp, (int, float, np.integer, np.floating)):
            return False

        if not np.isfinite(hp) or hp <= 0:
            return False

        if not same_title(bar, title):
            return False

        self.last_boss_bar = now
        self.locked = True
        return True


    def matches(self,frame):
        if getattr(self,"boss_lock",False):
            return same_title(special_bar(frame),self.last_box.get("bossTitle"))
        if getattr(self,"outline_lock",False):
            return red_outline(frame,self.aim) or outline_center(frame,self.aim) is not None
        current=self.signature(frame)
        if self.title is None or current is None:
            return False
        return 2*cv2.countNonZero(self.title & current)>=.68*(cv2.countNonZero(self.title)+cv2.countNonZero(current))

    def update(self,frame,box,now):
        if self.active and getattr(self,"boss_lock",False):
            return self.sustain_boss(special_bar(frame),now)
        if self.active and getattr(self,"outline_lock",False):
            if not box or self.rmb_state=="WAIT_REL" or self.target!=box.get("trackId"):
                return False
            if box.get("misses") or not box.get("attackAllowed", True) or box.get("state") in ("LOST","DEAD_CONFIRMED","DYING_SUSPECT","OCCLUDED","CANDIDATE"):
                return False
            self.locked=self.matches(frame) and (box["x"]<=self.aim[0]<box["x"]+box["w"] and box["y"]<=self.aim[1]<box["y"]+box["h"])
            if not self.locked and not self.boss_lock and box.get("kind")=="hp_bar" and box.get("barPixels"):
                self.outline_lock=False
                self.started=now
                return True
            return self.locked
        if (not self.active or self.rmb_state == "WAIT_REL" or not box or box["trackId"]!=self.target
                or box["kind"]!="hp_bar" or box.get("misses") or not box.get("barPixels")
                or not box.get("attackAllowed", True)
                or str(box.get("state") or "").upper() in ("DISCOVERED", "CANDIDATE", "OCCLUDED", "LOST", "DYING_SUSPECT", "DEAD_CONFIRMED")):
            return False
        if self.title is not None:
            self.locked=self.matches(frame)
            return self.locked
        x,y=self.aim
        if not (box["x"]<x<box["x"]+box["w"] and box["y"]<y<box["y"]+box["h"]):
            return False
        self.title=self.signature(frame)
        return self.title is not None or now-self.started<.55

    def reconcile_worker_status(self, status: Dict[str, Any]) -> None:
        self.sync_seq(status)
        if self.rmb_state != "WAIT_REL":
            return
        if status.get("ok") and not status.get("iceHeld"):
            self.rmb_state = "OFF"
            self.worker_confirmed = True
            self.ice_epoch = int(status.get("iceEpoch") or self.ice_epoch)
            return
        try:
            self._seq += 1
            self.cmd_seq = self.release_seq = self._seq
            self._used_gen_seq = True
            rel = call_worker("ice_release", {"releaseSeq": self._seq})
            self.sync_seq(rel)
            if rel.get("ok") and not rel.get("iceHeld"):
                self.rmb_state = "OFF"
                self.worker_confirmed = True
                self.ice_epoch = int(rel.get("iceEpoch") or self.ice_epoch)
        except Exception:
            pass

    def release(self,reason):
        if self.active or self.rmb_state in ("HELD", "WAIT_REL"):
            prev_target = self.target
            prev_started = getattr(self, "started", time.time())
            prev_locked = self.locked
            self._seq += 1
            self.cmd_seq = self.release_seq = self._seq
            rel_params = {"releaseSeq": self._seq} if self._used_gen_seq else {}
            rel_resp = {}
            try:
                rel_resp = call_worker("ice_release", rel_params)
                self.sync_seq(rel_resp)
            except Exception:
                rel_resp = {"ok": False, "error": "WORKER_CALL_ERROR"}
            confirmed = bool(rel_resp.get("ok") and not rel_resp.get("iceHeld"))
            if confirmed:
                self.rmb_state = "OFF"
                self.worker_confirmed = True
                self.ice_epoch = int(rel_resp.get("iceEpoch") or self.ice_epoch)
            else:
                self.rmb_state = "WAIT_REL"
                self.worker_confirmed = False
                self.stop_reason = "worker_release_wait"
            if self.active:
                log_event("agent","ice_release",reason=reason,target=prev_target,
                          durationMs=round((time.time()-prev_started)*1000),locked=prev_locked,
                          workerConfirmed=confirmed,releaseSeq=self._seq)
            self.boss_lock=self.outline_lock=False
            self.active=self.locked=False
            self.target=self.title=None


def path_rejection(expected,origin,step,aim,walls,offset,transit):
    if math.dist(expected,origin)>2:
        return "ORIGIN_CHANGED"
    if not _clear_segment(origin,step,walls,offset):
        return "PATH_BLOCKED"
    if not _clear_segment(origin,aim,transit):
        return "TRANSIT_BLOCKED"
    return None


def measure_snipe_bow_flash_bgr(
    frame: Optional[np.ndarray],
    aim_xy: Optional[Tuple[int, int]] = None,
) -> float:
    """활끝(Snipe 절정 타이밍) 고휘도 백색·청백색·금백색 섬광 에너지를 [0, ~1.5] 정규화 점수로 측정합니다."""
    if frame is None or frame.size == 0 or frame.ndim < 3:
        return 0.0
    h, w = frame.shape[:2]
    cx, cy = w * 0.50, h * 0.47
    if aim_xy is not None:
        dx, dy = float(aim_xy[0]) - cx, float(aim_xy[1]) - cy
        dist = math.hypot(dx, dy)
    else:
        dx, dy, dist = 1.0, 0.0, 1.0
    ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
    bx = round(cx + ux * (w * 0.032))
    by = round(cy + uy * (h * 0.052))
    r = max(18, round(min(w, h) * 0.045))
    x0, x1 = max(0, bx - r), min(w, bx + r + 1)
    y0, y1 = max(0, by - r), min(h, by + r + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    core_mask = (v_ch >= 225) & (
        (s_ch <= 105)
        | ((h_ch >= 78) & (h_ch <= 122))
        | ((h_ch >= 12) & (h_ch <= 38))
    )
    if not np.any(core_mask):
        return 0.0
    v_norm = np.where(core_mask, (v_ch.astype(np.float32) - 220.0) / 35.0, 0.0)
    white_core = (v_ch >= 242) & (s_ch <= 85)
    v_norm = np.where(white_core, v_norm * 1.5, v_norm)
    area = max(1.0, float(roi.shape[0] * roi.shape[1]))
    mean_energy = float(v_norm.sum()) / area
    flat = np.sort(v_norm.ravel())
    top_k = max(8, min(len(flat), int(round(area * 0.06))))
    top_energy = float(flat[-top_k:].mean())
    return float(0.60 * mean_energy + 0.40 * top_energy)


class SnipeTimingTracker:
    """활끝 섬광 피크 실측치로 캐릭터 공속/순풍/격분 변화에 맞춰 저격 절정 타이밍을 온라인 보정합니다."""

    def __init__(self, est_ms: float = 820.0, min_ms: float = 460.0, max_ms: float = 1150.0):
        self.min_ms = float(min_ms)
        self.max_ms = float(max_ms)
        self.est_ms = float(max(self.min_ms, min(self.max_ms, est_ms)))
        self.samples = 0
        self.last_held_ms = 0.0
        self.last_reason = ""

    def update(self, held_ms: float, reason: str) -> float:
        self.last_held_ms = float(held_ms)
        self.last_reason = str(reason)
        if reason in ("climax_flash", "flash_spike", "flash_crest"):
            clamped = max(self.min_ms, min(self.max_ms, float(held_ms)))
            self.est_ms = max(self.min_ms, min(self.max_ms, 0.72 * self.est_ms + 0.28 * clamped))
            self.samples += 1
        return self.est_ms


_SNIPE_TIMING_TRACKER = SnipeTimingTracker()


def _fire_channel_skill(
    guarded_worker: Any,
    shot: Dict[str, Any],
    img: np.ndarray,
    aim: Tuple[int, int],
    sx: int,
    sy: int,
    skill_key: str,
    ts: float,
    goal: Dict[str, Any],
    analysis: Any,
    tracker: SnipeTimingTracker,
    settle_fn: Any = time.sleep,
    native: bool = False,
    combat: bool = True,
    box: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """저격(channel) 스킬을 keyDown 상태로 유지하며 활끝 절정 섬광 피크를 감지해 릴리스합니다."""
    moved = smooth_move_cursor(guarded_worker, sx, sy, settle_fn=settle_fn, native=native, combat=combat)
    if isinstance(moved, dict):
        return moved
    settle_fn(human_delay(0.010, 0.024, mean_ratio=0.42) if combat else human_delay(0.025, 0.055, mean_ratio=0.45))

    start_resp = guarded_worker("channel_start", {"keys": skill_key, "x": int(sx), "y": int(sy)})
    if not start_resp.get("ok"):
        err = str(start_resp.get("error") or "")
        if "unknown action" in err.lower():
            return guarded_worker("press_key", {"keys": skill_key, "holdMs": round(tracker.est_ms)})
        return start_resp

    start_ts = time.monotonic()
    last_keep_ts = start_ts
    start_hp, _ = estimate_hp_mp_ratio_bgr(img)
    est_ms = max(tracker.min_ms, min(tracker.max_ms, float(tracker.est_ms)))
    secondary = bool(skill_key and skill_key.startswith("Ctrl+"))
    live_mode = "live" in (read_json_safe(STREAM_STATUS_FILE) or {})
    wp_mask = (
        analysis.zones.waypoint_mask
        if getattr(analysis, "zones", None) is not None and getattr(analysis.zones, "waypoints", None)
        else None
    )
    prev_cues = list(getattr(analysis, "patterns", None) or [])
    prev_cue_ts = start_ts
    last_target_check_ts = start_ts
    ch_zones = getattr(analysis, "zones", None)

    baseline_samples: List[float] = []
    baseline_score = 0.0
    peak_score = 0.0
    spike_seen = False
    spike_start_ms = 0.0
    held_ms = 0.0
    channel_scan = getattr(analysis, "attack_scan", None)
    previous_id = shot.get("frameId", 0)
    release_reason = "adaptive_climax"
    abort_resp: Optional[Dict[str, Any]] = None

    try:
        while True:
            if STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot):
                release_reason = "danger_release"
                abort_resp = {"ok": False, "error": "INPUT_CANCELLED"}
                break
            tools = load_tools_state()
            if not tools.get("auto_attack"):
                release_reason = "danger_release"
                abort_resp = {"ok": False, "pause": "MODULES_NOT_READY_PAUSE"}
                break

            if channel_scan is not None and not secondary:
                sample = channel_scan.next_attack_frame(previous_id, timeout=.12, after=start_ts)
                if sample is None or sample[0].get("gameHwnd") != shot.get("gameHwnd"):
                    release_reason = "danger_release"
                    abort_resp = {"ok": False, "error": "INPUT_CANCELLED"}
                    break
                c_shot, c_frame, c_hsv, c_pause = sample
                previous_id = c_shot.get("frameId", previous_id)
            else:
                c_shot, c_frame, c_hsv, c_pause = capture_game_frame(live=live_mode, secondary=secondary)
            now_mono = time.monotonic()
            held_ms = max(0.0, (now_mono - start_ts) * 1000.0)

            if c_shot.get("emergencyStopped") or c_shot.get("error") == "EMERGENCY_STOPPED":
                release_reason = "danger_release"
                abort_resp = c_shot
                break
            if c_pause:
                release_reason = "danger_release"
                abort_resp = {"ok": False, "pause": c_pause}
                break
            if not c_shot.get("ok") or c_frame is None or c_hsv is None:
                release_reason = "danger_release"
                abort_resp = c_shot if not c_shot.get("ok") else {"ok": False, "pause": "LOADING_SAFE_PAUSE"}
                break

            cur_hp, _ = estimate_hp_mp_ratio_bgr(c_frame)
            if cur_hp < start_hp - 0.14:
                release_reason = "danger_release"
                break

            c_cues = detect_attack_cues(c_hsv, wp_mask)
            if c_cues:
                dt_cue = max(0.02, now_mono - prev_cue_ts)
                danger_cue = predict_attacks(c_cues, prev_cues, dt_cue, c_frame.shape[1], c_frame.shape[0])
                if danger_cue is not None or any(not hasattr(c, "outline") for c in c_cues):
                    release_reason = "danger_release"
                    break
            prev_cues = c_cues
            prev_cue_ts = now_mono

            if box is not None and ch_zones is not None and held_ms >= 140.0 and (now_mono - last_target_check_ts) >= 0.15:
                last_target_check_ts = now_mono
                if not _current_target_present(img, c_frame, c_hsv, ch_zones, box, aim):
                    release_reason = "target_lost"
                    break

            flash_score = measure_snipe_bow_flash_bgr(c_frame, aim)
            peak_score = max(peak_score, flash_score)

            if held_ms <= 360.0:
                if 80.0 <= held_ms <= 280.0:
                    baseline_samples.append(flash_score)
                    baseline_score = float(np.median(baseline_samples))
                if now_mono - last_keep_ts >= 0.18:
                    keep_resp = guarded_worker("channel_keep", {"x": int(sx), "y": int(sy)})
                    last_keep_ts = now_mono
                    if not keep_resp.get("ok"):
                        release_reason = "danger_release"
                        break
                time.sleep(0.022)
                continue

            if baseline_samples:
                baseline_score = float(np.median(baseline_samples))

            if now_mono - last_keep_ts >= 0.18:
                keep_resp = guarded_worker("channel_keep", {"x": int(sx), "y": int(sy)})
                last_keep_ts = now_mono
                if not keep_resp.get("ok"):
                    release_reason = "danger_release"
                    break

            if held_ms >= 380.0:
                delta = flash_score - baseline_score
                spike_thresh = max(0.14, baseline_score * 0.60 + 0.10)
                strong_thresh = max(0.24, baseline_score * 0.90 + 0.20)
                if delta >= strong_thresh and flash_score >= 0.30:
                    release_reason = "climax_flash"
                    break
                if delta >= spike_thresh and flash_score >= 0.18:
                    if not spike_seen:
                        spike_seen = True
                        spike_start_ms = held_ms
                        peak_score = flash_score
                    elif flash_score > peak_score:
                        peak_score = flash_score
                    elif flash_score <= peak_score * 0.95 or (held_ms - spike_start_ms) >= 22.0:
                        release_reason = "climax_flash"
                        break
                elif spike_seen:
                    release_reason = "climax_flash"
                    break

            if held_ms >= est_ms or held_ms >= 1180.0:
                release_reason = "adaptive_climax"
                break

            time.sleep(0.022)
    finally:
        guarded_worker("channel_release", {})

    est_after = tracker.update(held_ms, release_reason)
    snipe_meta = {
        "heldMs": round(held_ms, 1),
        "reason": release_reason,
        "estMs": round(est_after, 1),
    }
    log_event(
        "agent",
        "snipe_release",
        heldMs=snipe_meta["heldMs"],
        reason=release_reason,
        estMs=snipe_meta["estMs"],
        flashPeak=round(peak_score, 3),
        baseline=round(baseline_score, 3),
    )
    if abort_resp is not None:
        out = dict(abort_resp)
        out["lastSnipe"] = snipe_meta
        return out
    return {"ok": True, "channelReleased": True, "lastSnipe": snipe_meta}


def _walk_pulse(origin, destination, volley=None, urgent=False):
    dx, dy = (destination[i] - origin[i] for i in (0, 1))
    if not math.isfinite(math.hypot(dx, dy)) or not (dx or dy):
        return {"ok": False, "error": "INVALID_DIRECTION"}
    index = round(math.atan2(dy, dx) * 4 / math.pi) % 8
    direction = ("right", "down+right", "down", "down+left",
                 "left", "up+left", "up", "up+right")[index]
    params = dict(direction=direction, holdMs=100 if urgent else random.randint(110, 145))
    if volley is not None:
        params.update(iceEpoch=volley.ice_epoch, cmdSeq=volley.next_cmd_seq())
    reply = call_worker("walk_pulse", params)
    log_event("agent", "walk_pulse", inputMode="wasd", direction=direction,
              accepted=bool(reply.get("ok")), keys=reply.get("keys"), error=reply.get("error"))
    return reply


def _locked_step(volley, sx, sy, blocked, guard, pulse=None):
    # IceAttackGen releases RMB on cursor mismatch, before MouseClick runs.
    failure = guard()
    if failure:
        return failure
    if not blocked and not pulse:
        moved = call_worker("mouse_curve", dict(x=sx, y=sy, duration=16))
        if not moved.get("ok") or moved.get("emergencyStopped") or moved.get("error") or moved.get("pause"):
            return dict(moved, ok=False, stage="mouse_curve",
                        error=moved.get("error") or "MOUSE_CURVE_REJECTED", lockRenewed=False)
        failure = guard()
        if failure:
            return failure
    if pulse and not blocked:
        event = "walk_pulse"
        reply = pulse(volley)
    else:
        event = "ice_keep" if blocked else "ice_step"
        reply = call_worker(event, dict(x=0 if blocked else sx, y=0 if blocked else sy,
                                        iceEpoch=volley.ice_epoch, cmdSeq=volley.next_cmd_seq()))
    if (not reply.get("ok") or reply.get("iceHeld") is not True
            or reply.get("iceEpoch") != volley.ice_epoch or reply.get("staleEpoch")
            or reply.get("emergencyStopped") or reply.get("pause") or reply.get("error")):
        return dict(reply, ok=False, stage=event, lockRenewed=False,
                    error=reply.get("error") or event.upper() + "_REJECTED")
    failure = guard()
    if failure:
        return dict(reply, **failure, stage=event, lockRenewed=False)
    if blocked:
        return dict(reply, ok=False, stage="local_move", error=blocked, lockRenewed=True)
    return reply


def send_frame_input(shot, img, aim, action, box, ts, goal, quest_tracker, analysis, skills=None, skill_key=None,volley=None, snipe_tracker=None, *, fast_verified_move: bool = False, move_hold: bool = False, move_already_held: bool = False):
    interaction = getattr(analysis, "navigation", {}).get("questInteraction") if action == "move" else None
    if interaction:
        if (aim != interaction[:2] or not interaction_allowed(analysis, False, shot.get("emergencyStopped"))
                or not safe_move_point(analysis, aim)):
            return {"ok": False, "error": "UNSAFE_INTERACTION"}
        fast_verified_move = move_hold = False
    pulse = None
    nav = getattr(analysis, "navigation", {})
    walking = action in ("strafe", "evade_step") or (
        action == "move" and not interaction and not nav.get("questExit"))
    if walking and not skill_key and skills is not None and hasattr(skills, "input_mode"):
        skills.reload_keys()
        if skills.input_mode == "wasd":
            fast_verified_move = move_hold = False
            def pulse(lock=None):
                return _walk_pulse(nav["originImg"], aim, lock, action == "evade_step")
        elif skills.input_mode != "mouse":
            return {"ok": False, "error": "UNSUPPORTED_INPUT_MODE"}
    # A held left button steers as soon as the cursor moves.
    if (fast_verified_move and action=="move" and not analysis.navigation.get("questExit")
            and waypoint_destination(img,aim)):
        return {"ok":False,"error":"FORBIDDEN_POINT"}
    x, y = aim
    sx, sy = img_to_screen_xy(x, y, shot)
    attack = action == "rmb" or valid_key(action)
    tool = "auto_attack" if attack else "auto_move"

    correction=None
    cursor_job=None
    local = getattr(analysis, "map_targets", None)
    template = bool(box and box.get("mapTemplate"))
    if box and box.get("aiOnly") and action == "RMB":
        box.pop("aiFresh", None)
        if not attack or not template or aim != (box["aimX"], box["aimY"]):
            return {"ok": False, "error": "INVALID_AI_PROBE"}
    sample_first = attack and _first_map_sample(local, box, volley)
    if attack and box and box.get("bodySearch") and (action != "RMB" or skill_key not in (None, "RMB")):
        return {"ok": False, "error": "INVALID_BODY_PROBE"}
    body_search = getattr(analysis,"body_search",None)
    needs_hover = bool(attack and box and (template or box.get("rollRelock") or box.get("bodySearch") or (
        box.get("kind") in ("motion","boss_hold","hover") and
        not box.get("markLocked") and not box.get("damageConfirmed"))))

    def guarded_worker(event, params, *, hover_retry=None, stationary=False):
        nonlocal correction
        finish_shot = False
        blocked = None
        boss_walk = (action == "strafe" and volley is not None and volley.active
                     and getattr(volley, "boss_lock", False) and analysis.danger is None)
        if event == "channel_release":
            return call_worker("channel_release", params)
        if STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot):
            return {"ok": False, "error": "INPUT_CANCELLED"}
        if event == "channel_keep":
            return call_worker("channel_keep", params)
        if event in ("mouse_move", "mouse_curve", "status"):
            tools = load_tools_state()
            if not tools[tool] or not check_all_modules_ready(tools)[0]:
                return {"ok": False, "pause": "MODULES_NOT_READY_PAUSE"}
            if event == "mouse_curve" and action == "RMB":
                params["duration"] = min(16, params["duration"])
            return call_worker(event, params)
        if fast_verified_move and action == "move" and not attack and analysis.danger is None and not analysis.navigation.get("questExit"):
            tools = load_tools_state()
            if not tools[tool] or not check_all_modules_ready(tools)[0]:
                return {"ok": False, "pause": "MODULES_NOT_READY_PAUSE"}
            if _is_in_hud_mask(x / img.shape[1], y / img.shape[0]):
                return {"ok": False, "error": "FORBIDDEN_POINT"}
            zones_cur = getattr(analysis, "zones", None)
            if zones_cur is not None and zones_cur.forbidden[y, x]:
                return {"ok": False, "error": "FORBIDDEN_POINT"}
            is_left_move_event = event in ("move_start", "move_keep") or (event == "click" and params.get("button", "left") == "left")
            if is_left_move_event and ground_label_at(img, aim):
                return {"ok": False, "error": "FORBIDDEN_POINT"}
            stream = read_json_safe(STREAM_STATUS_FILE) or {}
            if not tools[tool] or STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot):
                return {"ok": False, "error": "INPUT_CANCELLED"}
            if is_town_or_ui_safe_pause(stream) or stream.get("pendingTownTask") or (stream.get("pendingTrade") or {}).get("status") == "joined":
                return {"ok": False, "pause": "PAUSED_FOR_SUPERVISOR"}
            payload = read_json_safe(DEBUG_BOXES_FILE) or {}
            if payload.get("ts") != ts or time.time() - ts > 1.5:
                return {"ok": False, "error": "STALE_FRAME"}
            if event in ("move_start", "move_keep"):
                resp = call_worker(event, {"x": int(params.get("x", sx)), "y": int(params.get("y", sy))})
                if resp.get("ok"):
                    return dict(resp, moveHoldAction=event)
                if event == "move_keep":
                    # NEVER send click / LEFTDOWN during move_keep!
                    return {"ok": False, "error": resp.get("error") or "MOVE_HOLD_LOST", "moveHeld": False}
                err_str = str(resp.get("error") or "").lower()
                if "unknown action" in err_str:
                    return call_worker("click", {"x": int(params.get("x", sx)), "y": int(params.get("y", sy)), "button": "left", "holdMs": random.randint(45, 75)})
                return resp
            return call_worker(event, params)
        secondary = bool(skill_key and skill_key.startswith("Ctrl+"))
        tools = load_tools_state()
        if not tools[tool] or not check_all_modules_ready(tools)[0]:
            return {"ok": False, "pause": "MODULES_NOT_READY_PAUSE"}
        scan = getattr(analysis, "attack_scan", None)
        dodge = action in ("Space", "evade_step")
        use_scan = scan is not None and not secondary
        post_aim = needs_hover or sample_first or bool(attack and box and box.get("kind") == "hover")
        if hover_retry is None and (needs_hover or (use_scan and post_aim)) and event in ("click","press_key","channel_start"):
            time.sleep(.018)
        fresh_frame = hover_retry
        if use_scan and hover_retry is None:
            previous_id = (correction[2] if correction else shot).get("frameId", 0)
            if post_aim or correction is not None or not (attack or dodge):
                # Bound capture start, since an in-flight screenshot can finish after aim.
                fresh_frame = scan.next_attack_frame(previous_id, timeout=.23, after=time.monotonic())
            else:
                urgent = dodge and getattr(analysis, "impact_priority", False)
                fresh_frame = scan.next_attack_frame(previous_id, timeout=0 if urgent else .045)
                if fresh_frame is None and dodge:
                    fresh_frame = scan.next_attack_frame(previous_id, timeout=0)
            if fresh_frame is None:
                log_event("audit", "input_skipped", reason="SCAN_FRAME_TIMEOUT",
                          action=action, postAim=post_aim, frameId=previous_id)
                return {"ok": False, "error": "SCAN_FRAME_TIMEOUT"}
        if attack:
            analysis.attack_source = "scan" if fresh_frame else "capture"
        check, frame, hsv, pause = fresh_frame or capture_game_frame(live="live" in (read_json_safe(STREAM_STATUS_FILE) or {}), secondary=secondary)
        if attack:
            analysis.frame_wait_ms = round((time.time()-ts)*1000,1)
        if fresh_frame and check.get("gameHwnd") != shot.get("gameHwnd"):
            return {"ok":False,"error":"INPUT_CANCELLED"}
        if not check.get("ok") or check.get("emergencyStopped"):
            if action == "strafe" or interaction or nav.get("questExit"):
                return dict(check, ok=False, stage="capture", error=check.get("error") or "CAPTURE_REJECTED")
            return check
        if pause:
            return {"ok": False, "pause": pause}
        if frame.shape != img.shape or not game_window_matches(shot):
            return {"ok": False, "pause": "LOADING_SAFE_PAUSE"}
        if stationary and img_to_screen_xy(*aim, check) != (sx, sy):
            return {"ok": False, "error": "CURSOR_CHANGED"}
        if skill_key and not skills.confirm(frame, skill_key):
            return {"ok": False, "error": "SKILL_CHANGED"}
        latest = quest_tracker.step(frame)
        if local and local.scope(latest):
            if body_search is not None:
                body_search.clear()
            return {"ok": False, "pause": "LOADING_SAFE_PAUSE"}
        if latest.get("zoneChanged") or latest.get("currentZone") != goal.get("currentZone"):
            return {"ok": False, "pause": "LOADING_SAFE_PAUSE"}
        zones = _zones_for_frame(frame, hsv, latest)
        exit_target=analysis.navigation.get("questExit") if action=="move" else None
        if exit_target:
            if _is_quest_exit_hud_blocked(x/frame.shape[1], y/frame.shape[0]):
                return {"ok": False, "error": "FORBIDDEN_POINT"}
        elif _is_in_hud_mask(x/frame.shape[1], y/frame.shape[0]):
            if not boss_walk:
                return {"ok": False, "error": "FORBIDDEN_POINT"}
            blocked = "FORBIDDEN_POINT"
        counter = bool(attack and getattr(analysis, "counterattack", False))
        if attack and box and box["kind"]=="hover":
            if "cursorX" not in check or "cursorY" not in check or math.dist((check["cursorX"],check["cursorY"]),(sx,sy))>4:
                return {"ok":False,"error":"TARGET_LOST"}
        if attack and box and (attack_marker(zones,aim) or attack_marker(zones,(box["aimX"],box["aimY"]))):
            return {"ok":False,"error":"INTERACTION_LABEL"}
        is_evade_input = action == "Space" or (analysis.danger is not None and event == "press_key")
        is_left_click = event == "click" and params.get("button", "right" if action == "RMB" else "left") == "left"
        is_attack_non_left = attack and not is_left_click
        if zones.forbidden[y, x] and not is_evade_input and not is_attack_non_left:
            if not boss_walk:
                return {"ok": False, "error": "FORBIDDEN_POINT"}
            blocked = "FORBIDDEN_POINT"
        if interaction:
            if (interaction_scope(latest) != interaction_scope(goal)
                    or detect_monsters_with_boxes_bgr(frame, zones.waypoint_mask, hsv=hsv)[1]
                    or quest_interaction(frame, hsv, latest) != interaction
                    or not _clear_segment(analysis.navigation["originImg"], aim, zones.transit_blocked)):
                return {"ok": False, "error": "INTERACTION_CHANGED"}
        elif exit_target:
            fresh_exit=quest_exit(frame,hsv,latest)
            field_sign = (not _is_town_or_camp_zone(goal.get("currentZone"))
                          and bool((goal.get("goalProfile") or {}).get("routeHop") and goal.get("worldSigns")))
            if field_sign and not _field_sign_still_safe(frame, hsv, zones, goal, latest):
                return {"ok": False, "error": "EXIT_CHANGED"}
            if (field_sign or _is_town_or_camp_zone(goal.get("currentZone"))) and (
                    fresh_exit != exit_target or latest.get("instanceKey") != goal.get("instanceKey")
                    or latest.get("stageId") != goal.get("stageId")
                    or img_to_screen_xy(*aim, check) != (sx, sy)
                    or (params.get("x"), params.get("y")) != (sx, sy)):
                return {"ok": False, "error": "EXIT_CHANGED"}
            if aim!=exit_target[:2] or not same_exit(exit_target,fresh_exit,latest.get("goalProfile")):
                log_event("audit","exit_recheck_failed",previous=exit_target,current=fresh_exit)
                return {"ok":False,"error":"EXIT_CHANGED"}
        elif is_left_click and action in ("move","strafe","evade_step") and waypoint_destination(frame,aim):
            return {"ok":False,"error":"FORBIDDEN_POINT"}
        elif event=="click" and params.get("button")=="left" and ground_label_at(frame,aim):
            if not boss_walk:
                return {"ok":False,"error":"FORBIDDEN_POINT"}
            blocked = "FORBIDDEN_POINT"
        if counter:
            fresh = detect_attack_cues(hsv, zones.waypoint_mask if zones.waypoints else None)
            threat = predict_attacks(fresh, analysis.patterns, time.time()-ts, frame.shape[1], frame.shape[0])
            if threat and (analysis.danger is None or threat.kind != analysis.danger.kind):
                return {"ok":False,"error":"PATTERN_CHANGED"}
        elif analysis.danger is not None:
            if attack or not _verify_escape(analysis, frame, hsv, zones, aim, time.time()-ts):
                return {"ok": False, "error": "PATTERN_CHANGED"}
        else:
            fresh = detect_attack_cues(hsv, zones.waypoint_mask if zones.waypoints else None)
            predicted = predict_attacks(fresh, analysis.patterns, time.time()-ts, frame.shape[1], frame.shape[0])
            if predicted and not preview_only(predicted, getattr(analysis, "pending_impact", None)):
                return {"ok": False, "error": "PATTERN_CHANGED"}
        if attack:
            if skill_key and skills.role(skill_key) == "retreat":
                if not clear_retreat(analysis, aim, hsv, zones):
                    return {"ok": False, "error": "UNSAFE_RETREAT"}
                h,w=frame.shape[:2]
                nearby=detect_monsters_with_boxes_bgr(frame,zones.waypoint_mask,hsv=hsv)[1]
                pack=_surrounding_enemies(nearby,w,h)
                if pack and _pack_exit_score(pack,(w*.5,h*.47),retreat_landing(aim,w,h),h)<=.08:
                    return {"ok":False,"error":"UNSAFE_RETREAT"}
            cursor_hover = box.get("hoverCursor") if box.get("outlineVerified") else None
            if cursor_hover and (aim != cursor_hover or not _outline_safe(zones, aim, frame)
                                 or not select_attack_box([box]) or box.get("stale") or box.get("dead")):
                return {"ok":False,"error":"TARGET_LOST"}
            if needs_hover or cursor_hover:
                if box.get("aiOnly"):
                    fresh_bar = special_bar(frame)
                    if ((fresh_bar and fresh_bar[0] == "boss") or detect_any_ui_panel_open_bgr(frame, hsv)
                            or detect_ground_loot_label_candidates_bgr(frame, zones)
                            or detect_danger_telegraph_bgr(frame)):
                        return {"ok": False, "error": "AI_SCENE_CHANGED"}
                if ("cursorX" not in check or "cursorY" not in check
                        or math.dist((check["cursorX"],check["cursorY"]),(sx,sy))>4):
                    return {"ok":False,"error":"CURSOR_CHANGED"}
                if template and (not _map_point(frame, zones, aim) or _is_town_or_camp_zone(latest.get("currentZone"))):
                    return {"ok":False,"error":"FORBIDDEN_POINT"}
                if box.get("bodySearch"):
                    live_bar=special_bar(frame)
                    if not (live_bar and live_bar[0]=="boss" and live_bar[1]>0 and same_title(live_bar,box.get("bossTitle"))):
                        return {"ok":False,"error":"BOSS_CHANGED"}
                    if zones.forbidden[y,x] or ground_label_at(frame,aim):
                        return {"ok":False,"error":"FORBIDDEN_POINT"}
                    log_event("agent","bodySearch",attempted=True,point=aim)
                if not _hover_outline_matches(frame, aim, box):
                    # Re-enter all guards once, without moving the cursor or settling again.
                    if (action == "RMB" and use_scan and hover_retry is None
                            and analysis.danger is None and not counter and "frameId" in check):
                        newer = scan.next_attack_frame(check["frameId"], timeout=.045, after=time.monotonic())
                        if newer is not None and newer[0].get("frameId", -1) > check["frameId"]:
                            return guarded_worker(event, params, hover_retry=newer)
                    if box.get("bodySearch") and body_search is not None:
                        body_search.reject(aim,time.time())
                        log_event("agent","bodySearch",accepted=False,point=aim)
                    return {"ok":False,"error":"NO_HOVER_OUTLINE"}
                if "bossTitle" in box and not same_title(special_bar(frame),box["bossTitle"]):
                    return {"ok":False,"error":"BOSS_CHANGED"}
                box["outlineVerified"]=True
                cursor_verified = time.monotonic()
                if box.get("aiOnly"):
                    box["aiFresh"] = True
                if (body_search is not None and not template and
                        (action=="RMB" or (skill_key and skills.role(skill_key)=="mark"))):
                    live_bar=special_bar(frame)
                    if live_bar and live_bar[0]=="boss" and live_bar[1]>0:
                        boss_box=dict(box,bossTitle=live_bar[2]) if box.get("largeBody") or box.get("bossHold") else box
                        if boss_cursor_lock(frame,live_bar,boss_box,aim):
                            body_search.confirm(frame,live_bar,outline_center(frame,aim,True) or aim,time.time())
                            if box.get("bodySearch"):
                                log_event("agent","bodySearch",accepted=True,point=aim)
            if box.get("markLocked") and not analysis.mark_lock.verify(frame,special_bar(frame),box):
                return {"ok":False,"error":"MARK_LOST"}
            if (not needs_hover and not box.get("markLocked") and box.get("kind") in ("motion","boss_hold") and not box.get("frozen")
                    and not box.get("damageConfirmed")):
                sx_bg,sy_bg = estimate_background_shift_vec(img,frame)[:2]
                projected = dict(box,aimX=box["aimX"]+sx_bg,aimY=box["aimY"]+sy_bg)
                if anchored_scenery(img,frame,projected,(sx_bg,sy_bg)):
                    return {"ok":False,"error":"STATIC_BACKGROUND"}
            if box.get("finalShot"):
                finish_shot = (not counter and not zones.forbidden[y,x] and not ground_label_at(frame,aim)
                               and finish_pending_shot(action,event,params,box,time.time()-volley.last_seen,volley,skills))
                if not finish_shot:
                    return {"ok":False,"error":"TARGET_LOST"}
            elif not needs_hover and not box.get("markLocked") and not _current_target_present(img, frame, hsv, zones, box, aim):
                if correction is None and time.time()-ts<.65:
                    shift=estimate_background_shift_vec(img,frame)[:2]
                    moved=None
                    if box.get("kind")=="hp_bar":
                        hits=detect_monsters_with_boxes_bgr(frame,zones.waypoint_mask,hsv=hsv)[1]
                        moved=reacquire_bar(box,hits,shift)
                    elif box.get("kind")=="motion":
                        moved=reacquire_motion(img,frame,hsv,zones,box,shift)
                    if moved:
                        correction=moved,frame,check,zones
                finish_shot = (correction is None and not counter and not zones.forbidden[y,x]
                               and not ground_label_at(frame,aim)
                               and finish_pending_shot(action,event,params,box,time.time()-ts,volley,skills))
                if not finish_shot:
                    return {"ok": False, "error": "TARGET_LOST"}
        else:
            h, w = frame.shape[:2]
            center = analysis.navigation["originImg"]
            x0, x1, y0, y1 = _map_bounds(w, h)
            roi = frame[y0:y1, x0:x1]
            walls, _ = extract_tab_minimap_walls_bgr(roi, x0, y0, w, h)
            fog = extract_tab_fog_bgr(hsv[y0:y0+roi.shape[0], x0:x0+roi.shape[1]], w)
            cv2.subtract(walls, fog, walls)
            centered=analysis.navigation.get("centeredTab") and (w,h)==(960,576)
            origin = (480,288) if centered else _tab_origin(hsv, walls, (x0, y0))
            if centered or origin == (round(w*.5), round(h*.47)):
                cv2.circle(walls, (origin[0]-x0, origin[1]-y0), max(8, round(h * 0.015)), 0, -1)
            step = _map_step(analysis.navigation, origin, aim)
            rejection=path_rejection(center,origin,step,aim,walls,(x0,y0),zones.transit_blocked)
            if rejection and not _is_town_or_camp_zone(str(goal.get("currentZone") or "")):
                if not boss_walk or rejection not in ("PATH_BLOCKED", "TRANSIT_BLOCKED", "ORIGIN_CHANGED"):
                    return {"ok":False,"error":rejection,"observedOrigin":origin}
                blocked = rejection
            if rejection in ("ORIGIN_CHANGED", "TRANSIT_BLOCKED") and _is_town_or_camp_zone(str(goal.get("currentZone") or "")):
                return {"ok":False,"error":rejection,"observedOrigin":origin}
        if attack:
            analysis.verified_ms = round((time.time()-ts)*1000,1)
        if cursor_job is not None:
            cursor_result = cursor_job.result()
            if not isinstance(cursor_result, tuple):
                return cursor_result
        tools = load_tools_state()
        if not check_all_modules_ready(tools)[0]:
            return {"ok": False, "pause": "MODULES_NOT_READY_PAUSE"}
        stream = read_json_safe(STREAM_STATUS_FILE) or {}
        if exit_target and stream.get("live", {}).get("guard"):
            return {"ok":False,"pause":"PAUSED_FOR_SUPERVISOR"}
        if not tools[tool] or STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot):
            return {"ok": False, "error": "INPUT_CANCELLED"}
        if is_town_or_ui_safe_pause(stream) or stream.get("pendingTownTask") or (stream.get("pendingTrade") or {}).get("status") == "joined":
            return {"ok": False, "pause": "PAUSED_FOR_SUPERVISOR"}
        payload = read_json_safe(DEBUG_BOXES_FILE) or {}
        max_age = 1.5 if action == "move" else 1.0
        if payload.get("ts") != ts or time.time() - ts > max_age:
            return {"ok": False, "error": "STALE_FRAME"}
        if analysis.danger is not None and not counter:
            plan = payload.get("bossPattern") or {}
            expected = "ROLL" if action == "Space" else "STEP"
            if (payload.get("mode") != "EVADE" or plan.get("state") != expected or
                    plan.get("escapePoint") != {"x": sx, "y": sy}):
                return {"ok": False, "error": "PATTERN_CHANGED"}
        if attack:
            aim_obj = payload.get("activeAim") or {}
            screen_box = img_box_to_screen_box(box, shot)
            analysis.send_ms = round((time.time()-ts)*1000,1)
            if (payload.get("mode") != "COMBAT" or screen_box not in (payload.get("boxes") or [])
                    or (aim_obj.get("x"), aim_obj.get("y")) != (sx, sy)):
                return {"ok": False, "error": "TARGET_LOST"}
            if stream.get("live", {}).get("guard"):
                return {"ok":False,"pause":"PAUSED_FOR_SUPERVISOR"}
            if needs_hover and box.get("bodySearch") and box.get("bodyHoverOnly"):
                box.update(state="ALIVE_CONFIRMED", attackAllowed=True, confirmed=True)
            if local and not finish_shot and not counter and (needs_hover or sample_first):
                local.observe(frame, check, zones, box, aim, time.time())
        def dispatch_rmb(name, data):
            if not stationary:
                return call_worker(name, data)
            if not _fresh_cursor(check, sx, sy):
                return {"ok": False, "error": "STALE_FRAME"}
            sent = time.monotonic()
            result = call_worker(name, data)
            if result.get("ok"):
                log_event("agent", "cursor_outline", stage="sent", target=box["trackId"],
                          cursor=aim, cursorVerifiedToSendMs=round((sent-cursor_verified)*1000, 1),
                          captureToSendMs=round((sent-check["scanTime"])*1000, 1))
            return result

        if finish_shot:
            result = call_worker(event, params)
            if result.get("ok"):
                result["finishedTarget"] = box.get("trackId")
            log_event("agent","finish_pending_shot",target=box.get("trackId"),accepted=bool(result.get("ok")))
            return result
        if event=="click" and volley is not None:
            current_bar=special_bar(frame) if action=="RMB" and box else None
            if current_bar and current_bar[0]=="boss" and box.get("outlineVerified") and (box.get("largeBody") or box.get("bossHold")):
                box["bossTitle"]=current_bar[2]
            cursor_boss = bool(not template and action=="RMB" and box and boss_cursor_lock(frame,current_bar,box,aim))
            if not counter and action=="RMB" and skills.slots.get("RMB")=="Ice_Shot" and (box["kind"]=="hp_bar" or cursor_boss or box.get("outlineVerified")):
                box["cursorBoss"]=cursor_boss
                if cursor_boss and box.get("outlineVerified"):
                    cx,cy=map(round,outline_center(frame,aim,True) or aim)
                    if 30<=cx<=frame.shape[1]-30 and 30<=cy<=frame.shape[0]-30:
                        analysis.boss_patch=frame[cy-30:cy+30,cx-30:cx+30].copy()
                seq = volley.next_cmd_seq()
                return dispatch_rmb("ice_start",dict(x=sx,y=sy,cmdSeq=seq))
            if action in ("evade_step", "strafe") and volley.active and stream.get("live", {}).get("guard"):
                return {"ok":False,"pause":"PAUSED_FOR_SUPERVISOR"}
            if action in ("strafe", "evade_step") and volley.active:
                def step_guard():
                    cfg = load_tools_state()
                    current = read_json_safe(STREAM_STATUS_FILE) or {}
                    if (STOP_FLAG.exists() or PAUSE_FLAG.exists() or not game_window_matches(shot)
                            or not cfg["auto_attack"] or not cfg["auto_move"] or not check_all_modules_ready(cfg)[0]
                            or current.get("live", {}).get("guard") or is_town_or_ui_safe_pause(current)
                            or current.get("pendingTownTask") or (current.get("pendingTrade") or {}).get("status") == "joined"
                            or time.time()-ts > max_age or (read_json_safe(DEBUG_BOXES_FILE) or {}).get("ts") != ts):
                        return {"ok":False,"error":"INPUT_CANCELLED"}
                    if getattr(volley, "boss_lock", False):
                        bar = special_bar(frame)
                        locked = bar is not None and _boss_step_allowed(volley, skills, bar, time.time())
                    else:
                        locked = volley.locked and volley.matches(frame) and skills.confirm(frame,"RMB")
                    if not locked or not volley.active or not volley.worker_confirmed or volley.ice_epoch <= 0:
                        return {"ok":False,"error":"LOCK_LOST"}
                return _locked_step(volley, sx, sy, blocked, step_guard, pulse)
        if pulse:
            return pulse()
        if event == "press_key" and params.get("dodge"):
            cx, cy = round(frame.shape[1]*.5), round(frame.shape[0]*.47)
            mode, axis, source = ("outward", None, "damage")
            if analysis.danger is not None:
                mode, axis, source = roll_axis(analysis.danger, (cx, cy))
            angle = math.atan2(aim[1]-cy, aim[0]-cx)
            log_event("audit", "roll_request", rollMode=mode, rollSource=source,
                      rollAngleDeg=round(math.degrees(math.remainder(angle-(axis or 0), math.tau)), 1))
        if params.get("holdMs", 0) > 150:
            return call_worker(event, params, timeout=.95)
        return dispatch_rmb(event, params)

    def settle(delay):
        if not getattr(analysis, "impact_priority", False):
            time.sleep(min(delay, 0.003) if analysis.danger else delay)

    native = (read_json_safe(STREAM_STATUS_FILE) or {}).get("supervisorMode") == "local"
    if attack or skill_key:
        if skill_key and skills.role(skill_key) == "channel":
            tracker = snipe_tracker or _SNIPE_TIMING_TRACKER
            def fire():
                return _fire_channel_skill(
                    guarded_worker, shot, img, aim, sx, sy,
                    skill_key, ts, goal, analysis, tracker,
                    settle_fn=settle, native=native, box=box,
                )
        else:
            def fire():
                nonlocal cursor_job
                if (attack and action == "RMB" and skill_key in (None, "RMB") and correction is None
                        and box and box.get("outlineVerified") and box.get("hoverCursor") == aim
                        and not box.get("finalShot") and analysis.danger is None
                        and not getattr(analysis, "impact_priority", False)
                        and not getattr(analysis, "counterattack", False)):
                    direct = _ready_cursor_click(getattr(analysis, "attack_scan", None), shot, sx, sy, guarded_worker)
                    if direct is not None:
                        return direct
                pool = getattr(analysis, "attack_pool", None)
                if not needs_hover and not sample_first and native and pool and action == "RMB" and box and box["kind"] != "hover":
                    cursor_job = pool.submit(smooth_move_cursor, guarded_worker, sx, sy, native=True, combat=True)
                    try:
                        return guarded_worker("click", dict(x=sx,y=sy,button="right",holdMs=14,aimed=True))
                    finally:
                        cursor_job.result()
                        cursor_job = None
                return aim_and_fire_target(guarded_worker, sx, sy, action=skill_key or action, jitter_px=0, settle_fn=settle, hold_ms=0, native=native, combat=True)
        reply=fire()
        if correction is None or reply.get("error")!="TARGET_LOST":
            return reply
        moved,fresh,check,zones=correction
        new_aim=sample_aim_point_in_box(moved)
        if _is_in_hud_mask(new_aim[0]/fresh.shape[1], new_aim[1]/fresh.shape[0]) or (action == "LMB" and zones.forbidden[new_aim[1],new_aim[0]]) or img_to_screen_xy(*new_aim,check)!=img_to_screen_xy(*new_aim,shot):
            return reply
        payload=read_json_safe(DEBUG_BOXES_FILE) or {}
        old=img_box_to_screen_box(box,shot)
        if payload.get("ts")!=ts or old not in payload.get("boxes",[]) or payload.get("mode")!="COMBAT":
            return reply
        img=fresh
        box=dict(box,**moved,reacquired=True)
        aim=new_aim
        x,y=aim
        sx,sy=img_to_screen_xy(x,y,shot)
        payload["boxes"][payload["boxes"].index(old)]=img_box_to_screen_box(box,shot)
        payload["activeAim"]=dict(x=sx,y=sy,kind=box["kind"])
        if not write_json_safe(DEBUG_BOXES_FILE,payload):
            return reply
        result=fire()
        log_event("agent","aim_rechecked",point=aim,ok=bool(result.get("ok")),error=result.get("error"))
        if result.get("ok"):
            result["correctedAim"]=aim
            result["correctedBox"]=box
            result["correctedFrame"]=fresh
        return result
    if action == "Space":
        result = smooth_move_cursor(guarded_worker, sx, sy, settle_fn=settle, native=native, combat=True)
        if isinstance(result, dict):
            return result
        skills.reload_keys()
        if not skills.dodge_key:
            return {"ok":False,"error":"DODGE_UNBOUND"}
        params = {"keys":skills.dodge_key,"dodge":True}
        return guarded_worker("press_key",params)
    # Use the same destination checks as a left click, without moving the cursor.
    if pulse:
        return guarded_worker("click", dict(x=sx, y=sy, button="left"))
    # Validate before moving off the locked target.
    if volley is not None and volley.active and action in ("strafe", "evade_step"):
        return guarded_worker("click", dict(x=sx, y=sy, button="left"))
    combat_move = action in ("strafe", "evade_step")
    fast_move = combat_move or action == "move"
    if move_hold and fast_verified_move and action == "move":
        steer_dur = random.randint(30, 50)
        moved = smooth_move_cursor(guarded_worker, sx, sy, settle_fn=settle, native=native, combat=True, duration_override=steer_dur)
        if isinstance(moved, dict):
            return moved
        fx, fy = moved
        hold_event = "move_keep" if move_already_held else "move_start"
        return guarded_worker(hold_event, {"x": fx, "y": fy})
    hold = random.randint(12, 26) if combat_move else random.randint(45, 75)
    return smooth_click(guarded_worker, sx, sy, button="left", hold_ms=hold, settle_fn=settle, native=native, combat=fast_move)


@dataclass
class FrameAnalysis:
    boxes: List[Dict[str, Any]]
    hazards: List[Dict[str, Any]]
    effects: List[Dict[str, Any]]
    zones: InteractionZones
    navigation: Dict[str, Any]
    boss: bool
    patterns: List[AttackPattern]
    danger: Optional[AttackPattern]
    hsv: np.ndarray
    frame_id: int = 0
    align_ok: bool = True
    debug_boxes: Optional[List[Dict[str, Any]]] = None
    motion_diag: Optional[Dict[str, Any]] = None
    counterattack: bool = False


def marsh_gate_step(analysis,blocked,now):
    nav=analysis.navigation
    gate=getattr(analysis.zones,"forest_checkpoint",None)
    if not gate or nav.get("zone")!="모래에 휩쓸린 습지" or not nav["renderInfo"]["usedTabRidge"]:
        return None
    x,y=gate
    h,w=analysis.hsv.shape[:2]
    cx,cy=nav["originImg"]
    if x<cx-h*.10 or y<h*.15:
        gx,gy=x-h*.18,y+h*.29
    elif y<h*.255:
        gx,gy=x-h*.21,y+h*.04
    elif y<h*.6:
        gx,gy=x-h*.20,y-h*.17
    else:
        gx,gy=cx,h*.17
    fog_targets = nav.get("fogTargets") or []
    if fog_targets and all((fx-cx)*(gx-cx) + (fy-cy)*(gy-cy) <= 0 for fx, fy in fog_targets):
        return None
    heading=math.atan2(gy-cy,gx-cx)
    span=min(.32*h,max(h*.16,math.hypot(gx-cx,gy-cy)))
    nav["mapScale"]=.125
    for turn in (0,-12,12,-25,25,-40,40):
        angle=heading+math.radians(turn)
        for r in (span,span*.7,span*.5):
            aim=px,py=round(cx+math.cos(angle)*r),round(cy+math.sin(angle)*r)
            if blocked.get(_nearest_explore_dir_idx(px-cx,py-cy),0)>now or not safe_move_point(analysis,aim):
                continue
            if cv2.mean(analysis.hsv[py-11:py+12,px-11:px+12])[2]<25:
                continue
            nav["pathImg"]=[(cx,cy),_map_step(nav,(cx,cy),aim)]
            nav["goalImg"]=(round(gx),round(gy))
            return aim
    return None


def frontier_route(nav):
    center, target = nav["originImg"], nav["frontierImg"]
    info = nav["renderInfo"]
    x0,y0,x1,y1 = info["roiRect"]
    if not x0<=target[0]<x1 or not y0<=target[1]<y1:
        return []
    walls=info["wallMaskRoi"]
    if _clear_segment(center,target,walls,(x0,y0)):
        return [center,target]
    mask=cv2.resize(walls,(walls.shape[1]//2,walls.shape[0]//2),interpolation=cv2.INTER_AREA)
    free=(mask==0).astype(np.uint8)
    start=((center[0]-x0)//2,(center[1]-y0)//2)
    free[start[1],start[0]]=1
    reached=free.copy()
    cv2.floodFill(reached,None,start,2,flags=4)
    gx,gy=(target[0]-x0)//2,(target[1]-y0)//2
    left,top=max(0,gx-10),max(0,gy-10)
    ys,xs=np.where(reached[top:gy+11,left:gx+11]==2)
    if not len(xs):
        return []
    xs,ys=xs+left,ys+top
    i=int(np.argmin((xs-gx)**2+(ys-gy)**2))
    route=_trace_grid_path(free,start,(int(xs[i]),int(ys[i])))
    points=[(x0+2*u+1,y0+2*v+1) for u,v in route]
    for j in range(min(11,len(points))-1,-1,-1):
        if _clear_segment(center,points[j],walls,(x0,y0)):
            return [center]+points[j:]
    return []


class ReflexVision:
    def __init__(self):
        self.tracker = MonsterTracker()
        self.multi_motion = MultiFrameMotionDetector()
        self.mark_tracker = MarkTracker()
        self.visited_grid = np.zeros((72, 120), np.uint8)
        self.blocked_until = {}
        self.tab_history = TabMapHistory()
        self.atlas=TabAtlas()
        self.atlas_zone=None
        self.atlas_key=""
        self.atlas_store=None
        self.last_saved_at=0.
        self.atlas_pages=[]
        self.navigation_paused=False
        self.unmatched_since=None
        self.atlas_next=0.
        self.atlas_view=None
        self.wall_buffers = None
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.reset()

    BOSS_HOLD_TIMEOUT_SEC = 1.2
    BOSS_HOLD_MIN_RATIO_DROP = 0.008

    def reset(self, keep_route=False):
        self.tracker.reset()
        self.multi_motion.reset()
        self.boss_hold = None
        self.previous = None
        self.previous_move = None
        self.previous_move_ts = 0.0
        self.previous_move_atlas_pos = None
        self.low_shift_streak = 0
        self.atlas.pending = None
        self.projectiles = []
        self.patterns = []
        self.pattern_ts = 0.0
        self.previous_overlay = []
        self.previous_aim = None
        self.last_nav_overlay = None
        self.last_boss_pattern_overlay = None
        self.last_ice_cast_ts = -math.inf
        self.last_ice_damage_ts = -math.inf
        self.last_ice_hit_ts = -math.inf
        self.last_boss_active = False
        self.last_bg_dx = 0.0
        self.last_bg_dy = 0.0
        self.prev_tracks_snapshot = []
        self.steer_vec: Optional[Tuple[float, float]] = None
        self.steer_ts: float = 0.0
        self.steer_goal: Optional[Tuple[int, int]] = None
        self.no_path_streak: int = 0
        if keep_route:
            return
        self.latched_local_offset: Optional[Tuple[float, float]] = None
        self.latched_local_ts: float = 0.0
        self.latched_atlas_pos: Optional[Tuple[float, float]] = None
        self.latched_atlas_ts: float = 0.0
        self.town_exit_vec: Optional[Tuple[float, float]] = None
        self.town_exit_pin: Optional[Tuple[int, int]] = None
        self.town_exit_ts: float = 0.0
        self.last_boss_seen_vec = None
        self.last_boss_seen_ts = -math.inf
        self.mark_tracker.clear()
        self.tab_history.reset()
        self.blocked_until.clear()
        self.visited_grid.fill(0)
        self.direction = 3
        self.travel_direction = None
        self.stuck_count = 0
        self.last_shift = 0.0
        self.next_block = 0.0
        self.routes = deque(maxlen=64)
        self.frontier = self.skipped_frontier = None
        self.confirmed = False
        self.best_distance = math.inf
        self.frontier_seen = self.progress_time = self.skip_until = 0.

    def shift_frontiers(self,dx,dy):
        if self.frontier:
            self.frontier=self.frontier[0]+dx,self.frontier[1]+dy
        if self.skipped_frontier:
            self.skipped_frontier=self.skipped_frontier[0]+dx,self.skipped_frontier[1]+dy

    def track_frontier(self, targets, origin, h, now, fighting=False):
        if self.skipped_frontier and now < self.skip_until:
            targets = [p for p in targets if math.dist(p, self.skipped_frontier) > h*.08]
        if fighting and self.confirmed:
            self.progress_time = self.frontier_seen = now
        approaching = self.confirmed and self.best_distance < h*.16
        grace = 5. if approaching else 2.5 if self.confirmed else 1.2
        if self.frontier and now-self.frontier_seen <= grace:
            point = min(targets, key=lambda p: math.dist(self.frontier, p), default=None)
            if point is None or math.dist(point, self.frontier) > h*.06:
                if not approaching or fighting:
                    return self.frontier if self.confirmed else None
                dx, dy = self.frontier[0]-origin[0], self.frontier[1]-origin[1]
                forward = [p for p in targets if (p[0]-origin[0])*dx + (p[1]-origin[1])*dy
                           > .5*math.hypot(dx, dy)*math.dist(p, origin)]
                if not forward:
                    return self.frontier
                point = min(forward, key=lambda p: math.dist(self.frontier, p))
                self.best_distance = math.dist(point, origin)
                self.progress_time = now
            self.frontier = point
            self.frontier_seen = now
            self.confirmed = True
            distance = math.dist(point, origin)
            if distance < self.best_distance-h*.015:
                self.best_distance, self.progress_time = distance, now
            if now-self.progress_time < 8:
                return point
            self.skipped_frontier, self.skip_until = point, now+10
            self.frontier = None
            self.confirmed = False
            return None
        self.frontier = min(targets, key=lambda p: math.dist(p, origin), default=None)
        self.confirmed = False
        if self.frontier:
            self.best_distance = math.dist(self.frontier, origin)
            self.progress_time = self.frontier_seen = now
        return None

    def record_block(self, now, direction):
        if now < self.next_block:
            return
        self.next_block = now + 0.75
        self.stuck_count += 1
        if direction is not None:
            stamp = max(now, time.time())
            if self.stuck_count >= 3:
                block_stuck_direction(self.blocked_until, direction, stamp, 2, 3)
            self.blocked_until[direction] = max(stamp + 10, self.blocked_until.get(direction, 0))

    def remember_route(self, hsv, direction, now):
        if self.atlas.aligned:
            return
        h, w = hsv.shape[:2]
        scene = cv2.resize(hsv[h//6:5*h//6, w//6:5*w//6, 2], (32, 18), interpolation=cv2.INTER_AREA)
        if self.routes and now-self.routes[-1][2] < 90 and cv2.norm(scene, self.routes[-1][0], cv2.NORM_L1) < 12*scene.size:
            return
        for previous, heading, stamp in reversed(self.routes):
            if now-stamp > 90:
                break
            if now-stamp >= 4 and cv2.norm(scene, previous, cv2.NORM_L1) < 12*scene.size:
                self.blocked_until[heading] = max(now+12, self.blocked_until.get(heading, 0))
                break
        self.routes.append((scene, direction, now))

    def save_mapping(self):
        if self.atlas_store and self.atlas_key and self.atlas_zone and self.atlas.frames>=2 and not self.atlas.relocating:
            if not self.atlas_store.save(self.atlas_zone,self.atlas_key,self.atlas):
                log_event("audit","atlas_save_failed",zone=self.atlas_zone)

    def close(self):
        self.save_mapping()
        self.pool.shutdown(wait=True)

    def reset_steering(self):
        self.steer_vec = None
        self.steer_ts = 0.0
        self.steer_goal = None

    def stabilize_steer(self, analysis, point, now, move_held=False, frame=None):
        """Restrict normal MoveHold cruising (stuck < 2) to a forward cone (±72°) with angular inertia & outer lead distance."""
        if point is None:
            return None
        nav = analysis.navigation
        if nav.get("questExit") or nav.get("goalKind") in ("label", "gold", "boss_chase") or analysis.patterns:
            return point
        h, w = analysis.hsv.shape[:2]
        cx, cy = nav["originImg"]
        dx, dy = float(point[0] - cx), float(point[1] - cy)
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return None
        ux, uy = dx / dist, dy / dist
        cur_goal = self.atlas.goal if nav.get("destinationActive") and self.atlas.goal else nav.get("goalImg")
        if cur_goal is not None and self.steer_goal is not None:
            if math.dist(cur_goal, self.steer_goal) > 64.0:
                gx_d, gy_d = cur_goal[0] - cx, cur_goal[1] - cy
                if self.steer_vec is not None and (gx_d * self.steer_vec[0] + gy_d * self.steer_vec[1]) < 0.0:
                    self.steer_vec = None
        self.steer_goal = tuple(cur_goal) if isinstance(cur_goal, (list, tuple)) and len(cur_goal) == 2 else self.steer_goal

        # Anchor reference forward direction: active route lookahead / goalImg vector, plus previous held steer_vec for per-step turn rate
        goal_vec = None
        route_pts = nav.get("atlasPath") or nav.get("pathImg")
        if route_pts and len(route_pts) >= 2:
            gx_r, gy_r = route_pts[min(10, len(route_pts) - 1)]
            for r_pt in route_pts[1:min(14, len(route_pts))]:
                if math.hypot(r_pt[0] - cx, r_pt[1] - cy) >= 16.0:
                    gx_r, gy_r = r_pt
                    break
            rdx, rdy = float(gx_r - cx), float(gy_r - cy)
            rlen = math.hypot(rdx, rdy)
            if rlen >= 8.0:
                goal_vec = (rdx / rlen, rdy / rlen)
        if goal_vec is None and nav.get("goalImg") is not None:
            gdx = float(nav["goalImg"][0] - cx)
            gdy = float(nav["goalImg"][1] - cy)
            glen = math.hypot(gdx, gdy)
            if glen >= 12.0:
                goal_vec = (gdx / glen, gdy / glen)

        prev_vec = self.steer_vec if (self.steer_vec is not None and (now - self.steer_ts) <= 1.35) else None
        ref_vec = prev_vec or goal_vec

        if self.stuck_count < 2 and (ref_vec is not None or goal_vec is not None):
            max_cone_deg = 72.0
            cos_cone = math.cos(math.radians(max_cone_deg))
            # 1) First clamp candidate into ±72° cone around goal_vec (if present) so cumulative drift can NEVER exceed ±72° from forward goal!
            if goal_vec is not None:
                gx_u, gy_u = goal_vec
                dot_g = max(-1.0, min(1.0, ux * gx_u + uy * gy_u))
                if dot_g < cos_cone:
                    cross_g = gx_u * uy - gy_u * ux
                    sign_g = 1.0 if cross_g >= 0.0 else -1.0
                    ang_g = math.atan2(gy_u, gx_u) + math.radians(sign_g * max_cone_deg)
                    ux, uy = math.cos(ang_g), math.sin(ang_g)
                    point = (int(round(cx + ux * max(dist, h * 0.28))), int(round(cy + uy * max(dist, h * 0.28))))
                    dx, dy = float(point[0] - cx), float(point[1] - cy)
                    dist = math.hypot(dx, dy)
                    if dist >= 1.0:
                        ux, uy = dx / dist, dy / dist

            # 2) Then enforce smooth per-step turn-rate limit (<=38° while MoveHold active) relative to prev_vec AND keep inside goal_vec cone:
            anchor_u = prev_vec or goal_vec
            rx_u, ry_u = anchor_u
            dot = max(-1.0, min(1.0, ux * rx_u + uy * ry_u))
            ang_diff = math.degrees(math.acos(dot))
            max_step_deg = 38.0 if (move_held and prev_vec is not None and (now - self.steer_ts) <= 1.2) else max_cone_deg
            need_project = (ang_diff > max_step_deg) or not (w * 0.06 <= point[0] < w * 0.94 and h * 0.13 < point[1] < h * 0.77) or not safe_move_point(analysis, point)
            if need_project:
                cross = rx_u * uy - ry_u * ux
                sign = 1.0 if cross >= 0.0 else -1.0
                base_ang = math.atan2(ry_u, rx_u)
                clamp_deg = min(ang_diff, max_step_deg)
                cand_degs = [sign * clamp_deg, sign * max(0.0, clamp_deg - 16.0), 0.0, -sign * 20.0, sign * min(max_cone_deg, clamp_deg + 14.0), -sign * 42.0, sign * max_cone_deg, -sign * max_cone_deg]
                lead_r = max(dist, h * 0.30)
                picked = None
                for d_deg in cand_degs:
                    if abs(d_deg) > max_cone_deg + 0.5:
                        continue
                    a_c = base_ang + math.radians(d_deg)
                    c_ux, c_uy = math.cos(a_c), math.sin(a_c)
                    if goal_vec is not None and (c_ux * goal_vec[0] + c_uy * goal_vec[1]) < cos_cone - 0.01:
                        continue
                    for r_try in (lead_r, h * 0.34, h * 0.26, h * 0.19):
                        px_t = int(round(cx + c_ux * r_try))
                        py_t = int(round(cy + c_uy * r_try))
                        if not (w * 0.06 <= px_t < w * 0.94 and h * 0.13 < py_t < h * 0.77):
                            continue
                        if safe_move_point(analysis, (px_t, py_t)) and (frame is None or not ground_label_at(frame, (px_t, py_t))):
                            picked = (px_t, py_t)
                            break
                    if picked is not None:
                        break
                if picked is None:
                    return None
                point = picked
                dx, dy = float(point[0] - cx), float(point[1] - cy)
                dist = math.hypot(dx, dy)
                if dist < 1.0:
                    return None
                ux, uy = dx / dist, dy / dist

        # Maintain consistent outer-screen lead distance (>= 0.25*h) so near-feet clicks never amplify origin jitter into angle flips
        min_lead = h * 0.25
        if dist < min_lead and not analysis.boxes and not analysis.hazards:
            target_lead = min(w * 0.42, h * 0.32)
            for r_out in (target_lead, min_lead, h * 0.20):
                if r_out <= dist + 4.0:
                    break
                px_o = int(round(cx + ux * r_out))
                py_o = int(round(cy + uy * r_out))
                if (w * 0.06 <= px_o < w * 0.94 and h * 0.13 < py_o < h * 0.77
                        and safe_move_point(analysis, (px_o, py_o))
                        and (frame is None or not ground_label_at(frame, (px_o, py_o)))):
                    point = (px_o, py_o)
                    dx, dy = float(point[0] - cx), float(point[1] - cy)
                    dist = math.hypot(dx, dy)
                    ux, uy = dx / dist, dy / dist
                    break

        self.steer_vec = (ux, uy)
        self.steer_ts = float(now)
        return point

    def explore_point(self, analysis, now):
        nav = analysis.navigation
        point = nav["moveImg"]
        if nav["goalKind"] in ("label", "gold", "town_exit_pin") or analysis.patterns:
            return point
        route=nav.get("atlasPath")
        if nav.get("destinationActive") and not route:
            nav["routeBlocked"]=True
            return None
        bypassed = False
        if route and (nav.get("destinationActive") or not nav.get("frontierImg") or nav.get("revisiting")):
            cx,cy=nav["originImg"]
            ri_head=nav.get("renderInfo") or {}
            w_roi_head=ri_head.get("wallMaskRoi")
            r_off_head=ri_head.get("roiRect",(0,0))[:2]
            x,y=route[min(8,len(route)-1)]
            picked_chord=False
            for idx_lk in range(1, min(14, len(route))):
                lx, ly = route[idx_lk]
                if w_roi_head is not None and not _clear_segment((cx, cy), (lx, ly), w_roi_head, r_off_head):
                    if idx_lk == 1 and not picked_chord:
                        x, y = lx, ly
                    break
                if math.hypot(lx - cx, ly - cy) >= 12.0 or idx_lk == len(route) - 1:
                    x, y = lx, ly
                    picked_chord = True
                elif not picked_chord:
                    x, y = lx, ly
            look_dx, look_dy = x - cx, y - cy
            look_len = math.hypot(look_dx, look_dy)
            route_dir = _nearest_explore_dir_idx(look_dx, look_dy)
            if self.stuck_count >= 4 and nav.get("revisiting") and self.blocked_until.get(route_dir, 0) > now:
                bypassed = True
                nav.pop("atlasGuidance", None)
                nav.pop("directRoute", None)
                if self.atlas.position is not None:
                    self.atlas.record_obstruction(self.atlas.position, (x-cx, y-cy), now)
                self.atlas.replan()
                self.atlas_next = 0.
            else:
                nav["atlasGuidance"]=True
                if not analysis.hazards and not analysis.boxes:
                    scale=.08
                    h_img,w_img=analysis.hsv.shape[:2]
                    ahead=[]
                    prev_px,prev_py=cx,cy
                    ri_nav=nav.get("renderInfo") or {}
                    w_roi=ri_nav.get("wallMaskRoi")
                    r_off=ri_nav.get("roiRect",(0,0))[:2]
                    first_ux=first_uy=None
                    for px,py in route[1:]:
                        if w_roi is not None and not _clear_segment((prev_px,prev_py),(px,py),w_roi,r_off):
                            break
                        dx,dy=px-cx,py-cy
                        distance=math.hypot(dx,dy)
                        if distance<scale*h_img*.14:
                            prev_px,prev_py=px,py
                            continue
                        if w_roi is not None and not _clear_segment((cx,cy),(px,py),w_roi,r_off):
                            break
                        ux,uy=dx/distance,dy/distance
                        if first_ux is None:
                            first_ux,first_uy=ux,uy
                        elif ahead:
                            seg_dx,seg_dy=px-prev_px,py-prev_py
                            seg_len=math.hypot(seg_dx,seg_dy)
                            if seg_len>1e-6 and (seg_dx/seg_len)*first_ux+(seg_dy/seg_len)*first_uy<0.80:
                                break
                            if w_roi is not None:
                                rx_i,ry_i=int(round(px-r_off[0])),int(round(py-r_off[1]))
                                if 4<=ry_i<w_roi.shape[0]-4 and 4<=rx_i<w_roi.shape[1]-4:
                                    if np.count_nonzero(w_roi[ry_i-4:ry_i+5,rx_i-4:rx_i+5]>0)>=6:
                                        break
                        max_r=w_img*.44
                        if ux>1e-6:
                            max_r=min(max_r,(w_img*.94-cx)/ux)
                        elif ux<-1e-6:
                            max_r=min(max_r,(cx-w_img*.06)/(-ux))
                        if uy>1e-6:
                            max_r=min(max_r,(h_img*.77-cy)/uy)
                        elif uy<-1e-6:
                            max_r=min(max_r,(cy-h_img*.13)/(-uy))
                        max_r=max(h_img*.15,max_r)
                        factor=min(1/scale,max_r/distance)
                        aim=round(cx+dx*factor),round(cy+dy*factor)
                        direction=_nearest_explore_dir_idx(dx,dy)
                        if ((nav.get("destinationActive") or self.blocked_until.get(direction,0)<=now)
                                and safe_move_point(analysis,aim)):
                            ahead.append(aim)
                            prev_px,prev_py=px,py
                        else:
                            prev_px,prev_py=px,py
                        if distance>=scale*w_img*.46:
                            break
                    if not ahead and not nav.get("temporaryBarrier") and getattr(analysis,"zones",None) is not None:
                        for px,py in route[1:min(len(route),6)]:
                            dx,dy=px-cx,py-cy
                            distance=math.hypot(dx,dy)
                            if distance<1.5:
                                continue
                            if w_roi is not None and not _clear_segment((cx,cy),(px,py),w_roi,r_off):
                                break
                            direction=_nearest_explore_dir_idx(dx,dy)
                            if not nav.get("destinationActive") and self.blocked_until.get(direction,0)>now:
                                continue
                            for mult in (0.68,0.46,0.30):
                                factor=min(mult/scale,(h_img*.28)/distance)
                                aim=round(cx+dx*factor),round(cy+dy*factor)
                                if math.hypot(aim[0]-cx,aim[1]-cy)>=h_img*.05 and safe_move_point(analysis,aim):
                                    ahead.append(aim)
                                    break
                            if ahead:
                                break
                    if ahead:
                        keep_goal = nav.get("goalImg") if nav.get("destinationActive") and nav.get("goalImg") is not None else route[-1]
                        nav.update(pathImg=route, routeEndImg=route[-1], goalImg=keep_goal, directRoute=True)
                        return ahead[-1]
                if nav.get("temporaryBarrier"):
                    nav["routeBlocked"]=True
                    return None
                step=self.detour(analysis,now,heading=route_dir)
                step_dx = (step[0]-cx) if step else 0
                step_dy = (step[1]-cy) if step else 0
                step_len = math.hypot(step_dx, step_dy) if step else 0.0
                if step and step_len > 1e-6 and look_len > 1e-6 and (step_dx*look_dx + step_dy*look_dy) >= 0.55 * step_len * look_len:
                    ri_nav=nav.get("renderInfo") or {}
                    w_roi=ri_nav.get("wallMaskRoi")
                    r_off=ri_nav.get("roiRect",(0,0))[:2]
                    step_map=_map_step(nav,(cx,cy),step)
                    on_corridor=(
                        w_roi is None
                        or (
                            _clear_segment((cx,cy),step_map,w_roi,r_off)
                            and any(
                                math.hypot(step_map[0]-rx,step_map[1]-ry)<=14 and _clear_segment(step_map,(rx,ry),w_roi,r_off)
                                for rx,ry in route[1:min(len(route),16)]
                            )
                        )
                    )
                    if on_corridor:
                        keep_goal = nav.get("goalImg") if nav.get("destinationActive") and nav.get("goalImg") is not None else route[-1]
                        nav.update(pathImg=route, routeEndImg=route[-1], goalImg=keep_goal)
                        return step
                if nav.get("destinationActive"):
                    if self.stuck_count >= 4 and nav.get("revisiting"):
                        bypassed = True
                        nav.pop("atlasGuidance", None)
                        nav.pop("directRoute", None)
                        if self.atlas.position is not None:
                            self.atlas.record_obstruction(self.atlas.position, (x-cx, y-cy), now)
                        self.atlas.replan()
                        self.atlas_next = 0.
                    else:
                        keep_goal = nav.get("goalImg") if nav.get("goalImg") is not None else route[-1]
                        nav.update(pathImg=route, routeEndImg=route[-1], goalImg=keep_goal)
                        nav["routeBlocked"]=True
                        if now>=self.next_block and not analysis.hazards and not analysis.boxes:
                            if self.atlas.position is not None:
                                self.atlas.record_obstruction(self.atlas.position,(x-cx,y-cy),now,bake=False)
                            self.atlas.replan()
                            self.atlas_next=0.
                            self.record_block(now,None)
                        return None
                else:
                    nav.pop("atlasGuidance",None)
        if nav.get("zone")=="모래에 휩쓸린 습지":
            if not nav.get("frontierImg") and nav["renderInfo"]["usedTabRidge"]:
                nav["mapScale"]=.125
            side=None if nav.get("revisiting") else marsh_gate_step(analysis,self.blocked_until,now)
            if side:
                return side
        if not bypassed and self.frontier and not self.confirmed:
            return None
        cx, cy = nav["originImg"]
        markers = getattr(analysis.zones,"waypoint_mask",None)
        if self.stuck_count>=2 and markers is not None and markers[cy,cx]:
            nav["mapScale"]=.125
            for side in (6,2,0,4):
                exit_point=self.detour(analysis,now,heading=side)
                if exit_point:
                    nav["pathImg"]=[(cx,cy),_map_step(nav,(cx,cy),exit_point)]
                    return exit_point
        h = analysis.hsv.shape[0]
        target = nav.get("frontierImg")
        if target:
            if not nav.get("destinationActive"):
                nav["goalImg"] = target
                nav["goalCodePath"] = "explore_point:local_frontier"
            guide=target
            if nav.get("mapScale"):
                route=frontier_route(nav)
                if route:
                    guide=route[1]
                    nav["pathImg"]=route
                elif self.stuck_count>=2:
                    self.skipped_frontier,self.skip_until=target,now+15
                    self.frontier,self.confirmed=None,False
                    return point
            heading = _nearest_explore_dir_idx(guide[0]-cx,guide[1]-cy)
            ahead = self.detour(analysis, now, heading=heading)
            for step in (ahead,point):
                if step and (step[0]-cx)*(guide[0]-cx)+(step[1]-cy)*(guide[1]-cy)>0:
                    return step
            return self.detour(analysis, now) if bypassed else None
        if not target and nav.get("zone")=="모래에 휩쓸린 습지" and nav.get("mapScale")==.125:
            heading=self.direction if self.travel_direction is None else self.travel_direction
            seen=[]
            for dx,dy in EXPLORE_DIRS:
                x,y=60+round(dx*6),37+round(dy*6)
                seen.append(cv2.countNonZero(self.visited_grid[y-3:y+4,x-3:x+4]))
            if max(seen)>=12:
                turn_steps=(0,1,-1,2,-2) if self.stuck_count<2 else (0,1,-1,2,-2,3,-3,4)
                options=[(heading+i)%8 for i in turn_steps]
                options=[i for i in options if self.blocked_until.get(i,0)<=now]
                if options:
                    best=min(options,key=lambda i:seen[i]+2*min((i-heading)%8,(heading-i)%8))
                    nav["visitHeading"]=best
                    ahead=self.detour(analysis,now,heading=best)
                    if ahead:
                        return ahead
        if self.travel_direction is not None and not self.stuck_count:
            dx, dy = EXPLORE_DIRS[self.travel_direction]
            if point is None or (point[0]-cx)*dx + (point[1]-cy)*dy < 0 or (
                    not target and nav.get("zone")=="모래에 휩쓸린 습지" and nav.get("mapScale")==.125
                    and math.dist((cx,cy),point)<h*.21):
                ahead = self.detour(analysis, now, heading=self.travel_direction)
                if ahead:
                    return ahead
        if bypassed and (point is None or self.blocked_until.get(_nearest_explore_dir_idx(point[0]-cx, point[1]-cy), 0) > now or not safe_move_point(analysis, point)):
            step_b = self.detour(analysis, now)
            if step_b and nav.get("destinationActive"):
                seg_end = _map_step(nav, (cx, cy), step_b)
                has_real_dest = bool(self.atlas.goal is not None or nav.get("worldGoal") is not None)
                nav.update(
                    pathImg=[nav["originImg"], seg_end],
                    routeEndImg=seg_end,
                    goalImg=nav.get("goalImg") if has_real_dest else None,
                )
            return step_b
        if bypassed and point is not None and nav.get("destinationActive"):
            seg_end = _map_step(nav, (cx, cy), point)
            has_real_dest = bool(self.atlas.goal is not None or nav.get("worldGoal") is not None)
            nav.update(
                pathImg=[nav["originImg"], seg_end],
                routeEndImg=seg_end,
                goalImg=nav.get("goalImg") if has_real_dest else None,
            )
        if point is None:
            return None
        distance = math.dist((cx, cy), point)
        if distance < h*.21 and not self.stuck_count:
            extended = self.detour(analysis, now, forward=True)
            if extended:
                return extended
        return point if distance >= h*.025 else None

    def detour(self, analysis, now, forward=False, heading=None):
        nav = analysis.navigation
        ri = nav["renderInfo"]
        if not ri["usedTabRidge"]:
            return None
        x0, y0, x1, y1 = ri["roiRect"]
        grid = ri["wallGrid"]
        w_roi = ri.get("wallMaskRoi")
        cx, cy = nav["originImg"]
        h, w = analysis.hsv.shape[:2]
        if heading is not None:
            grid = ri.get("movementGrid", grid)
            base = math.radians(heading*45-90)
            angles = [base+math.radians(turn) for step in range(0, 76, 5) for turn in ((step, -step) if step else (0,))]
            minimum = h*.06
        elif forward:
            mx, my = nav["moveImg"]
            base = math.atan2(my-cy, mx-cx)
            angles = [base+math.radians(i) for step in range(0, 31, 5) for i in ((step, -step) if step else (0,))]
            minimum = max(h*.09, math.dist((cx, cy), (mx, my))*1.25)
        else:
            if self.steer_vec is not None and (now - self.steer_ts) <= 1.35 and self.stuck_count < 2:
                base = math.atan2(self.steer_vec[1], self.steer_vec[0])
            else:
                base = math.radians(self.direction*45-90)
            if self.stuck_count < 2:
                angles = [base+math.radians(turn) for turn in (0, 25, -25, 45, -45, 65, -65)]
                minimum = h*.12
            else:
                angles = [base+math.radians(turn+delta) for turn in (90, -90, 135, -135, 180, 45, -45, 0)
                          for delta in (0, 15, -15)]
                minimum = 0
        for radius in (.68, .56, .45, .36, .28, .21, .16, .12, .095, .06):
            if h*radius < minimum:
                break
            for angle in angles:
                if heading is not None and radius*math.cos(angle-base) < .035:
                    continue
                point = x, y = round(cx+math.cos(angle)*h*radius), round(cy+math.sin(angle)*h*radius)
                if not (w*.06 <= x < w*.94 and h*.13 < y < h*.77):
                    continue
                direction = _nearest_explore_dir_idx(x-cx, y-cy)
                if self.blocked_until.get(direction, 0) > now:
                    continue
                gx,gy=_map_step(nav,(cx,cy),point)
                if not (x0 <= gx < x1 and y0 <= gy < y1):
                    continue
                if grid[(gy-y0)*grid.shape[0]//(y1-y0), (gx-x0)*grid.shape[1]//(x1-x0)]:
                    continue
                if w_roi is not None and not _clear_segment((cx, cy), (gx, gy), w_roi, (x0, y0)):
                    continue
                if not safe_move_point(analysis, point):
                    continue
                if any(_point_hits_hazard(cx+(x-cx)*i/8, cy+(y-cy)*i/8, analysis.hazards) for i in range(1, 8)):
                    continue
                if _escape_floor_score(analysis.hsv, analysis.zones, (cx, cy), point):
                    return point
        return None

    def map_frame(self,walls,origin,shift,now,fog):
        if self.atlas.observe(walls,origin,shift,now,fog):
            self.unmatched_since=None
            return True
        if self.atlas.relocating and self.atlas.proposal is not None:
            return False
        if cv2.countNonZero(walls)<120:
            self.unmatched_since=None
            return False
        page=next((p for p in self.atlas_pages if p.observe(walls,origin,None,now,fog)),None)
        if page is None:
            if self.unmatched_since is None:
                self.unmatched_since=now
            if now-self.unmatched_since<3:
                return False
            page=TabAtlas()
            if not page.observe(walls,origin,None,now,fog):
                return False
        else:
            self.atlas_pages.remove(page)
        self.atlas_pages=[self.atlas]+self.atlas_pages[:2]
        self.atlas=page
        self.atlas_next=0.
        self.unmatched_since=None
        self.tab_history.reset()
        self.visited_grid.fill(0)
        self.frontier=self.skipped_frontier=None
        self.confirmed=False
        self.blocked_until.clear()
        return True

    def _navigate(self, img, hsv, zones_job, fog_job, goal, now, defer_atlas: bool = False):
        h, w = img.shape[:2]
        x0, x1, y0, y1 = _map_bounds(w, h)
        shape = (12, y1-y0, x1-x0)
        if self.wall_buffers is None or self.wall_buffers.shape != shape:
            self.wall_buffers = np.empty(shape, np.uint8)
        walls, _ = extract_tab_minimap_walls_bgr(img[y0:y1, x0:x1], x0, y0, w, h, self.wall_buffers)
        paused=goal.get("navigationPaused",False)
        if paused!=self.navigation_paused:
            self.tab_history.reset()
            self.atlas_next=0.
            self.unmatched_since=None
            for page in [self.atlas]+self.atlas_pages:
                page.pending=None
                page.review=None
                page.failed_frames.clear()
                page.replan()
            log_event("audit","navigation_paused" if paused else "navigation_resumed",
                      zone=self.atlas_zone,goal=self.atlas.goal)
        returning=self.navigation_paused and not paused
        self.navigation_paused=paused
        result = choose_bfs_frontier_direction_from_map_bgr(
            img, self.direction, self.blocked_until, now, prefer_escape=self.stuck_count > 0,
            return_debug=True, zone_name=goal.get("currentZone", ""), goal_text=goal.get("goalText", ""),
            zones=zones_job.result(), hsv=hsv, visited_grid=None if paused else self.visited_grid,
            tab_history=None if paused else self.tab_history,
            prepared_walls=walls, prepared_fog=fog_job.result(),
        )
        nav = result[4]
        if paused or goal.get("impactReserved"):
            nav.update(atlasView=None,frontierImg=None,moveImg=None,pathImg=[],goalImg=None,alignmentStatus="paused",goalCodePath="navigate:paused")
            return nav
        open_ui_panels=set()
        if w>=320 and h>=240:
            try:
                from ui_header_detector import detect_ui_headers
                open_ui_panels=detect_ui_headers(img).visible_panels
            except Exception:
                open_ui_panels=set()
        if open_ui_panels:
            rx0_u, ry0_u, rx1_u, ry1_u = nav["renderInfo"].get("roiRect", (x0, y0, x1, y1))
            ox_u, oy_u = nav["originImg"][0] - x0, nav["originImg"][1] - y0
            if self.atlas.goal is not None and (self.atlas.position is not None or self.latched_atlas_pos is not None):
                ref_pos = self.atlas.position if self.atlas.position is not None else self.latched_atlas_pos
                ux_p = int(round(self.atlas.goal[0] - ref_pos[0] + ox_u + x0))
                uy_p = int(round(self.atlas.goal[1] - ref_pos[1] + oy_u + y0))
                cx_p = max(rx0_u, min(rx1_u - 1, ux_p))
                cy_p = max(ry0_u, min(ry1_u - 1, uy_p))
                nav.update(
                    atlasView=self.atlas_view, frontierImg=None, moveImg=None, pathImg=[],
                    goalImg=(cx_p, cy_p), goalProjectedImg=(ux_p, uy_p),
                    goalClamped=((cx_p, cy_p) != (ux_p, uy_p)),
                    worldGoal=self.atlas.goal, destinationId=self.atlas.destination_id,
                    destinationActive=True, alignmentStatus="ui_open_hold", goalCodePath="navigate:ui_open_hold",
                )
            else:
                nav.update(atlasView=self.atlas_view,frontierImg=None,moveImg=None,pathImg=[],goalImg=None,alignmentStatus="ui_open",goalCodePath="navigate:ui_open")
            return nav
        zone_str = str(goal.get("currentZone") or nav.get("zone") or "")
        if _is_town_or_camp_zone(zone_str):
            if self.atlas_zone != nav["zone"] or goal.get("zoneChanged"):
                self.save_mapping()
                self.atlas_key=""
                self.atlas_zone = nav["zone"]
                self.atlas_pages.clear()
                self.unmatched_since = None
                self.atlas = TabAtlas()
                self.atlas_view = None
                self.town_exit_vec = None
                self.town_exit_pin = None
                self.reset_steering()
            info = nav["renderInfo"]
            info["wallMaskRoi"] = np.zeros_like(walls)
            if info.get("wallGrid") is not None:
                info["wallGrid"] = np.zeros_like(info["wallGrid"])
            if info.get("movementGrid") is not None:
                info["movementGrid"] = np.zeros_like(info["movementGrid"])
            if any(h_kw in zone_str.lower() for h_kw in ("은신처", "hideout")):
                nav.update(
                    atlasView=None, frontierImg=None, fogTargets=[], moveImg=None,
                    pathImg=[], goalImg=None, destinationActive=False,
                    alignmentStatus="town_idle", goalCodePath="navigate:hideout_idle",
                )
                return nav
            cx_t, cy_t = nav["originImg"]
            pref_ux, pref_uy = _town_preferred_exit_vector(zone_str)
            pins = detect_tab_exit_pins_bgr(img, hsv)
            chosen_pin: Optional[Tuple[int, int]] = None
            chosen_vec: Optional[Tuple[float, float]] = None
            if pins:
                scored_pins = []
                for px_p, py_p, _area in pins:
                    dx_p, dy_p = px_p - cx_t, py_p - cy_t
                    dist_p = math.hypot(dx_p, dy_p)
                    if dist_p < 4.0:
                        continue
                    ux_p, uy_p = dx_p / dist_p, dy_p / dist_p
                    align_pref = ux_p * pref_ux + uy_p * pref_uy
                    stick_bonus = 0.35 * (ux_p * self.town_exit_vec[0] + uy_p * self.town_exit_vec[1]) if self.town_exit_vec is not None else 0.0
                    scored_pins.append((align_pref + stick_bonus, (int(round(px_p)), int(round(py_p))), (ux_p, uy_p)))
                if scored_pins:
                    scored_pins.sort(key=lambda item: item[0], reverse=True)
                    best_score, best_pin, best_vec = scored_pins[0]
                    if len(scored_pins) == 1 or best_score >= -0.35:
                        chosen_pin = best_pin
                        chosen_vec = best_vec
            fresh_pin = chosen_vec is not None
            if fresh_pin:
                self.town_exit_vec = chosen_vec
                self.town_exit_pin = chosen_pin
                self.town_exit_ts = float(now)
            elif self.town_exit_vec is not None and (now - self.town_exit_ts) <= 8.0:
                chosen_vec = self.town_exit_vec
                sh_dx, sh_dy = self.tab_history.shift or (0, 0)
                if self.town_exit_pin is not None:
                    self.town_exit_pin = (int(round(self.town_exit_pin[0] + sh_dx)), int(round(self.town_exit_pin[1] + sh_dy)))
                chosen_pin = self.town_exit_pin
            else:
                chosen_vec = (pref_ux, pref_uy)
                chosen_pin = (int(round(cx_t + pref_ux * (h * 0.28))), int(round(cy_t + pref_uy * (h * 0.28))))
            zones_cur = zones_job.result()
            move_cand = None
            for r_step in (h * 0.30, h * 0.25, h * 0.20, h * 0.15):
                for turn_deg in (0.0, -18.0, 18.0, -35.0, 35.0):
                    ang = math.atan2(chosen_vec[1], chosen_vec[0]) + math.radians(turn_deg)
                    tx = int(round(cx_t + math.cos(ang) * r_step))
                    ty = int(round(cy_t + math.sin(ang) * r_step))
                    if not (w * 0.06 <= tx < w * 0.94 and h * 0.13 < ty < h * 0.77):
                        continue
                    if _is_in_hud_mask(tx / float(w), ty / float(h)):
                        continue
                    if zones_cur.forbidden[ty, tx] or not _clear_segment((cx_t, cy_t), (tx, ty), zones_cur.transit_blocked):
                        continue
                    if ground_label_at(img, (tx, ty)):
                        continue
                    move_cand = (tx, ty)
                    break
                if move_cand is not None:
                    break
            goal_px = chosen_pin if chosen_pin is not None else move_cand
            rx0_t, ry0_t, rx1_t, ry1_t = info.get("roiRect", (x0, y0, x1, y1))
            clamped_goal = (max(rx0_t, min(rx1_t - 1, goal_px[0])), max(ry0_t, min(ry1_t - 1, goal_px[1]))) if goal_px is not None else None
            nav.update(
                atlasView=None,
                frontierImg=None,
                fogTargets=[],
                mapScale=0.125,
                goalKind="town_exit_pin",
                freshTownPin=fresh_pin,
                destinationId="town_exit_1",
                destinationActive=bool(clamped_goal is not None),
                alignmentStatus="town_pin",
                goalProjectedImg=goal_px,
                goalImg=clamped_goal,
                goalClamped=bool(goal_px is not None and clamped_goal != goal_px),
                goalCodePath="navigate:town_exit_pin",
                moveImg=move_cand,
                pathImg=[nav["originImg"], move_cand] if move_cand is not None else ([nav["originImg"], clamped_goal] if clamped_goal is not None else []),
                routeEndImg=move_cand or clamped_goal,
            )
            return nav
        key = (goal.get("instanceKey") or "").replace(":","__")
        if self.atlas_zone!=nav["zone"] or key!=self.atlas_key or (goal.get("zoneChanged") and not returning and not self.atlas.relocating):
            self.save_mapping()
            self.atlas_zone=nav["zone"]
            self.atlas_key=key
            self.atlas_pages.clear()
            self.unmatched_since=None
            restored = self.atlas_store.load(self.atlas_zone,key) if self.atlas_store and key else None
            self.atlas=restored or TabAtlas()
            if restored:
                log_event("audit","atlas_loaded",zone=self.atlas_zone,key=key,frames=restored.frames)
            self.atlas_next=0.
            self.atlas_view=None
            self.latched_local_offset=None
            self.latched_atlas_pos=None
            self.reset_steering()
        info=nav["renderInfo"]
        ox,oy=nav["originImg"][0]-x0,nav["originImg"][1]-y0
        vx,vy=round(ox*120/(x1-x0)),round(oy*72/(y1-y0))
        cv2.circle(self.visited_grid,(vx,vy),2,1,-1)
        nav["_atlasCtx"] = (walls, ox, oy, x0, y0)
        if not defer_atlas:
            self._apply_nav_atlas(nav, goal, now)
        return nav

    def _apply_nav_atlas(self, nav, goal, now, combat_items=None):
        ctx = nav.pop("_atlasCtx", None)
        if ctx is None:
            return
        walls, ox, oy, x0, y0 = ctx
        info = nav["renderInfo"]
        fog_roi = info.get("fogMaskRoi")
        walls_roi = walls
        if info["usedTabRidge"] and combat_items and fog_roi is not None:
            roi_h, roi_w = fog_roi.shape[:2]
            fog_copied = False
            walls_copied = False
            for it in combat_items:
                bx = int(it.get("x", 0))
                by = int(it.get("y", 0))
                bw = int(it.get("w", 0))
                bh = int(it.get("h", 0))
                if bw <= 0 or bh <= 0:
                    continue
                fx0 = max(0, bx - 12 - x0)
                fy0 = max(0, by - 12 - y0)
                fx1 = min(roi_w, bx + bw + 12 - x0)
                fy1 = min(roi_h, by + bh + 12 - y0)
                if fx1 > fx0 and fy1 > fy0:
                    if not fog_copied:
                        fog_roi = fog_roi.copy()
                        fog_copied = True
                    fog_roi[fy0:fy1, fx0:fx1] = 0
                if (
                    it.get("kind") in ("my_atk", "aoe", "proj")
                    or it.get("bossTitle")
                    or it.get("largeBody")
                    or bw * bh >= 2400
                ):
                    wx0 = max(0, bx - 6 - x0)
                    wy0 = max(0, by - 6 - y0)
                    wx1 = min(roi_w, bx + bw + 6 - x0)
                    wy1 = min(roi_h, by + bh + 6 - y0)
                    if wx1 > wx0 and wy1 > wy0:
                        if not walls_copied:
                            walls_roi = walls_roi.copy()
                            walls_copied = True
                        walls_roi[wy0:wy1, wx0:wx1] = 0
            if fog_copied:
                info["fogMaskRoi"] = fog_roi
        if info["usedTabRidge"] and self.map_frame(cv2.subtract(walls_roi,fog_roi),(ox,oy),
                                                    self.tab_history.shift,now,fog_roi):
            atlas=self.atlas
            atlas.measure(now, bg_shift=self.last_shift)
            refresh_preview=now>=self.atlas_next
            if refresh_preview or atlas.route_outdated() or (atlas.goal is not None and not atlas.path):
                self.map_mode="local"
                stage_token = (
                    goal.get("questStageId")
                    or goal.get("confirmedStageId")
                    or goal.get("stageId")
                    or (goal.get("goalProfile") or {}).get("stageId")
                )
                obs_seq = (
                    goal.get("obsSeq")
                    if goal.get("obsSeq") is not None
                    else (
                        goal.get("ocrObservationSeq")
                        if goal.get("ocrObservationSeq") is not None
                        else goal.get("ocrSeq", goal.get("observationSeq"))
                    )
                )
                atlas.plan(
                    now, _trace_grid_path, self.map_mode, nav["zone"], goal.get("goalText", ""),
                    objective_seq=obs_seq, stage_id=stage_token,
                )
            if refresh_preview:
                self.atlas_next=now+.8
                nav["saveAtlas"]=True
            self.atlas_view=atlas.preview()
            if now-self.last_saved_at>=5:
                self.save_mapping()
                self.last_saved_at=now
            x,y=atlas.position
            self.latched_atlas_pos=(float(x),float(y))
            self.latched_atlas_ts=float(now)
            nav["atlasPosition"]=(x,y)
            nav["alignmentStatus"]="aligned"
            nav["destinationId"]=atlas.destination_id
            nav["worldGoal"]=atlas.goal
            nav["destinationActive"]=bool(atlas.goal and atlas.aligned and atlas.frames>=2)
            nav["temporaryBarrier"]=atlas.temporary_barrier
            nav["revisiting"]=atlas.revisiting or self.stuck_count>=2
            rx0, ry0, rx1, ry1 = info.get("roiRect", (x0, y0, x0 + walls_roi.shape[1], y0 + walls_roi.shape[0]))
            if atlas.goal is not None and atlas.frames>=2:
                raw_gx = int(round(atlas.goal[0] - x + ox + x0))
                raw_gy = int(round(atlas.goal[1] - y + oy + y0))
                gx_proj = max(rx0, min(rx1 - 1, raw_gx))
                gy_proj = max(ry0, min(ry1 - 1, raw_gy))
                steady_goal_img = (gx_proj, gy_proj)
                nav["goalProjectedImg"] = (raw_gx, raw_gy)
                nav["goalClamped"] = (steady_goal_img != (raw_gx, raw_gy))
                nav["goalCodePath"] = "apply_nav_atlas:aligned_projection"
            else:
                steady_goal_img = None
                nav["goalProjectedImg"] = None
                nav["goalClamped"] = False
            if atlas.path and atlas.frames>=2:
                route=[(cx-x+ox+x0,cy-y+oy+y0) for cx,cy in atlas.path]
                nav["atlasPath"]=[nav["originImg"]]+route
                nav["routeEndImg"]=nav["atlasPath"][-1]
                if nav.get("destinationActive"):
                    nav["pathImg"]=nav["atlasPath"]
                    nav["goalImg"]=steady_goal_img or nav["atlasPath"][-1]
                    self.latched_local_offset=(float(atlas.goal[0]-x),float(atlas.goal[1]-y))
                    self.latched_local_ts=float(now)
                nav["revisiting"]=atlas.assisted or atlas.revisiting or self.stuck_count>=2 or now-atlas.progress>4
            elif nav.get("destinationActive") and steady_goal_img is not None:
                nav["goalImg"] = steady_goal_img
                nav["pathImg"] = [nav["originImg"], nav["goalImg"]]
                nav["routeEndImg"] = nav["goalImg"]
                self.latched_local_offset=(float(atlas.goal[0]-x),float(atlas.goal[1]-y))
                self.latched_local_ts=float(now)
            if atlas.aligned and info.get("wallMaskRoi") is not None:
                local_walls = info["wallMaskRoi"]
                h_roi, w_roi = local_walls.shape[:2]
                ax, ay = x - ox, y - oy
                if 0 <= ax and 0 <= ay and ay + h_roi <= atlas.baked_walls.shape[0] and ax + w_roi <= atlas.baked_walls.shape[1]:
                    baked_roi = atlas.baked_walls[ay:ay+h_roi, ax:ax+w_roi]
                    atlas_wall_roi = ((atlas.walls[ay:ay+h_roi, ax:ax+w_roi] >= 55).astype(np.uint8) * 255) if atlas.frames >= 4 else None
                    merged_extra = baked_roi
                    if atlas_wall_roi is not None and cv2.countNonZero(atlas_wall_roi) > 0:
                        merged_extra = np.maximum(baked_roi, atlas_wall_roi)
                    if cv2.countNonZero(merged_extra) > 0:
                        local_walls = local_walls.copy()
                        cv2.max(local_walls, merged_extra, local_walls)
                        info["wallMaskRoi"] = local_walls
                    if cv2.countNonZero(baked_roi) > 0:
                        info["bakedMaskRoi"] = baked_roi.copy()
                        if info.get("wallGrid") is not None:
                            gw, gh = info["gridW"], info["gridH"]
                            baked_grid = (cv2.resize(baked_roi, (gw, gh), interpolation=cv2.INTER_AREA) >= 35).astype(np.uint8)
                            info["wallGrid"] = info["wallGrid"] | baked_grid
                            if info.get("movementGrid") is not None:
                                info["movementGrid"] = info["movementGrid"] | baked_grid
        else:
            self.atlas.pending = None
            rx0, ry0, rx1, ry1 = info.get("roiRect", (x0, y0, x0 + walls_roi.shape[1], y0 + walls_roi.shape[0]))
            sh_dx, sh_dy = self.tab_history.shift or (0, 0)
            if self.atlas.goal is not None and (self.latched_atlas_pos is not None or self.atlas.position is not None):
                base_pos = self.latched_atlas_pos if self.latched_atlas_pos is not None else (float(self.atlas.position[0]), float(self.atlas.position[1]))
                within_short_hold = (self.latched_atlas_ts > 0 and (now - self.latched_atlas_ts) <= 3.5)
                est_x = base_pos[0] - (sh_dx if within_short_hold else 0.0)
                est_y = base_pos[1] - (sh_dy if within_short_hold else 0.0)
                if within_short_hold:
                    self.latched_atlas_pos = (est_x, est_y)
                raw_gx = int(round(self.atlas.goal[0] - est_x + ox + x0))
                raw_gy = int(round(self.atlas.goal[1] - est_y + oy + y0))
                gx_p = max(rx0, min(rx1 - 1, raw_gx))
                gy_p = max(ry0, min(ry1 - 1, raw_gy))
                nav["atlasPosition"] = (int(round(est_x)), int(round(est_y)))
                nav["destinationActive"] = True
                nav["destinationId"] = self.atlas.destination_id
                nav["worldGoal"] = self.atlas.goal
                nav["alignmentStatus"] = "lost_hold" if within_short_hold else "relocalizing"
                nav["goalProjectedImg"] = (raw_gx, raw_gy)
                nav["goalClamped"] = ((gx_p, gy_p) != (raw_gx, raw_gy))
                nav["goalImg"] = (gx_p, gy_p)
                nav["goalCodePath"] = "apply_nav_atlas:alignment_loss_hold"
                if within_short_hold and self.atlas.last_valid_path:
                    est_route = [(int(round(cx_p - est_x + ox + x0)), int(round(cy_p - est_y + oy + y0))) for cx_p, cy_p in self.atlas.last_valid_path]
                    nav["atlasPath"] = [nav["originImg"]] + est_route
                    nav["pathImg"] = nav["atlasPath"]
                    nav["routeEndImg"] = nav["atlasPath"][-1]
                else:
                    nav["pathImg"] = [nav["originImg"], nav["goalImg"]]
                    nav["routeEndImg"] = nav["goalImg"]
            elif nav.get("goalKind") not in ("label", "gold") and "originImg" in nav:
                nav["alignmentStatus"] = "local"
                cur_g = nav.get("goalImg")
                orig_x, orig_y = nav["originImg"]
                if self.latched_local_offset is not None and (now - self.latched_local_ts) <= 4.0 and self.stuck_count < 3:
                    lx_off = self.latched_local_offset[0] + sh_dx
                    ly_off = self.latched_local_offset[1] + sh_dy
                    if math.hypot(lx_off, ly_off) >= 24.0:
                        self.latched_local_offset = (lx_off, ly_off)
                        raw_lx = int(round(orig_x + lx_off))
                        raw_ly = int(round(orig_y + ly_off))
                        gx_l = max(rx0, min(rx1 - 1, raw_lx))
                        gy_l = max(ry0, min(ry1 - 1, raw_ly))
                        nav["goalProjectedImg"] = (raw_lx, raw_ly)
                        nav["goalClamped"] = ((gx_l, gy_l) != (raw_lx, raw_ly))
                        nav["goalImg"] = (gx_l, gy_l)
                        nav["goalCodePath"] = "apply_nav_atlas:local_offset_latch"
                    elif cur_g is not None:
                        self.latched_local_offset = (float(cur_g[0] - orig_x), float(cur_g[1] - orig_y))
                        self.latched_local_ts = float(now)
                        nav["goalProjectedImg"] = cur_g
                        nav["goalClamped"] = False
                        nav["goalCodePath"] = "apply_nav_atlas:local_bfs"
                elif cur_g is not None:
                    self.latched_local_offset = (float(cur_g[0] - orig_x), float(cur_g[1] - orig_y))
                    self.latched_local_ts = float(now)
                    nav["goalProjectedImg"] = cur_g
                    nav["goalClamped"] = False
                    nav["goalCodePath"] = "apply_nav_atlas:local_bfs"
        nav["atlasView"]=self.atlas_view if nav.get("atlasPosition") else None

    def observe_boss_target(
        self,
        boxes: List[Dict[str, Any]],
        boss_bar: Any,
        w: int,
        h: int,
        now: float,
    ) -> None:
        """상단 boss 체력바 활성 시 보스 타겟 박스의 화면 중심 대비 마지막 관측 방향을 기록."""
        if not (boss_bar and boss_bar[0] == "boss"):
            return
        boss_box = next(
            (b for b in boxes if "bossTitle" in b or b.get("largeBody") or b.get("kind") == "boss_hold"),
            None,
        )
        if boss_box is None:
            return
        bx = float(boss_box.get("aimX", boss_box["x"] + boss_box["w"] * 0.5))
        by = float(boss_box.get("aimY", boss_box["y"] + boss_box["h"] * 0.5))
        dx, dy = bx - w * 0.5, by - h * 0.47
        if math.hypot(dx, dy) >= 4.0:
            self.last_boss_seen_vec = (dx, dy)
            self.last_boss_seen_ts = float(now)
        elif self.last_boss_seen_vec is not None:
            self.last_boss_seen_ts = float(now)

    def _update_boss_hold(
        self,
        boxes: List[Dict[str, Any]],
        boss_bar_ratio: float,
        bg_dx: float,
        bg_dy: float,
        w: int,
        h: int,
        zones: InteractionZones,
        now: float,
        micro_motions: Optional[List[Dict[str, Any]]] = None,
        is_unique_boss: bool = True,
    ) -> List[Dict[str, Any]]:
        """고유 보스 상단 체력바가 활성인 동안 본체 탐지가 비면 최근 보스 좌표를 짧은 유예(1.2s) 동안만 유지."""
        if boss_bar_ratio <= 0.0 or not is_unique_boss:
            self.boss_hold = None
            return boxes
        boss_candidates = [b for b in boxes if _is_boss_grade_box(b)]
        hold_candidates = boss_candidates or (
            [b for b in boxes if b.get("kind") == "motion" and (b.get("damageConfirmed") or b.get("frozen"))]
            if self.boss_hold is None
            else []
        )
        if hold_candidates:
            anchor = next((b for b in hold_candidates if "bossTitle" in b), None)
            if anchor is None:
                anchor = next((b for b in hold_candidates if b.get("largeBody")), None)
            if anchor is None:
                anchor = next((b for b in hold_candidates if (b.get("barPixels") or 0) >= 105), None)
            if anchor is None and self.previous_aim is not None:
                px, py = self.previous_aim
                anchor = min(
                    hold_candidates,
                    key=lambda b: (
                        0 if (b["x"] <= px <= b["x"] + b["w"] and b["y"] <= py <= b["y"] + b["h"]) else 1,
                        math.hypot(b["aimX"] - px, b["aimY"] - py),
                    ),
                )
            if anchor is None:
                anchor = hold_candidates[0]
            bw = max(24, int(anchor.get("w", 46)))
            bh = max(28, int(anchor.get("h", 56)))
            self.boss_hold = {
                "cx": float(anchor.get("aimX", anchor["x"] + bw * 0.5)),
                "cy": float(anchor.get("aimY", anchor["y"] + bh * 0.5)),
                "w": bw,
                "h": bh,
                "trackId": int(anchor.get("trackId", -2)),
                "bossTitle": anchor.get("bossTitle"),
                "largeBody": bool(anchor.get("largeBody")),
                "last_progress_ts": float(now),
                "min_ratio": float(boss_bar_ratio),
            }
            return boxes

        hold = self.boss_hold
        if hold is None:
            return boxes
        hold["cx"] += float(bg_dx)
        hold["cy"] += float(bg_dy)
        if micro_motions:
            search_r = max(64.0, max(hold["w"], hold["h"]) * 1.15)
            near_micro = [
                m for m in micro_motions
                if float(m.get("flowMag", 0.0)) >= 0.95
                and int(m.get("blobArea") or 0) >= 18
                and math.hypot(float(m["aimX"]) - hold["cx"], float(m["aimY"]) - hold["cy"]) <= search_r
            ]
            if near_micro:
                best_m = max(near_micro, key=lambda m: (int(m.get("blobArea") or 0), float(m.get("flowMag", 0.0))))
                ncx = hold["cx"] * 0.45 + float(best_m["aimX"]) * 0.55
                ncy = hold["cy"] * 0.45 + float(best_m["aimY"]) * 0.55
                nax, nay = int(round(ncx)), int(round(ncy))
                if (
                    4 <= nax < w - 4
                    and 4 <= nay < h - 4
                    and not _is_in_hud_mask(nax / float(w), nay / float(h))
                    and not bool(zones.waypoint_mask[nay, nax])
                ):
                    hold["cx"], hold["cy"] = ncx, ncy
        ax = int(round(hold["cx"]))
        ay = int(round(hold["cy"]))
        if (
            not (4 <= ax < w - 4 and 4 <= ay < h - 4)
            or _is_in_hud_mask(ax / float(w), ay / float(h))
            or bool(zones.waypoint_mask[ay, ax])
        ):
            self.boss_hold = None
            return boxes
        if boss_bar_ratio <= hold["min_ratio"] - self.BOSS_HOLD_MIN_RATIO_DROP:
            hold["min_ratio"] = float(boss_bar_ratio)
            hold["last_progress_ts"] = float(now)
        elif float(now) - hold["last_progress_ts"] >= self.BOSS_HOLD_TIMEOUT_SEC:
            self.boss_hold = None
            return boxes

        bw, bh = hold["w"], hold["h"]
        bx = max(0, min(w - bw, int(round(hold["cx"] - bw * 0.5))))
        by = max(0, min(h - bh, int(round(hold["cy"] - bh * 0.5))))
        hold_box: Dict[str, Any] = {
            "x": bx,
            "y": by,
            "w": bw,
            "h": bh,
            "kind": "boss_hold",
            "aimX": ax,
            "aimY": ay,
            "trackId": hold["trackId"],
            "vx": 0.0,
            "vy": 0.0,
            "barPixels": None,
            "hits": 1,
            "misses": 0,
            "confirmed": True,
            "bossHold": True,
        }
        if hold.get("bossTitle") is not None:
            hold_box["bossTitle"] = hold["bossTitle"]
        if hold.get("largeBody"):
            hold_box["largeBody"] = True
        return list(boxes) + [hold_box]

    def analyze(self, img, hsv, goal, now, move_due, allow_motion, capture_excluded, frame_id: int = 0, recent_ice_damage_ts: Optional[float] = None, scan_hp=None, scan_motion=None):
        h, w = img.shape[:2]
        if goal.get("zoneChanged") or (self.previous is not None and self.previous.shape != img.shape):
            self.reset()
        x0, x1, y0, y1 = _map_bounds(w, h)
        fog_job = self.pool.submit(extract_tab_fog_bgr, hsv[y0:y1, x0:x1], w)
        zone_job = self.pool.submit(_zones_for_frame, img, hsv, goal)
        bg_job = self.pool.submit(estimate_background_shift_vec, self.previous, img)
        overlay = (
            None
            if capture_excluded
            else build_overlay_ignore_mask(
                h, w, self.previous_overlay, self.previous_aim,
                nav_debug=self.last_nav_overlay,
                boss_pattern=self.last_boss_pattern_overlay,
                include_chrome=True,
            )
        )
        if move_due and self.previous_move is not None:
            dx, dy, self.last_shift = (bg_job.result() if self.previous_move is self.previous
                                       else estimate_background_shift_vec(self.previous_move, img))
            self.travel_direction = None
            atlas_moved = (
                self.atlas.aligned
                and self.atlas.position is not None
                and self.previous_move_atlas_pos is not None
                and math.dist(self.atlas.position, self.previous_move_atlas_pos) >= 2.0
            )
            if self.last_shift < 2.2 and not atlas_moved:
                self.low_shift_streak += 1
                if self.low_shift_streak >= 2 or (self.previous_move_ts > 0 and now - self.previous_move_ts >= 0.35):
                    self.record_block(now, self.direction)
            else:
                self.low_shift_streak = 0
                self.stuck_count = 0
                ux, uy = EXPLORE_DIRS[self.direction]
                if -dx*ux-dy*uy > .5*self.last_shift:
                    self.travel_direction = _nearest_explore_dir_idx(-dx, -dy)
            self.previous_move = None
        nav_job = self.pool.submit(self._navigate, img, hsv, zone_job, fog_job, goal, now, True)
        zones = zone_job.result()
        ignore = zones.waypoint_mask if zones.waypoints else None
        if overlay is not None:
            overlay_color = cv2.bitwise_or(
                cv2.inRange(hsv, (0, 80, 155), (180, 255, 255)),
                cv2.inRange(hsv, (0, 0, 230), (180, 48, 255)),
            )
            cv2.bitwise_and(overlay, overlay_color, overlay)
            ignore = cv2.bitwise_or(overlay, ignore) if ignore is not None else overlay
        dx, dy, shift = bg_job.result()
        boss_bar_ratio = measure_top_boss_bar_ratio_bgr(img, hsv=hsv)
        sb = special_bar(img)
        boss_active = bool(boss_bar_ratio > 0.0 or (sb and sb[0] in ("boss", "rare")))
        is_unique_boss = bool((sb and sb[0] == "boss") or (boss_bar_ratio > 0.0 and not (sb and sb[0] == "rare")))
        motion_job = None
        motion_diag: Dict[str, Any] = {}
        micro_motions: Optional[List[Dict[str, Any]]] = [] if is_unique_boss else None
        motion_max_shift = 88.0 if boss_active else 84.0
        in_town_zone = _is_town_or_camp_zone(str(goal.get("currentZone") or ""))
        eff_allow_motion = bool(allow_motion and not in_town_zone)
        if eff_allow_motion and self.previous is not None and shift < motion_max_shift:
            motion_job = self.pool.submit(
                detect_moving_monsters_with_boxes_bgr,
                self.previous, img, ignore, shift, boss_active, motion_max_shift,
                micro_motions, self.multi_motion, (dx, dy), motion_diag,
            )
        elif shift >= motion_max_shift:
            motion_diag = {"alignOk": False, "alignReason": "cam_shift_exceeded", "camMagPx": round(float(shift), 2)}
        cues_job = self.pool.submit(detect_attack_cues, hsv, ignore)
        effects_job = self.pool.submit(detect_my_attack_effects_bgr, img, ignore, hsv)
        hazard_job = self.pool.submit(detect_danger_hazards_bgr, img, self.projectiles, None, ignore, hsv)
        if in_town_zone:
            hp, detections = [], []
        elif scan_hp is not None and ignore is None:
            hp, detections = scan_hp
        else:
            hp, detections = detect_monsters_with_boxes_bgr(img, ignore, hsv=hsv)
            if scan_hp is not None:
                for target, item in zip(*scan_hp):
                    if item.get("nativeTip") and not ignore[item["barTop"], item["barLeft"]]:
                        hp.append(target)
                        detections.append(item)
        if motion_job is not None:
            motion_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            motion_boxes = motion_job.result()[1]
            if scan_motion and ignore is None and motion_diag.get("alignOk", True):
                motion_boxes = _merge_motion_boxes(motion_boxes, scan_motion, w, h)
            for m in motion_boxes:
                if ambient_label_motion(motion_gray, m):
                    continue
                mx_a = int(m.get("aimX", m["x"] + m["w"] * 0.5))
                my_a = int(m.get("aimY", m["y"] + m["h"] * 0.5))
                if not (mx_a > w * 0.72 and my_a < h * 0.36) and ground_label_at(img, (mx_a, my_a)):
                    continue
                if _motion_overlaps_hp_body(m, detections) is None:
                    detections.append(m)
        effects = effects_job.result()
        raw_hazards = hazard_job.result()
        if (
            is_unique_boss
            and not any("bossTitle" in d or d.get("largeBody") for d in detections)
        ):
            spectral_boss = detect_spectral_boss_body_bgr(
                img, ignore_mask=ignore, hsv=hsv, effects=effects, hazards=raw_hazards,
            )
            if spectral_boss is not None:
                detections.append(spectral_boss)
        detections = [d for d in detections if not attack_marker(zones, (d["aimX"], d["aimY"]))]
        prev_tracks = [dict(t) for t in self.tracker._tracks]
        align_ok = bool(motion_diag.get("alignOk", True))
        tracked = self.tracker.update(
            detections, bg_dx=dx, bg_dy=dy, img_w=w, img_h=h, now=now,
            observation_valid=align_ok, fx_boxes=effects,
        )
        boxes = [
            t for t in tracked
            if t["misses"] == 0 and t["kind"] in ("hp_bar", "motion") and t.get("attackAllowed", True)
        ]
        hold_bar_ratio = boss_bar_ratio if is_unique_boss else 0.0
        if is_unique_boss and hold_bar_ratio <= 0.0 and sb and sb[0] == "boss" and sb[1] > 0:
            hold_bar_ratio = float(sb[1]) / 100.0
        rejected_ids = set()
        if self.previous is not None and align_ok:
            candidates = (b for b in self.tracker.debug_tracks
                          if b.get("state") in ("CANDIDATE","DISCOVERED") and b.get("hits",0)>=2)
            rejected_ids = {b["trackId"] for b in [*boxes,*candidates]
                            if anchored_scenery(self.previous,img,b,(dx,dy))}
            boxes = [b for b in boxes if b["trackId"] not in rejected_ids]
        boxes = self._update_boss_hold(
            boxes, hold_bar_ratio, dx, dy, w, h, zones, now,
            micro_motions=micro_motions, is_unique_boss=is_unique_boss,
        )
        if self.previous is not None and align_ok and self.boss_hold is not None:
            if any(b.get("kind") == "boss_hold" and anchored_scenery(self.previous,img,b,(dx,dy)) for b in boxes):
                self.boss_hold = None
                boxes = [b for b in boxes if b.get("kind") != "boss_hold"]
        self.mark_tracker.advance(dx, dy)
        self.last_boss_active = boss_active
        self.last_bg_dx = float(dx)
        self.last_bg_dy = float(dy)
        self.prev_tracks_snapshot = prev_tracks
        hazards = _add_melee_predictions(raw_hazards, hp, w, h)
        self.projectiles = [(r["cx"], r["cy"]) for r in hazards if r["kind"] == "proj"]
        self.previous = img
        self.previous_overlay = boxes + hazards + effects
        boss = (hold_bar_ratio > 0.0) or (boss_bar_ratio > 0.0) or bool(sb and sb[0] in ("boss", "rare")) or any(t[3] for t in hp)
        patterns = cues_job.result()
        if boss:
            patterns.extend(charge_cues(boxes))
        danger = predict_attacks(patterns, self.patterns, now-self.pattern_ts, w, h, (dx, dy),getattr(self,'learned',None))
        self.patterns = patterns
        self.pattern_ts = now
        self.last_boss_pattern_overlay = (
            {"area": danger.outline.tolist() if hasattr(danger, "outline") else [], "source": []}
            if danger is not None else None
        )
        nav = nav_job.result()
        if not goal.get("impactReserved"):
            self._apply_nav_atlas(nav, goal, now, combat_items=boxes + hazards + effects)
        self.last_nav_overlay = {
            "pathImg": nav.get("pathImg"),
            "goalImg": nav.get("goalImg"),
            "moveImg": nav.get("moveImg"),
            "originImg": nav.get("originImg"),
        }
        nav_ri = nav.get("renderInfo") or {}
        tab_walls = nav_ri.get("wallMaskRoi")
        tab_roi_offset = nav_ri.get("roiRect", (0, 0))[:2] if tab_walls is not None else None
        dmg_ts = self.last_ice_damage_ts if recent_ice_damage_ts is None else max(self.last_ice_damage_ts, float(recent_ice_damage_ts))
        recent_ice_hit = (float(now) - dmg_ts) <= 4.5
        for b in boxes:
            b["frozen"] = detect_frozen_state_bgr(
                img, hsv, b, dx, dy, prev_tracks, boss_active, recent_ice_hit,
                tab_walls=tab_walls, tab_roi_offset=tab_roi_offset, require_ice_hit=True,
                allow_blind_boss_hold=False,
            )
            if b["frozen"] and str(b.get("state") or "") == "ALIVE_CONFIRMED":
                b["state"] = "FROZEN"
            state_marked = self.mark_tracker.matches(b, now, boss_active=boss_active)
            visual_marked = detect_mark_emblem_bgr(img, hsv, b)
            b["marked"] = bool(state_marked or visual_marked)
        boxes.sort(key=_attack_box_priority_key)
        if boxes or danger is not None:
            self.atlas.pending = None
        active_ids = {b["trackId"] for b in boxes}
        debug_boxes = [dict(b) for b in getattr(self.tracker, "debug_tracks", [])
                       if visible_motion(b,active_ids,rejected_ids,align_ok)]
        confirmed_by_id = {b.get("trackId"): b for b in boxes if b.get("trackId") is not None}
        for db in debug_boxes:
            cb = confirmed_by_id.get(db.get("trackId"))
            if cb is not None:
                db["frozen"] = bool(cb.get("frozen"))
                db["marked"] = bool(cb.get("marked"))
                if cb.get("frozen"):
                    db["state"] = "FROZEN"
        for b in boxes:
            if b.get("kind") == "boss_hold":
                debug_boxes.append(dict(b, state="OCCLUDED" if not b.get("frozen") else "FROZEN", sourceLabel="boss", confidence=0.65))
        if self.navigation_paused or goal.get("impactReserved"):
            return FrameAnalysis(boxes, hazards, effects, zones, nav, boss, patterns, danger, hsv,
                                 frame_id=frame_id, align_ok=align_ok, debug_boxes=debug_boxes, motion_diag=motion_diag)
        if not in_town_zone:
            if self.tab_history.shift:
                self.shift_frontiers(*self.tab_history.shift)
            nav["frontierImg"] = self.track_frontier(nav["fogTargets"], nav["originImg"], h, now,
                                                      fighting=bool(boxes or danger))
        return FrameAnalysis(boxes, hazards, effects, zones, nav, boss, patterns, danger, hsv,
                             frame_id=frame_id, align_ok=align_ok, debug_boxes=debug_boxes, motion_diag=motion_diag)


def recovery_step(vision, analysis, frame, now):
    nav = analysis.navigation
    if (
        vision.no_path_streak < 3
        or analysis.boxes
        or analysis.danger
        or nav.get("questExit")
        or vision.navigation_paused
    ):
        return None

    ri = nav.get("renderInfo") or {}
    if not ri.get("usedTabRidge"):
        return None

    origin = nav.get("originImg")
    wall_mask = ri.get("wallMaskRoi")
    roi_rect = ri.get("roiRect")
    if origin is None or wall_mask is None or roi_rect is None:
        return None

    ox, oy = origin
    height, width = frame.shape[:2]

    def valid_point(pt):
        if pt is None:
            return False

        x, y = pt
        if not (0 <= x < width and 0 <= y < height):
            return False

        dx, dy = x - ox, y - oy
        if dx == 0 and dy == 0:
            return False

        direction = _nearest_explore_dir_idx(dx, dy)
        if vision.blocked_until.get(direction, 0) > now:
            return False

        if not safe_move_point(analysis, pt) or ground_label_at(frame, pt):
            return False

        step = _map_step(nav, origin, pt)
        return step is not None and _clear_segment(
            origin, step, wall_mask, roi_rect[:2]
        )

    pt = vision.detour(analysis, now)
    if valid_point(pt):
        return pt

    path = nav.get("pathImg")
    target = path[1] if path is not None and len(path) > 1 else None
    if target is None:
        target = nav.get("goalImg")

    angle = 0.0
    if target is not None:
        angle = math.atan2(target[1] - oy, target[0] - ox)

    offsets = sorted(range(-7, 9), key=abs)
    for fraction in (0.12, 0.08, 0.05):
        radius = height * fraction
        for offset in offsets:
            theta = angle + offset * math.pi / 8
            pt = (
                round(ox + radius * math.cos(theta)),
                round(oy + radius * math.sin(theta)),
            )
            if valid_point(pt):
                return pt

    return None


def safe_move_point(analysis: FrameAnalysis, point: Optional[Tuple[int, int]], allow_exit_hud: bool = False) -> bool:
    if point is None:
        return False
    x, y = point
    h, w = analysis.zones.forbidden.shape
    hud_blocked = _is_quest_exit_hud_blocked(x/w, y/h) if allow_exit_hud else _is_in_hud_mask(x/w, y/h)
    if not 0 <= x < w or not 0 <= y < h or hud_blocked:
        return False
    if analysis.zones.forbidden[y, x] or _point_hits_hazard(x, y, analysis.hazards):
        return False
    if any(cv2.pointPolygonTest(p.area, (x, y), True) >= -h*0.038 for p in analysis.patterns):
        return False
    if any(b["x"] <= x <= b["x"]+b["w"] and b["y"] <= y <= b["y"]+b["h"] for b in analysis.boxes):
        return False
    ri = analysis.navigation["renderInfo"]
    center = analysis.navigation["originImg"]
    step = _map_step(analysis.navigation, center, point)
    return (_clear_segment(center, step, ri["wallMaskRoi"], ri["roiRect"][:2])
            and _clear_segment(center, point, analysis.zones.transit_blocked))


def _escape_clearance(patterns, center, point, margin):
    cx, cy = center
    x, y = point
    clearance = math.inf
    for pattern in patterns:
        start = -cv2.pointPolygonTest(pattern.area, center, True)
        end = -cv2.pointPolygonTest(pattern.area, point, True)
        if end < margin:
            return -1
        limit = margin if start >= margin else min(0.0, start)
        for i in range(1, 12):
            probe = (cx + (x-cx)*i/12, cy + (y-cy)*i/12)
            distance = -cv2.pointPolygonTest(pattern.area, probe, True)
            if distance < limit - 1:
                return -1
            if distance >= margin:
                limit = margin
            elif distance < 0:
                limit = max(limit, distance)
        clearance = min(clearance, end)
    return clearance


def _escape_floor_score(hsv, zones, center, point, *, poison=False):
    x, y = point
    pad = round(hsv.shape[0]*0.038)
    if cv2.countNonZero(zones.forbidden[y-pad:y+pad+1, x-pad:x+pad+1]):
        return 0.0
    radius = pad//2
    samples = [(x, y), (x-pad, y), (x+pad, y), (x, y-pad), (x, y+pad)]
    for k in (0.6, 0.8):
        samples.append((round(center[0]+(x-center[0])*k), round(center[1]+(y-center[1])*k)))
    light = min(cv2.mean(hsv[py-radius:py+radius+1, px-radius:px+radius+1])[2] for px, py in samples)
    return min(1.0, light/80) if light >= (25 if poison else 45) else 0.0


def surrounded_exit(analysis, group):
    h, w = analysis.hsv.shape[:2]
    nav = analysis.navigation
    if nav.get("fogTargets") and nav["renderInfo"]["usedTabRidge"]:
        nav["mapScale"] = .125
    hull = cv2.convexHull(np.int32(group))
    analysis.danger = AttackPattern("surrounded", hull, (w*.5, h*.47), h*.245, eta=0.)
    point = choose_boss_escape(analysis, group)
    if not point:
        analysis.danger = None
        nav.pop("mapScale", None)
    return point


def log_bar_sample(previous, boxes, now):
    sent, target, before = previous
    after = next((box.get("barPixels") for box in boxes if box["trackId"] == target), None)
    log_event("agent", "bar_sample", target=target, before=before, after=after, elapsedMs=round((now-sent)*1000))


def needs_escape_recheck(role,reason):
    return role=="retreat" and reason in ("TARGET_LOST","FORBIDDEN_POINT","UNSAFE_RETREAT")


def damage_escape(analysis):
    h,w=analysis.hsv.shape[:2]
    cx,cy=analysis.navigation["originImg"]
    enemies=[(b["aimX"],b["aimY"]) for b in analysis.boxes if not b.get("misses")]
    best,score=None,0.
    for radius in (.29,.24,.205):
        for degrees in range(0,360,15):
            angle=math.radians(degrees)
            point=round(cx+math.cos(angle)*h*radius),round(cy+math.sin(angle)*h*radius)
            if not safe_move_point(analysis,point):
                continue
            clearance=_escape_clearance(analysis.patterns,(cx,cy),point,h*.038)
            if clearance<=0:
                continue
            gap=min((math.dist(point,p) for p in enemies),default=h*.30)
            if gap<h*.15 or any(math.dist((cx+(point[0]-cx)*k,cy+(point[1]-cy)*k),p)<h*.055
                                for p in enemies for k in (.35,.6,.85)):
                continue
            floor=_escape_floor_score(analysis.hsv,analysis.zones,(cx,cy),point,poison=True)
            value=gap*floor
            if value>score:
                best,score=point,value
        if best:
            return best
    return None


def burst_limit(boxes,w,h,hp,mp,damaging):
    center=w*.5,h*.47
    gaps=[math.dist(center,(b["aimX"]+2*b.get("vx",0),b["aimY"]+2*b.get("vy",0)))/w for b in boxes]
    nearest=min(gaps,default=1.)
    if nearest<.16 or hp<.72 or mp<.28 or not damaging or sum(g<.24 for g in gaps)>=2:
        return 1
    return 2


def boss_alert(patterns, frame, zone, bar, shift, glow):
    if glow:
        from copy import copy
        # Keep the matcher's title, zone and confidence checks, excluding templates.
        patterns = copy(patterns)
        patterns.rows = [r for r in patterns.rows if isinstance(r, dict) and r.get("trigger") == "red_glow"]
    hit = patterns.match(frame, zone, bar, shift, glow)
    if glow and not hit:
        return (*glow, "red_glow", "away"), "roll"
    return hit, patterns.response


def death_departure(info, zone):
    target = info.get("farmDestination")
    return bool(zone and zone == info.get("originZone") and info.get("farmingFallback")
                and not info.get("goldFarming") and not info.get("farmReturning")
                and target and target != zone and target == info.get("fallbackZone"))


class DepartureGrace:
    def __init__(self):
        self.intent = None
        self.deadline = None

    def observe(self, info, monotonic_now):
        source = info.get("originZone")
        intent = (source, info["farmDestination"]) if death_departure(info, source) else None
        if intent != self.intent:
            self.intent = intent
            self.deadline = monotonic_now + 5.0 if intent else None

    def suppress(self, zone, live_boss, monotonic_now):
        if self.deadline is None or zone != self.intent[0]:
            return False
        if live_boss or monotonic_now >= self.deadline:
            self.deadline = None
            return False
        return True


def boss_retreat(view, frame, goal, blocked, now):
    if (goal.point is None or goal.last_seen is None or not 0 <= now-goal.last_seen <= .45
            or math.dist(goal.point, view.navigation["originImg"]) < 1):
        return None
    return boss_search_step(view, frame, goal.point, blocked, now, 0, retreat=True)


def _ice_walk_due(volley, now):
    return (volley.active and volley.locked and
            now >= volley.last_step + (.10 if volley.last_step == volley.started else .18))


def boss_search_step(view, frame, anchor, blocked, now, turn, approach=None, *, retreat=False, orbit=None):
    center = cx, cy = view.navigation["originImg"]
    h = frame.shape[0]
    loot = detect_ground_loot_label_candidates_bgr(frame, view.zones)

    def clear(point):
        x, y = point
        dx, dy = x-cx, y-cy
        if blocked.get(_nearest_explore_dir_idx(dx, dy), 0) > now:
            return False
        if orbit is not None and _escape_clearance(getattr(view, "patterns", ()), center, point, h*.038) < 0:
            return False
        if not safe_move_point(view, point) or attack_marker(view.zones, point) or ground_label_at(frame, point):
            return False
        if any(u-6 <= x <= u+w+6 and v-6 <= y <= v+b+6 for u, v, w, b in loot):
            return False
        if any(_point_hits_hazard(cx+dx*i/8, cy+dy*i/8, view.hazards) for i in range(1, 8)):
            return False
        return _escape_floor_score(view.hsv, view.zones, center, point) > 0

    if orbit is not None:
        if anchor is None or math.dist(center, anchor) < 1:
            return None
        chord = orbit.step(center, anchor, h, clear)
        if chord:
            return chord
        # A narrow corridor can admit a lateral step but block both inward chords.
        base = math.atan2(cy-anchor[1], cx-anchor[0])
        for side in (orbit.side, -orbit.side):
            angle = base + side*math.pi/2
            for radius in (.18, .12):
                point = round(cx+h*radius*math.cos(angle)), round(cy+h*radius*math.sin(angle))
                if clear(point):
                    orbit.side = side
                    return point
        # Fan out behind the player, keeping straight retreat as the last resort.
        for degrees in (60, 45, 30, 0):
            for side in ((orbit.side, -orbit.side) if degrees else (orbit.side,)):
                angle = base + side*math.radians(degrees)
                for radius in (.12, .08):
                    point = round(cx+h*radius*math.cos(angle)), round(cy+h*radius*math.sin(angle))
                    if clear(point):
                        orbit.side = side
                        return point
        return None
    if approach and clear(approach):
        return approach
    base = math.atan2(anchor[1]-cy, anchor[0]-cx) if anchor else 0.
    angles = (180, 150, -150, 120, -120) if retreat else (90, -90, 60, -60, 120, -120, 180, 0)
    for i in range(len(angles)):
        angle = base + math.radians(angles[(turn+i) % len(angles)])
        for radius in (.18, .12):
            point = round(cx+h*radius*math.cos(angle)), round(cy+h*radius*math.sin(angle))
            if clear(point):
                return point
    return None


def combat_step(analysis,aim,previous):
    h,w=analysis.zones.forbidden.shape
    cx,cy=analysis.navigation["originImg"]
    angle=math.atan2(aim[1]-cy,aim[0]-cx)
    ax,ay=aim[0]-cx,aim[1]-cy
    px,py=(previous[0]-cx,previous[1]-cy) if previous else (0.0,0.0)
    prev_cross=ax*py-ay*px if previous else 0.0
    enemies=[(b["aimX"]+2*b.get("vx",0),b["aimY"]+2*b.get("vy",0)) for b in analysis.boxes]
    nearest=min((math.dist((cx,cy),p) for p in enemies),default=w)
    best,score=None,-math.inf
    for turn in (65,-65,90,-90,120,-120,150,-150,180):
        heading=angle+math.radians(turn)
        for radius in (.28,.22,.16,.12):
            dx,dy=math.cos(heading)*radius*h,math.sin(heading)*radius*h
            point=round(cx+dx),round(cy+dy)
            if not safe_move_point(analysis,point):
                continue
            if any(_point_hits_hazard(cx+dx*i/5,cy+dy*i/5,analysis.hazards) for i in range(1,5)):
                continue
            floor=_escape_floor_score(analysis.hsv,analysis.zones,(cx,cy),point)
            gap=min((math.dist(point,p) for p in enemies),default=w)
            if not floor or gap<min(nearest,w*.17):
                continue
            value=min(gap,w*.24)+floor*30-abs(math.dist(point,aim)-w*.24)*.45
            if previous:
                cand_cross=ax*dy-ay*dx
                cross_min=0.05*math.hypot(ax,ay)*math.hypot(dx,dy)
                if prev_cross and abs(cand_cross)>cross_min:
                    if cand_cross*prev_cross>0:
                        value+=18.0
                    else:
                        value-=14.0
                if px*dx+py*dy<0:
                    value-=14.0
                if math.dist(previous,point)<h*.06:
                    value-=h*.07
            if value>score:
                best,score=point,value
    return best


def _escape_angles(danger, center, group):
    mode, axis, _ = roll_axis(danger, center)
    if group or (axis is None and mode == "away"):
        return [tuple(map(math.radians, range(0, 360, 10)))]
    if axis is None:
        return []
    if mode == "lateral":
        return [(axis+math.pi/2, axis-math.pi/2)]
    return [(axis,)] + [(axis+a, axis-a) for a in map(math.radians, (30, 45, 60, 75))]


def _sample_wall_time(shot, wall, mono):
    stamp = shot.get("scanTime")
    if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
        return wall
    return wall - max(0., mono - stamp)


def _impact_cue(cue, observed, *, incoming=False):
    # The optical-flow fallback already sees the attack moving toward us.
    if incoming:
        cue.delay_sec = 0.
        return cue
    if (getattr(cue, "learned_kind", None) == "slam" and not getattr(cue, "red_glow", False)
            and getattr(observed, "kind", None) == "slam" and observed.eta is not None
            and 0 <= observed.eta <= .15 and math.dist(cue.center, observed.center) <= 85):
        cue.delay_sec = observed.eta
    return cue


def _impact_roll(danger, center, point, height):
    mode, axis, _ = roll_axis(danger, center)
    long = math.dist(point, center) >= height * .20
    if axis is None:
        return long and mode != "lateral"
    projection = (point[0]-center[0])*math.cos(axis) + (point[1]-center[1])*math.sin(axis)
    if mode == "lateral":
        return long and abs(projection) <= 1
    red = getattr(danger, "red_glow", False) or getattr(danger, "learned_kind", None) == "red_glow"
    return long or (red and projection > 0)


def choose_boss_escape(analysis: FrameAnalysis, group=None, *, roll_ready=True) -> Optional[Tuple[int, int]]:
    if analysis.danger is None:
        return None
    h, w = analysis.zones.forbidden.shape
    center = round(w*0.50), round(h*0.47)
    ri = analysis.navigation["renderInfo"]
    x0, y0, x1, y1 = ri["roiRect"]
    blocked = ri["wallGrid"]
    best = None
    score = 0.0
    threats = [p for p in analysis.patterns if not group or p.kind != "charge" or p.forecast is not None]
    poison = analysis.danger.kind=="poison"
    angles = _escape_angles(analysis.danger, center, group)
    long = (.30, .25, .205)
    short = (.16, .11)
    distances = (long,) if group else ((long, short) if roll_ready else (short, long))
    for options, radius in ((a, r) for batch in distances for a in angles for r in batch):
        for angle in options:
            point = round(center[0]+math.cos(angle)*radius*h), round(center[1]+math.sin(angle)*radius*h)
            if not safe_move_point(analysis, point):
                continue
            step=_map_step(analysis.navigation,center,point)
            gx = (step[0]-x0)*blocked.shape[1]//(x1-x0)
            gy = (step[1]-y0)*blocked.shape[0]//(y1-y0)
            if blocked[gy, gx] and not group:
                continue
            margin = _escape_clearance(threats, center, point, h*0.038)
            if group and margin > 0:
                gap = _pack_exit_score(group, center, point, h)
                if gap <= .08:
                    continue
                margin = gap * (0.5 if blocked[gy, gx] else 1)
            if margin <= score:
                continue
            value = margin * _escape_floor_score(analysis.hsv,analysis.zones,center,point,poison=poison)
            if value > score:
                best, score = point, value
        if best is not None:
            break
    return best


def _boss_pattern_payload(danger, shot, point, action):
    if danger is None:
        return None
    def screen_point(xy):
        x, y = img_to_screen_xy(int(xy[0]), int(xy[1]), shot)
        return {"x": x, "y": y}
    from .poe2_boss_patterns import attack_segment
    segment = attack_segment(danger)
    return {
        **({"attackFrom": screen_point(segment[0]), "attackTo": screen_point(segment[1])} if segment is not None else {}),
        "kind": danger.kind,
        "impactMs": round(1000*danger.eta),
        "state": {"Space": "ROLL", "evade_step": "STEP"}.get(action, "HOLD"),
        "escapePoint": screen_point(point) if point else None,
        "area": [screen_point(xy) for xy in danger.area.reshape(-1, 2)],
        "source": [screen_point(xy) for xy in danger.outline.reshape(-1, 2)] if danger.forecast is not None else [],
    }


def _verified_body(b):
    return (b.get("kind") != "boss_hold" and not b.get("dying")
            and (b.get("confirmed") or b.get("outlineVerified") or b.get("damageConfirmed")
                 or b.get("markLocked") or b.get("state") in ("ALIVE_CONFIRMED", "FROZEN")))


def _inherit_outline(body, boxes, *, acquire=False):
    nearby = [b for b in boxes if b.get("kind") in ("motion", "hover")
              and (acquire or b.get("trackId") == body["trackId"])
              and math.dist((body["aimX"], body["aimY"]), (b["aimX"], b["aimY"])) < 30]
    if len(nearby) == 1:
        b = nearby[0]
        if _verified_body(b) and _is_attack_eligible(b, None, None, 0)[0]:
            body.update(trackId=b["trackId"], frozen=bool(b.get("frozen")), marked=bool(b.get("marked")))


def _frozen_key(box, skills, volley, now, dist, count, hp, mp, waiting_impact, audit=None, boss_bar=None):
    if not box or not box.get("frozen"):
        return None
    key = None
    if waiting_impact:
        reason = "imminent_impact"
    elif getattr(volley, "boss_lock", False) and not (
        boss_bar and boss_bar[0] == "boss"
        and same_title(boss_bar, (volley.last_box or {}).get("bossTitle"))
        and (same_title(boss_bar, box.get("bossTitle")) or
             (box.get("bossTitle") is None and box.get("largeBody") and box.get("hits", 0) >= 2))
    ):
        reason = "boss_unverified"
    elif (not _verified_body(box) or not _is_attack_eligible(box, volley, audit, now)[0]
          or (volley.active and volley.target != box.get("trackId"))):
        reason = "ineligible_target"
    elif mp < .18 or hp < .38:
        reason = "low_mana" if mp < .18 else "low_hp"
    else:
        key = skills.choose(now, dist, count, hp, mp, True, False,
                            frozen=True, marked=bool(box.get("marked")), allow_mark=True)
        if key not in skills.ready or skills.role(key) not in ("mark", "buff", "channel"):
            key = None
        reason = skills.role(key) if key else "no_combo_ready"
    if now >= getattr(volley, "_next_frozen_log", -math.inf):
        volley._next_frozen_log = now + 1.5
        log_event("agent", "frozen_decision", target=box.get("trackId"), decision=key or "defer", reason=reason)
    return key


def _boss_step_allowed(volley, skills, bar, now):
    return volley.sustain_boss(bar, now) and _can_continue_ice(skills, True, bar)


def _can_continue_ice(skills, holding_boss, boss_bar):
    # holding_boss comes from sustain_boss. Its missing-bar grace alone
    # cannot justify ignoring readiness.
    return skills.slots.get("RMB") == "Ice_Shot" and (
        "RMB" in skills.ready or (holding_boss and boss_bar is not None)
    )


def resolve_combat_action(
    box: Dict[str, Any],
    aim: Tuple[int, int],
    boxes: List[Dict[str, Any]],
    perception: FrameAnalysis,
    skills: SkillBar,
    volley: IceVolley,
    *,
    now: float,
    dist: float,
    hp: float,
    mp: float,
    retreat: bool,
    action: Optional[str],
    point: Optional[Tuple[int, int]],
    move_due: bool,
    just_strafed: bool,
    shots_since_orbit: int,
    limit: int,
    previous_side: Optional[Tuple[int, int]],
    waiting_impact: bool = False,
) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """전투 타겟과 동결/집중 사격 상태를 반영해 이번 틱의 공격·이동 액션을 결정합니다."""
    established = bool(
        box.get("frozen")
        or "bossTitle" in box
        or box.get("largeBody")
        or box.get("kind") == "boss_hold"
        or (box.get("kind") == "hp_bar" and box.get("hits", 0) >= 2)
    )
    allow_mark = bool(
        box.get("kind") != "motion"
        or box.get("frozen")
        or "bossTitle" in box
        or box.get("largeBody")
    )
    if box.get("frozen") and not action and not retreat:
        key = _frozen_key(box, skills, volley, now, dist, len(boxes), hp, mp, waiting_impact)
        if key:
            if volley.active:
                volley.release("frozen_combo")
            return key, aim
        if volley.active:
            return "RMB", volley.aim
        direct = counter_skill(skills, now)
        return (direct, aim) if direct else (None, None)
    if not action and not retreat and volley.active and getattr(volley,"outline_lock",False):
        return "RMB",volley.aim
    if not action and not retreat and volley.active and not volley.locked:
        return "RMB", aim
    if box.get("kind") in ("motion","hover") and not action and not retreat:
        direct = counter_skill(skills,now)
        return (direct,aim) if direct else (None,None)
    choice = skills.choose(
        now,
        dist,
        len(boxes),
        hp,
        mp,
        established,
        retreat,
        frozen=bool(box.get("frozen")),
        marked=bool(box.get("marked")),
        allow_mark=allow_mark,
    )
    if (not action and not retreat and (len(boxes) >= 2 or (not volley.active and not shots_since_orbit)) and not box.get("frozen")
            and choice and skills.role(choice) == "mark" and (volley.active or not shots_since_orbit)):
        choice = counter_skill(skills, now) or choice
    if not action and skills.role(choice) == "retreat":
        action, point = choice, aim
    periodic_mark = bool(not box.get("frozen") and choice and skills.role(choice) == "mark")
    if periodic_mark and volley.active and volley.locked and getattr(volley, "boss_lock", False):
        periodic_mark = False
    if not action and periodic_mark and volley.active:
        volley.release("periodic_mark")
    if volley.active and volley.locked and not action and not periodic_mark:
        choice = "RMB"
    # Held shots are scheduled after all combat branches, including outline and frozen targets.
    side_due = (not volley.active and choice != "RMB" and not just_strafed
                and shots_since_orbit > 0 and (dist < .13 or shots_since_orbit >= limit))
    if not action and move_due and side_due:
        side = combat_step(perception, aim, previous_side)
        if side:
            action, point = "strafe", side
    if not action and choice:
        action, point = choice, aim
    return action, point


def sync_atlas_pending_state(vision: ReflexVision, mode: str, boxes: List[Dict[str, Any]], danger: Any, now: float, loot_grace_until: float) -> None:
    """Clear pending TabAtlas movement measurement during combat, danger evasion, or loot grace."""
    if mode != "MOVE" or boxes or danger is not None or now < loot_grace_until:
        vision.atlas.pending = None


def counter_skill(skills, now):
    for role in ("primary","area"):
        for key,name in skills.slots.items():
            if key in skills.ready and skills.role(key)==role and now >= skills.until.get(name,0):
                return key
    return None


def _is_attack_eligible(
    box: Optional[Dict[str, Any]],
    volley: Any,
    audit: Any,
    now: float,
) -> Tuple[bool, str]:
    """모든 공격 스킬·채널링·유지·전투 이동이 공유하는 단일 생존 허용 게이트."""
    if getattr(volley, "rmb_state", "OFF") == "WAIT_REL":
        return False, "worker_release_wait"
    if box is None:
        return False, "no_alive_evidence"
    st = str(box.get("state") or "").strip().upper()
    if st in ("DISCOVERED", "CANDIDATE", "OCCLUDED", "LOST", "DYING_SUSPECT", "DEAD_CONFIRMED"):
        return False, "no_alive_evidence"
    if not box.get("attackAllowed", True) or box.get("misses"):
        return False, "no_alive_evidence"
    if box.get("kind") == "motion" and hasattr(audit, "is_corpse_suppressed"):
        if audit.is_corpse_suppressed((box.get("aimX", 0), box.get("aimY", 0)), now):
            return False, "corpse_suppressed"
    return True, ""


def _body_hover_ready(proposal, volley, audit, now):
    # Only called for a point already checked against the live bar and scene.
    return bool(proposal and proposal.get("bodySearch") and proposal.get("kind") == "motion"
                and proposal.get("state") == "CANDIDATE" and proposal.get("attackAllowed") is False
                and not proposal.get("misses") and not volley.active
                and volley.rmb_state == "OFF" and volley.worker_confirmed
                and not audit.is_corpse_suppressed((proposal["aimX"], proposal["aimY"]), now))


class BossReviveGate:
    """Keep portal permission separate from combat and movement decisions."""

    def __init__(self):
        self.zone = None
        self.blocked = False
        self.interrupt()

    def interrupt(self):
        self.start = None
        self.frames = 0

    def died(self, zone, boss):
        self.blocked = bool(boss or (self.blocked and (not zone or zone == self.zone)))
        self.zone = (zone or self.zone or "") if self.blocked else None
        self.interrupt()
        return self.blocked

    def frame(self, zone, now, boss, playable):
        if self.zone is None:
            return False
        if zone and self.zone and zone != self.zone:
            self.zone = None
            self.blocked = False
            self.interrupt()
            return False
        if zone:
            self.zone = zone
        if boss:
            self.blocked = True
        if boss or not zone or not playable:
            self.interrupt()
        elif self.blocked:
            # Boss HUD can arrive more than two seconds after revival.
            if self.start is None:
                self.start = now
            self.frames += 1
            if self.frames >= 3 and now - self.start >= 3.0:
                self.blocked = False
        return self.blocked


def recent_move(stats, now, *, ui=False, clear=False, reply=None, ordinary=False,
                point=None, origin=None, zone=None, instance=None):
    record=stats.get("autoMove")
    if clear or (record and (not 0 <= now-record["at"] <= 3
            or (zone and record["zone"] and zone!=record["zone"])
            or (instance and record["instance"] and instance!=record["instance"]))):
        record=None
    if reply and reply.get("ok") and reply.get("moveHoldAction")!="move_keep":
        record=(dict(at=now,point=list(map(int,point)),origin=list(map(int,origin)),
                     zone=zone,instance=instance) if ordinary else None)
    if record and ui:
        record.setdefault("uiAt",now)
    stats["autoMove"]=record
    stats["autoMoveAt"]=record and record["at"]
    stats["uiAutoMoveAt"]=record["at"] if record and "uiAt" in record else None


def waypoint_detour(analysis, point, block, now):
    if not block or not 0 <= now-block["closed"] <= 8:
        return point
    ox,oy=analysis.navigation["originImg"]
    dx,dy=point[0]-ox,point[1]-oy
    bx,by=(a-b for a,b in zip(block["point"],block["origin"]))
    def blocked(x,y):
        return x*bx+y*by > .90*math.hypot(x,y)*math.hypot(bx,by)
    if not blocked(dx,dy):
        return point
    for angle in (45,-45,75,-75,110,-110,150,-150):
        a=math.radians(angle)
        x=round(dx*math.cos(a)-dy*math.sin(a))
        y=round(dx*math.sin(a)+dy*math.cos(a))
        candidate=(ox+x,oy+y)
        if not blocked(x,y) and safe_move_point(analysis,candidate):
            return candidate
    return None


def main(*, manual_navigation=False) -> None:
    global _legacy_feedback
    global _LAST_CURSOR_XY
    cv2.setNumThreads(4)
    if os.name == "nt":
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    if "--managed" not in sys.argv:
        STOP_FLAG.unlink(missing_ok=True)
    tuning = load_tuning()
    skills = SkillBar()
    logged_input_mode = None
    vision = ReflexVision()
    portals = PortalRoute(log_event)
    from .motion_check import MotionCheck
    motion_check = MotionCheck()
    from .atlas_store import AtlasStore
    if "--managed" in sys.argv:
        vision.atlas_store=AtlasStore(BASE_DIR)
    interactions = InteractionAttempts()
    town_gate = TownGate()
    quest = QuestGoalTracker(ocr_interval_sec=0.6, enable_async_ocr=True)
    finished_target = None
    portal_resume_at = 0.0
    departure_grace = DepartureGrace()
    revive_gate = BossReviveGate()
    previous_hover = None
    hover_id = -1000
    from .bar_detail import empty_bar_candidates, read_sliver, matching_sliver
    detail_job = None
    detail_due = 0.0
    from .field_scan import FieldScan
    scanner = FieldScan(
        lambda: capture_game_frame(live=True),
        lambda image,hsv: detect_monsters_with_boxes_bgr(image,hsv=hsv),
        detect_moving_monsters_with_boxes_bgr,
        STOP_FLAG.exists,
        native=_native_frames, cache=_preview_cache, validate=_validate_native_frame,
    ) if "--managed" in sys.argv else None
    stats = {
        "running": True, "pid": os.getpid(), "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "MODULES_NOT_READY_PAUSE", "attacks": 0, "moves": 0, "flasks": 0,
        "dodges": 0, "strafes": 0, "skillUses": {}, "escapeSkills": 0, "deaths": 0, "unstucks": 0,
        "frozenTargets": 0, "markedTargets": 0, "lastSnipe": None, "lastAction": "starting", "lastHpRatio": 1.0, "lastMpRatio": 1.0, "lastError": None,
    }
    shutdown_reason = "stopped_by_flag"
    error_streak = 0
    loss_time = None
    dead_streak = 0
    history = deque(maxlen=12)
    policy=BossPolicy(BASE_DIR)
    from .boss_death import DeathPatterns, learned_windup
    from .impact_clock import ImpactClock
    orbit = AttackOrbit()
    impact = ImpactClock()
    death_patterns = DeathPatterns(BASE_DIR)
    from .mark_lock import MarkLock
    from .red_windup import RedWindup
    red_windup = RedWindup()
    last_away = None
    from .boss_goal import BossGoal
    from .roll_relock import RollRelock
    relock = RollRelock()
    from .body_search import BodySearch
    body_search = BodySearch()
    boss_patch = None
    boss_goal = BossGoal()
    from .probe_memory import ProbeMemory
    probes = ProbeMemory()
    mark_lock = MarkLock()
    motion=BossMotion(BASE_DIR)
    motion_shots = 0
    motion_cooldown = 0.0
    next_move = last_nav = last_dodge = last_escape = loot_wait = loot_grace_until = danger_until = 0.0
    move_held = False
    waypoint_block = None
    next_move_start_allowed = 0.0
    last_move_release_ts = 0.0
    post_release_ready_ts = 0.0
    last_move_keep_ts = 0.0
    last_hold_steer_pt: Optional[Tuple[int, int]] = None
    last_click_img_pt: Optional[Tuple[int, int]] = None
    loot_grace_checked = False
    shots_since_orbit = 0
    just_strafed = False
    evaded_pattern = None
    previous_side=None
    render_job = None
    last_ready = 0.
    last_sample = 0.
    pending_bar = None
    audit=PlayAudit(BASE_DIR)
    volley=IceVolley()
    flight_recorder = CombatFlightRecorder(BASE_DIR / "flight_recorder") if CombatFlightRecorder is not None else None
    last_stop_reason = ""
    write_json_safe(STATUS_FILE, stats)

    def release_move_hold(reason_tag: str = "", wait_before_click: bool = False, next_pt: Optional[Tuple[int, int]] = None, span_w: float = 960.0) -> None:
        nonlocal move_held, next_move_start_allowed, last_move_release_ts, post_release_ready_ts
        if move_held or stats.get("moveHeld"):
            try:
                call_worker("move_release", {})
            except Exception:
                pass
            move_held = False
            stats["moveHeld"] = False
            last_move_release_ts = time.time()
            base_rel_gap = human_delay(POST_MOVE_RELEASE_CLICK_DELAY_MIN, POST_MOVE_RELEASE_CLICK_DELAY_MAX)
            dist_add = 0.5 * click_distance_extra_delay(last_click_img_pt, next_pt, ref_span=span_w) if next_pt is not None else 0.0
            rel_gap = max(POST_MOVE_RELEASE_CLICK_DELAY_MIN, min(0.16, base_rel_gap + dist_add))
            post_release_ready_ts = max(post_release_ready_ts, last_move_release_ts + rel_gap)
            next_move_start_allowed = max(
                next_move_start_allowed,
                post_release_ready_ts,
                last_move_release_ts + human_delay(MIN_MOVE_START_GAP_MIN, MIN_MOVE_START_GAP_MAX) + dist_add,
            )
        elif next_pt is not None and last_move_release_ts > 0 and (time.time() - last_move_release_ts) < 0.25:
            dist_add = 0.5 * click_distance_extra_delay(last_click_img_pt, next_pt, ref_span=span_w)
            if dist_add > 0:
                post_release_ready_ts = min(last_move_release_ts + 0.16, post_release_ready_ts + dist_add)
        if wait_before_click:
            rem = post_release_ready_ts - time.time()
            if rem > 0:
                time.sleep(rem)

    def pause(mode, reason, game_frame=None):
        nonlocal motion_shots, motion_cooldown, next_move, just_strafed, shots_since_orbit
        nonlocal evaded_pattern, pending_bar, danger_until, loot_wait, loot_grace_until, loot_grace_checked, last_click_img_pt
        danger_until=0.
        loot_wait = loot_grace_until = 0.0
        loot_grace_checked = False
        last_click_img_pt = None
        pending_bar = None
        motion.reset()
        impact.reset()
        orbit.reset()
        motion_check.reset()
        stats.pop("bossRequest",None)
        volley.release(mode)
        release_move_hold(mode)
        if stats.get("channelHeld"):
            call_worker("channel_release", {})
            stats["channelHeld"] = False
        stats.update(iceHeld=False,iceLocked=False,moveHeld=False)
        audit.interrupt()
        stats["combatAudit"]=audit.summary()
        stats.pop("questAudit",None)
        vision.reset(keep_route=mode == "MODULES_NOT_READY_PAUSE" and time.monotonic()-last_ready < 1.25)
        evaded_pattern = None
        quest.invalidate_frame()
        map_targets.scope({}, invalid=True)
        hybrid.reset()
        stats.update(hybrid.stats())
        motion_shots = shots_since_orbit = 0
        next_move = motion_cooldown = 0.0
        just_strafed = False
        misbehavior = "UI_OPEN" if mode == "UI_OPEN_SAFE_PAUSE" else None
        recent_move(stats,time.time(),ui=mode=="UI_OPEN_SAFE_PAUSE",
                    clear=manual_navigation or mode in ("TOWN_SAFE_PAUSE","DEAD","DEATH"))
        if stats["mode"] != mode or stats["lastAction"] != reason:
            log_event("agent", "pause", mode=mode, reason=reason)
        stats.update(mode=mode, detectedMonsters=0, frozenTargets=0, markedTargets=0, targetSource="none", lastAction=reason, bossPattern=None,
                     misbehavior=misbehavior, stuckCount=0)
        write_debug_boxes([], None, mode, 0, misbehavior=misbehavior, game_frame=game_frame,
                          zone=stats.get("currentZone", ""), goal_text=stats.get("goalText", ""))
        write_json_safe(STATUS_FILE, stats)
        time.sleep(0.12)

    def render_view(img, nav, visited, move, zone, goal, count, danger):
        view = render_nav_debug_view_bgr(img, nav, visited_grid=visited, move_xy_img=move,
                                         zone_name=zone, goal_text=goal, monster_count=count, threat=danger, out_w=720, out_h=432)
        atlas=nav.get("atlasView")
        if atlas is not None and nav.get("saveAtlas"):
            save_nav_debug_view_jpg(atlas,BASE_DIR/"reflex_atlas.jpg",94)
        status = "aligned" if nav.get("alignmentStatus") == "aligned" else "stale"
        return save_nav_debug_view_jpg(compose_map_pair(view,atlas,status))

    from .map_monsters import MapMonsters
    map_targets = _MapTargets(MapMonsters(), stats)
    from .hybrid_detector import HybridDetector
    hybrid = HybridDetector()
    next_ai_probe = 0.
    stats.update(aiHoverAccepted=0, aiHoverRejected=0, aiProbes=0)
    if not manual_navigation:
        _legacy_feedback = start_legacy_feedback(sys.modules[__name__])
    feedback = _legacy_feedback
    try:
        while not STOP_FLAG.exists():
            if feedback:
                feedback.tick()
            record=stats.get("autoMove")
            if record and record.get("uiAt"):
                ack=read_json_safe(BASE_DIR/"waypoint_closed.json") or {}
                if ack.get("at")==record["at"]:
                    waypoint_block=dict(record,closed=ack["closed"])
                    recent_move(stats,time.time(),clear=True)
            recent_move(stats,time.time(),clear=manual_navigation)
            stats.update(hybrid.stats())
            status = call_worker("status", {}, timeout=1.65 if error_streak else 1.15)
            shut, error_streak, reason = is_worker_shutdown_signal(status, error_streak)
            if shut:
                shutdown_reason = reason
                break
            if not status.get("ok"):
                if status.get("error")=="HTTP_ERROR" and error_streak==1:
                    log_event("agent","worker_status_delayed",streak=error_streak)
                    continue
                pause("MODULES_NOT_READY_PAUSE", "worker_offline")
                continue
            if "mouseX" in status and "mouseY" in status:
                _LAST_CURSOR_XY = int(status["mouseX"]), int(status["mouseY"])
            cfg = load_tools_state()
            volley.reconcile_worker_status(status)
            if volley.active and (not status.get("iceHeld") or not cfg["auto_attack"]):
                volley.release("expired_or_disabled")
                last_stop_reason = volley.stop_reason or "expired_or_disabled"
            if "moveHeld" in status:
                worker_move_held = bool(status.get("moveHeld"))
                if move_held and not worker_move_held:
                    move_held = False
                    last_move_release_ts = time.time()
                    post_release_ready_ts = max(
                        post_release_ready_ts,
                        last_move_release_ts + human_delay(POST_MOVE_RELEASE_CLICK_DELAY_MIN, POST_MOVE_RELEASE_CLICK_DELAY_MAX),
                    )
                    next_move_start_allowed = max(
                        next_move_start_allowed,
                        post_release_ready_ts,
                        last_move_release_ts + human_delay(MIN_MOVE_START_GAP_MIN, MIN_MOVE_START_GAP_MAX),
                    )
                elif not cfg["auto_move"] and worker_move_held:
                    release_move_hold("auto_move_disabled")
                else:
                    move_held = worker_move_held
                stats["moveHeld"] = move_held
            stats["tools"] = cfg
            ready, why = check_all_modules_ready(cfg)
            if not ready:
                pause("MODULES_NOT_READY_PAUSE", why)
                continue
            stream = read_json_safe(STREAM_STATUS_FILE) or {}
            if any(stream.get(k) for k in ("manual","travel","waypoint","pendingTownTask","farmDestination")):
                recent_move(stats,time.time(),clear=True)
            if stream:  # A failed status read cannot establish a new travel intent.
                departure_grace.observe(stream, time.monotonic())
            if PAUSE_FLAG.exists() or stream.get("pendingTownTask") or (stream.get("pendingTrade") or {}).get("status") == "joined":
                pause("PAUSED_FOR_SUPERVISOR", "yielded_to_supervisor")
                continue
            if is_town_or_ui_safe_pause(stream) and (stream.get("supervisorMode") != "local" or stream["lastVisionDecision"]["scene"] == "town"):
                scene = stream["lastVisionDecision"]["scene"]
                pause("UI_OPEN_SAFE_PAUSE" if scene == "ui_open" else "TOWN_SAFE_PAUSE", "town_or_ui_click_blocked")
                continue
            if scanner is not None:
                shot, img, hsv, reason = scanner.take()
            else:
                shot, img, hsv, reason = capture_game_frame(live="live" in stream)
            sample_time = _sample_wall_time(shot, time.time(), time.monotonic())
            scan_hp = shot.pop("_fresh_hp",None)
            scan_motion = shot.pop("_fresh_motion",None)
            if "scanCount" in shot:
                stats.update(scanCount=shot["scanCount"],scanIntervalMs=round(shot["scanIntervalMs"],1),
                             scanMs=round(shot["scanMs"],1),motionCount=shot["motionCount"])
            for metric in ("captureFps", "captureCount", "captureMs", "captureIntervalMs",
                           "analysisMs", "droppedFrames", "captureBackend"):
                if metric in shot:
                    stats[metric] = shot[metric]
            if shot.get("ok") and shot.get("gameHwnd") and not shot.get("cropFallback"):
                stats["gameHwnd"] = shot["gameHwnd"]
            shut, error_streak, error = is_worker_shutdown_signal(shot, error_streak)
            if shut:
                shutdown_reason = error
                break
            if reason:
                revive_gate.interrupt()
                if reason == "LOADING_SAFE_PAUSE" and img is not None:
                    from .poe2_checkpoint import death_banner
                    if loss_time is None:
                        loss_time = time.time()
                    confirmed = not stats.get("deathFrame") and death_banner(img)
                    dead_streak = dead_streak + 1 if confirmed else 0
                    if dead_streak >= 3:
                        vision.atlas.arm_retry(stats.get("currentZone"),instance_key(getattr(quest,"log_path",None)),time.time())
                        if "--managed" in sys.argv:
                            buffered = scanner.recent_combat(loss_time-4,loss_time) if scanner else ()
                            death_patterns.died(stats.get("currentZone"), time.time(),buffered,loss_time)
                        blocked = revive_gate.died(
                            stats.get("currentZone"),
                            stats.get("bossFight") or stats.get("bossMarkLocked") or boss_goal.active)
                        boss_goal.clear()
                        stats.update(bossFight=False, deathTravelBlocked=blocked)
                        relock.clear()
                        mark_lock.reset()
                        recent_move(stats,time.time(),clear=True)
                        stats["deaths"] += 1
                        log_event("agent", "death", zone=stats.get("currentZone"), deaths=stats["deaths"])
                        if "live" in stream:
                            archive = BASE_DIR / "screenshots" / f"screen_{int(time.time()*1000)}.jpg"
                            archive.write_bytes(Path(shot["path"]).read_bytes())
                            shot["path"] = str(archive)
                        if history:
                            unique=bool(policy.samples and time.time()-policy.samples[-1]["t"]<=6)
                            diagnose_and_tune_on_death(list(history), tuning, shot["path"],unique=unique)
                        if policy.learn(time.time()):
                            stats["bossReview"]={k:policy.pending[k] for k in ("id","kind","drop")}
                            log_event("agent","boss_review",**stats["bossReview"])
                        policy.samples.clear()
                        history.clear()
                        stats["deathFrame"] = shot["path"]
                        cfg.update(auto_detect_monsters=False, auto_attack=False, auto_move=False, force_move_until=0.0)
                        write_json_safe(TOOLS_STATE_FILE, cfg)
                        reason = "DEATH_DIAGNOSED"
                        dead_streak = 0
                else:
                    dead_streak = 0
                ui_frame = {"path":shot["path"]} if reason == "UI_OPEN_SAFE_PAUSE" and "live" in stream else None
                pause(reason, shot.get("error") or reason, ui_frame)
                continue
            dead_streak = 0
            loss_time = None
            last_ready = time.monotonic()
            now = time.time()
            reserved = impact.reserve(now)
            quest.portal_worker = call_worker if not reserved and now >= portal_resume_at and departure_grace.intent is None else None
            goal = quest.step(img, now=now)
            if town_gate.observe(goal, now) == "timeout":
                vision.town_exit_vec = vision.town_exit_pin = None
                vision.reset_steering()
                quest.invalidate_frame()
                goal["worldSigns"] = []
            map_changed = map_targets.scope(goal)
            if map_changed:
                hybrid.reset()
            stats["mapTemplateAccepted"] = 0
            zone = goal.get("currentZone", "")
            instance=goal.get("instanceKey")
            recent_move(stats,time.time(),zone=zone,instance=instance)
            if waypoint_block and (time.time()-waypoint_block["closed"]>8
                    or zone and zone!=waypoint_block["zone"]
                    or instance and instance!=waypoint_block["instance"]):
                waypoint_block=None
            portals.transition(zone, now)
            boss_bar = special_bar(img)
            live_boss = bool(boss_bar and boss_bar[0] == "boss" and boss_bar[1] > 0)
            departing = departure_grace.suppress(
                zone, live_boss or (boss_goal.active and boss_goal.zone == zone), time.monotonic())
            if departing:
                release_move_hold("death_travel")
                relock.clear()
                vision.last_boss_seen_vec = None
                vision.atlas.encounter = None
                if vision.atlas.retrying:
                    vision.atlas.set_destination(None, now, "death_travel")
                if vision.atlas.relocating and not vision.atlas.cache_restore:
                    vision.atlas = TabAtlas()
                    vision.atlas_pages.clear()
            is_farming_override = bool(stream.get("farmingFallback") and stream.get("fallbackZone")==zone and not stream.get("farmReturning"))
            farm_text = "골드 마련 · 미탐험 통로" if stream.get("goldFarming") else "파밍 · 미탐험 통로"
            if hasattr(quest, "set_farming_mode"):
                quest.set_farming_mode(is_farming_override, farm_text)
                if is_farming_override:
                    goal = dict(goal, goalPoints=[], goalProfile={}, goalText=farm_text, stageId="farming:"+farm_text.replace(" · ","").replace(" ",""))
            elif is_farming_override:
                goal=dict(goal,goalPoints=[],goalProfile={},goalText=farm_text)
            goal_text = goal.get("goalText", "")
            if vision.atlas.relocating and not vision.atlas.cache_restore and instance_key(getattr(quest,"log_path",None))!=vision.atlas.retry_key:
                log_event("audit","boss_return_discarded",reason="instance_changed")
                vision.atlas=TabAtlas()
                vision.atlas_pages.clear()
            if map_changed or stats.get("currentZone") != zone:
                body_search.clear()
                motion_check.reset()
                mark_lock.reset()
                impact.reset()
                orbit.reset()
                probes.reset()
                relock.clear()
                boss_goal.clear()
                volley.release("zone_changed")
                release_move_hold("zone_changed")
                last_click_img_pt = None
                policy.samples.clear()
                vision.reset()
                audit.interrupt()
                pending_bar = None
                evaded_pattern = None
                history.clear()
                motion_shots = shots_since_orbit = 0
                just_strafed = False
                next_move = motion_cooldown = last_nav = loot_wait = loot_grace_until = 0.0
                loot_grace_checked = False
            stats.update(currentZone=zone, goalText=goal_text, misbehavior=None, lastError=None)
            move_due = cfg["auto_move"] and now >= next_move
            is_special_bar = bool(boss_bar and boss_bar[0] in ("boss", "rare"))
            if is_special_bar:
                motion_shots = 0
            motion_ok = now >= cfg["force_move_until"]
            heartbeat = read_json_safe(OVERLAY_HEARTBEAT_FILE) or {}
            if vision.previous_move is None and cfg["move_direction"] in DIR_NAMES:
                vision.direction = DIR_NAMES.index(cfg["move_direction"])
            if policy.pending:
                answer=read_json_safe(BASE_DIR/"boss_answer.json") or {}
                if policy.apply(answer.get("id"),answer.get("choice")):
                    stats.pop("bossReview",None)
                    log_event("agent","boss_review_result",**answer)
                    if answer["choice"]!="skip":
                        stats["policyUpdate"]=answer["id"]
            vision.learned=policy.match(zone,boss_bar)
            goal["impactReserved"] = reserved and not (goal.get("zoneChanged") or goal.get("instanceChanged"))
            goal["navigationPaused"]=bool(stream.get("live",{}).get("guard"))
            if now < loot_grace_until or now < loot_wait:
                vision.atlas.pending = None
            frame_id = int(shot.get("frameId") or 0)
            if goal.get("zoneChanged") or goal.get("instanceChanged"):
                detail_job = None
            if (not reserved and scan_hp is not None and (w := img.shape[1]) == 960 and not reason and cfg["auto_attack"]
                    and not _is_town_or_camp_zone(zone) and not stream.get("live",{}).get("guard")):
                candidates = empty_bar_candidates(img)
                confirmed = None
                if detail_job is not None and detail_job.done():
                    confirmed = matching_sliver(detail_job.result(), candidates, time.monotonic())
                    detail_job = None
                if confirmed:
                    bx, by, native_width = confirmed
                    bx, by = round(bx), round(by)
                    ax, ay = bx+14, by+65
                    if (not _is_in_hud_mask(ax/w,ay/img.shape[0]) and
                            not any(abs(b["aimX"]-ax)<15 and abs(b["aimY"]-ay)<18 for b in scan_hp[1])):
                        scan_hp[1].append(dict(x=ax-26,y=by+7,w=52,h=109,kind="hp_bar",
                                               aimX=ax,aimY=ay,barLeft=bx,barTop=by,barPixels=1,nativeTip=True))
                        scan_hp[0].append((ax,ay,math.hypot(ax-w*.5,ay-img.shape[0]*.47),False))
                        log_event("agent","native_bar",left=bx,top=by,nativePixels=native_width)
                if candidates and not scan_hp[1] and detail_job is None and now >= detail_due:
                    bx,by,_ = min(candidates,key=lambda b:math.hypot(b[0]-w*.5,b[1]-img.shape[0]*.4))
                    detail_job = vision.pool.submit(read_sliver,call_worker,bx,by,w,img.shape[0])
                    detail_due = now + .22
            perception = vision.analyze(
                img, hsv, goal, now, move_due, motion_ok, heartbeat.get("captureExcluded", False),
                frame_id=frame_id, recent_ice_damage_ts=getattr(audit, "last_ice_damage_ts", None),
                scan_hp=scan_hp, scan_motion=scan_motion,
            )
            h, w = img.shape[:2]
            hp, mp = estimate_hp_mp_ratio_bgr(img)
            if hp > .02:
                stats.pop("deathFrame", None)
            drop = stats["lastHpRatio"] - hp
            if (hp>0.03 and drop>=tuning["dodge_hp_drop"]) or (0.03<hp<.59 and perception.boxes):
                danger_until=now+.65
            stats.update(lastHpRatio=round(hp, 3), lastMpRatio=round(mp, 3), lastBgShiftPx=round(vision.last_shift, 2))
            cue = None
            if vision.navigation_paused:
                motion.reset()
                impact.reset()
                orbit.reset()
            else:
                death_patterns.observe(img,zone,boss_bar,sample_time)
                windup=motion.observe(img,boss_bar,zone,now,hp,perception)
                if windup:
                    windup.title=motion.title
                    windup.learned_kind = getattr(windup, "learned_kind", "windup")
                    cue = windup
            stats["bossRequest"]=motion.request
            stats["bossApiStatus"]=death_patterns.status
            stats["bossDeathRules"]=len(death_patterns.rows)
            stats["bossReviewQueue"]=len(death_patterns.pending)
            boxes = perception.boxes
            field_points = [(int(b["aimX"]), int(b["aimY"])) for b in boxes
                            if not b.get("misses") and not b.get("mapTemplate") and b.get("confirmed", True)
                            and (b.get("kind") == "hp_bar" or b.get("outlineVerified"))]
            perception.mark_lock = mark_lock
            perception.body_search = body_search
            perception.map_targets = map_targets
            was_locked = mark_lock.locked
            marked_boss = mark_lock.update(img,boss_bar,(vision.last_bg_dx,vision.last_bg_dy),now,
                                           perception.zones.forbidden,boxes)
            stats["bossMarkLocked"] = bool(marked_boss)
            if marked_boss:
                boxes[:] = [marked_boss]+[b for b in boxes if b["trackId"] != marked_boss["trackId"]]
                if not was_locked:
                    log_event("audit","boss_mark_locked",point=marked_boss["markPoint"],zone=zone)
            if (not reserved and cfg["auto_attack"] and not (volley.active and volley.boss_lock)
                    and not goal.get("navigationPaused") and not _is_town_or_camp_zone(zone)):
                hovered, previous_hover = hover_target(img,shot,perception.zones,boss_bar,previous_hover,now)
                if hovered is None:
                    hover_id -= 1
                elif not any(abs(b["aimX"]-hovered["aimX"]) < b["w"]*.5 and abs(b["aimY"]-hovered["aimY"]) < b["h"]*.5 for b in boxes):
                    hovered["trackId"] = hover_id
                    hovered["frozen"] = hovered["marked"] = False
                    boxes.insert(0,hovered)
                    if perception.debug_boxes is not None:
                        perception.debug_boxes.append(hovered)
            else:
                previous_hover = None
            if any("frozen" not in b or "marked" not in b for b in boxes):
                boss_bar_active = bool(boss_bar and boss_bar[0] in ("boss", "rare"))
                dmg_ts = max(vision.last_ice_damage_ts, float(getattr(audit, "last_ice_damage_ts", -math.inf)))
                recent_ice_hit = (now - dmg_ts) <= 4.5
                boss_prev = list(vision.prev_tracks_snapshot)
                if vision.previous_aim is not None:
                    boss_prev.append({"trackId": -1, "aimX": vision.previous_aim[0], "aimY": vision.previous_aim[1]})
                nav_ri = (perception.navigation or {}).get("renderInfo") or {}
                tab_walls = nav_ri.get("wallMaskRoi")
                tab_roi_offset = nav_ri.get("roiRect", (0, 0))[:2] if tab_walls is not None else None
                for b in boxes:
                    if "frozen" not in b:
                        b["frozen"] = detect_frozen_state_bgr(
                            img, hsv, b, vision.last_bg_dx, vision.last_bg_dy, boss_prev, boss_bar_active, recent_ice_hit,
                            tab_walls=tab_walls, tab_roi_offset=tab_roi_offset, require_ice_hit=True,
                            allow_blind_boss_hold=False,
                        )
                    if "marked" not in b:
                        state_marked = vision.mark_tracker.matches(b, now, boss_active=boss_bar_active)
                        visual_marked = detect_mark_emblem_bgr(img, hsv, b)
                        b["marked"] = bool(state_marked or visual_marked)
                boxes.sort(key=_attack_box_priority_key)
            current_outline = None
            if (not reserved and cfg["auto_attack"] and not vision.navigation_paused and not (volley.active and volley.boss_lock)
                    and "cursorX" in shot and "cursorY" in shot):
                cursor = (round((shot["cursorX"]-shot["cropX"])*w/shot["cropWidth"]),
                          round((shot["cursorY"]-shot["cropY"])*h/shot["cropHeight"]))
                current_outline = _cursor_outline(img, perception.zones, cursor, boxes, boss_bar, volley,
                                vision.tracker, audit, now)
            if marked_boss:
                boxes.sort(key=lambda b:not b.get("markLocked"))
            shift = (vision.last_bg_dx,vision.last_bg_dy) if perception.align_ok else None
            # Defer target prediction during the dodge window.
            body_candidate = None
            if boss_bar and boss_bar[0]=="boss" and boss_bar[1]>0:
                if not reserved:
                    body_candidate = body_search.predict(img,boss_bar,shift,now,perception.zones.forbidden)
            else:
                body_search.clear()
            prior=audit.last or {}
            probes.update(img,boxes,shift or (0,0),now,prior.get("target") if prior.get("hit") else None)
            if probes.pending or probes.rejected:
                kept = [b for b in boxes if b.get("outlineVerified") or not probes.blocks(img,b,now)]
                if len(kept)<len(boxes):
                    log_event("agent","probe_suppressed",count=len(boxes)-len(kept))
                    boxes[:] = kept
            stats["rejectedTextures"]=len(probes.rejected)
            body = next((b for b in boxes if b.get("kind")!="boss_hold" and _is_boss_grade_box(b)),None)
            glow = red_windup.update(img,boss_bar,body,now)
            location = red_windup.location or glow
            goal_boxes = boxes
            if location is not None:
                body = dict(aimX=location[0],aimY=location[1],largeBody=True)
                goal_boxes = [body]  # Navigation and hazard evidence only.
            stats["bossRedPct"]=red_windup.cover
            if glow:
                log_event("audit","boss_glow",zone=zone,point=glow,cover=red_windup.cover)
            if not vision.navigation_paused:
                if glow or now-death_patterns.last_alert >= 1.2:
                    hit,response=boss_alert(death_patterns,img,zone,boss_bar,shift,location if glow else None)
                    if hit and not attack_marker(perception.zones,hit[:2]):
                        cue=learned_windup(hit,boss_bar[2])
                        if glow:
                            cue.red_glow = True
                            observed = perception.danger
                            if (observed and observed.kind in ("line", "charge", "projectile")
                                    and math.dist(observed.center, hit[:2]) <= h*.15):
                                cue.learned_kind = observed.kind
                                cue.escape_mode = "lateral"
                                cue.velocity = observed.velocity
                        cue.response=response
                        # Without camera shift match() only searches templates.
                        incoming = (not glow and hit[2] == "slam" and shift is not None
                                    and death_patterns.match(img, zone, boss_bar, None) is None)
                        cue = _impact_cue(cue, perception.danger, incoming=incoming)
                        death_patterns.last_alert=now
                        log_event("audit","boss_death_alert",zone=zone,kind=getattr(cue,"learned_kind",cue.kind),
                                  escape=roll_axis(cue, (round(w*.5), round(h*.47)))[0],
                                  response=cue.response,point=hit[:2],glow=bool(glow))
                decision = time.time()
                before = impact.pending
                if boss_bar and boss_bar[0] != "boss" and cue is not None:
                    perception.danger = cue
                perception.danger = timed_danger(impact, decision, zone, boss_bar, cue,
                                                  shift, sample_time, perception.danger)
                if perception.danger is not None and perception.danger.kind == "windup":
                    perception.patterns.append(perception.danger)
                if before is not impact.pending or (cue and perception.danger is not None
                                                    and perception.danger.kind == "windup"):
                    log_event("audit", "impact_clock", pending=impact.pending is not None,
                              dueMs=round((impact.due_at-decision)*1000),
                              impactMs=round((impact.impact_at-decision)*1000))
                signal = perception.danger or impact.pending
                death_patterns.signals.observe(sample_time,zone,boss_bar,body,shift,hp,red_windup.cover,glow,
                                               getattr(signal, "learned_kind", getattr(signal, "kind", None)))
            waiting_impact = impact.pending is not None
            reserved = impact.reserve(time.time())
            # A newly confirmed glow can be a few milliseconds outside the
            # window. Never start a blocking input that would cross its edge.
            reserved = reserved or (waiting_impact and impact.reserve(time.time() + .05))
            priority = reserved or getattr(perception.danger, "kind", None) == "windup"
            perception.impact_priority = priority
            if priority:
                portal_resume_at = now + 1.2
                log_event("audit", "impact_priority", reserved=reserved,
                          elapsedMs=round((time.time()-sample_time)*1000),
                          dueMs=round((impact.due_at-time.time())*1000),
                          skipped=["attack","Q","mark","channel","explore","loot","relock"])
            perception.pending_impact = impact.pending
            tracked = boss_goal.update(boss_bar,goal_boxes,shift,now,zone)
            player = round(w*.5), round(h*.47)
            if not boss_bar:
                last_away = None
            fresh_boss = (boss_goal.point if boss_goal.last_seen is not None and
                          0 <= now-boss_goal.last_seen <= .45 else None)
            if fresh_boss is not None and math.dist(player, fresh_boss) >= 1:
                last_away = math.atan2(player[1]-fresh_boss[1], player[0]-fresh_boss[0])
            if perception.danger is not None:
                perception.danger.boss_position = fresh_boss
                perception.danger.last_away = last_away
            encounter = tracked or live_boss
            hybrid_paused = (vision.navigation_paused or goal.get("navigationPaused")
                             or perception.navigation.get("alignmentStatus") in ("ui_open", "ui_open_hold"))
            hybrid_field = (bool(zone) and not _is_town_or_camp_zone(zone)
                            and not encounter and not departing and not marked_boss
                            and not (boss_bar and boss_bar[0] == "boss")
                            and not hybrid_paused and not reason
                            and img.shape == (576, 960, 3) and hp > .03)
            if hybrid_paused:
                hybrid.reset()
            elif hybrid_field and not priority and not reserved:
                hybrid.submit(img, field_points, zone)
            retreat_point = None
            if not priority and departing and encounter and cfg["auto_move"] and not vision.navigation_paused:
                retreat_point = boss_retreat(perception, img, boss_goal, vision.blocked_until, now)
            if not priority and departing and boxes and retreat_point is None and (not encounter or drop >= tuning["dodge_hp_drop"]
                    or any(not b.get("misses") and math.dist(player, (b["aimX"], b["aimY"])) < h*.25 for b in boxes)):
                departing = False
            revive_blocked = revive_gate.frame(
                zone, time.monotonic(),
                encounter or marked_boss or (boss_bar and boss_bar[0] == "boss"),
                hp > .03 and not reason and perception.navigation.get("alignmentStatus")
                not in ("ui_open", "ui_open_hold"))
            stats.update(bossFight=encounter, deathTravelBlocked=revive_blocked or (departing and encounter))
            if not priority and departing and volley.active and (encounter or volley.boss_lock or not boxes):
                volley.release("boss_disengage")
            chasing_boss = tracked and not departing
            if chasing_boss and not priority:
                boss_goal.apply(perception.navigation)
                goal_text = perception.navigation["goalText"]
                stats["goalText"] = goal_text
            if chasing_boss and boss_goal.point:
                bx,by = boss_goal.point
                vision.last_boss_seen_vec = (bx-w*.50,by-h*.47)
                vision.last_boss_seen_ts = boss_goal.last_seen
            else:
                vision.last_boss_seen_vec = None
            stats["bossGoal"] = boss_goal.point if chasing_boss else None
            stats["bossGoalSource"] = boss_goal.source if chasing_boss else None
            drops = vision.atlas.loot_return
            position = perception.navigation.get("atlasPosition") if vision.atlas.aligned else None
            if not priority and len(boxes) >= 2 and position and not manual_navigation:
                from .computer import find_labels
                labels = [r for r in find_labels(img)
                          if not perception.zones.forbidden[r[1]+r[3]//2,r[0]+r[2]//2]]
                before = len(drops.locations)
                drops.remember(position, labels, now)
                if len(drops.locations) > before:
                    log_event("agent","loot_saved",atlas=position,labels=labels,enemies=len(boxes))
            elif (not priority and not departing and not boxes and position and not perception.danger and not chasing_boss
                  and not manual_navigation and not vision.atlas.retrying and cfg["auto_move"]
                  and not stream.get("live",{}).get("guard")):
                old = drops.target
                dest = drops.next_point(position, now)
                if dest and old is None:
                    vision.atlas.set_destination(dest, now, "loot_return")
                    vision.atlas_next = 0
                    move_due = False
                    log_event("agent","loot_return",atlas=dest)
                elif old and not dest and vision.atlas.goal == old["pos"]:
                    vision.atlas.set_destination(None, now, "loot_done")
                    vision.atlas_next = 0
                if now < drops.scan_until:
                    loot_wait = max(loot_wait, drops.scan_until)
            if boxes and cfg["auto_attack"] and "live" in stream:
                loot_wait = now + 0.35
                loot_grace_until = now + 0.72
                loot_grace_checked = False
            elif not priority and not boxes and not perception.danger and not chasing_boss:
                if now < loot_wait:
                    move_due = False
                elif now < loot_grace_until:
                    if not loot_grace_checked:
                        loot_grace_checked = True
                        if not detect_ground_loot_label_candidates_bgr(img, perception.zones):
                            loot_grace_until = 0.0
                    if now < loot_grace_until:
                        move_due = False
                if not move_due and (now < loot_wait or now < loot_grace_until) and move_held:
                    release_move_hold("loot_grace")
            visible_safe = (
                "live" in stream and cfg["auto_move"] and not stream.get("live", {}).get("guard")
                and not priority and not manual_navigation and not departing and not hybrid_paused
                and not encounter and not marked_boss and not (boss_bar and boss_bar[0] == "boss")
                and not perception.danger and not perception.patterns and not perception.hazards
                and hp > .03 and drop < tuning["dodge_hp_drop"])
            reviewing = now < drops.visible_until
            visible_count = drops.visible_wait(
                img, perception.zones.forbidden,
                dict(mode=stats.get("mode"), detectedMonsters=len(boxes), lastHpRatio=hp,
                     bossPattern=stats.get("bossPattern")), now, visible_safe)
            if visible_count:
                move_due = False
                if move_held:
                    release_move_hold("visible_loot")
                if not reviewing:
                    log_event("agent", "loot_wait", reason="visible_loot",
                              count=visible_count, enemies=len(boxes))
            skills.scan(img, now)
            skills.load_dodge(BASE_DIR/"dodge_profile.json",now)
            dodge_ready=skills.dodge_ready(now,last_dodge)
            stats.update(dodgeKey=skills.dodge_key,dodgeMode=skills.dodge_mode,
                         dodgeInterval=skills.dodge_interval,dodgeReady=dodge_ready)
            previous_hold = volley.last_box if volley.active else None
            verified_boss = next((b for b in boxes if (b.get("outlineVerified") or b.get("markLocked"))
                                  and b.get("bossTitle") is not None and same_title(boss_bar,b["bossTitle"])),None)
            boss_xy = (verified_boss["aimX"],verified_boss["aimY"]) if verified_boss else None
            if boss_xy is None and volley.active and volley.boss_lock and same_title(boss_bar,previous_hold.get("bossTitle")):
                boss_xy = tuple(volley.aim)
            targets, has_adds = adds_first([b for b in boxes if select_attack_box([b])],boss_bar,boss_xy)
            if has_adds and not priority:
                # Keep the full scene for navigation and evasion, restrict both firing paths.
                targets = [b for b in targets if adds_first([b],boss_bar,boss_xy)[1]]
                relock.clear()
                if volley.active and volley.boss_lock:
                    volley.release("adds_first")
                    previous_hold = None
            holding_boss = bool(volley.active and volley.boss_lock and volley.sustain_boss(boss_bar,now))
            if not volley.active:
                orbit.reset()
            if boss_bar and boss_bar[0] == "boss":
                anchor = next(((b["aimX"], b["aimY"]) for b in boxes
                               if b.get("kind") != "boss_hold" and not b.get("misses")
                               and (b.get("markLocked") or b.get("outlineVerified") or b.get("confirmed"))
                               and (same_title(boss_bar, b.get("bossTitle")) or
                                    (b.get("bossTitle") is None and b.get("largeBody")
                                     and b.get("hits", 0) >= 2))), None)
                orbit.observe(anchor, shift, now)
            else:
                orbit.observe(None, None, now)
            if volley.active and volley.boss_lock and not holding_boss:
                volley.release("boss_ended_or_changed")
            last_shot = None
            if (not priority and volley.active and not holding_boss and cfg["auto_attack"] and not perception.danger and now >= danger_until
                    and not stream.get("live",{}).get("guard") and "RMB" in skills.ready
                    and skills.slots.get("RMB") == "Ice_Shot" and not boss_bar):
                last_shot = lost_hold_aim(volley, boxes, now, img.shape, perception.zones)
                if last_shot:
                    volley.release("finish_last_shot")
            if not priority and volley.active and not boxes and not holding_boss and not (previous_hold or {}).get("mapTemplate"):
                volley.release("target_lost")
                last_stop_reason = volley.stop_reason or "no_alive_evidence"
                if flight_recorder is not None:
                    flight_recorder.trigger("target_lost_or_dead", now=now, extra={"frameId": perception.frame_id})
            if (not priority and not departing and cfg["auto_attack"] and not volley.active and not boxes and perception.danger is None and not (boss_bar and boss_bar[0] == "boss")
                    and now-skills.last_secondary >= 12
                    and any(n >= 9 for n in skills.keys) and game_window_matches(shot)
                    and check_all_modules_ready(cfg)[0]):
                skills.last_secondary = now
                check, alternate, _, paused = capture_game_frame(live=True, secondary=True)
                if check.get("ok") and not paused and alternate is not None:
                    skills.scan(alternate, now, secondary=True)
                continue
            stats["skills"] = skills.status()
            if pending_bar and now-pending_bar[0] >= .2:
                log_bar_sample(pending_bar, boxes, now)
                pending_bar = None
            nav = perception.navigation
            boss_map = vision.atlas
            was_returning = boss_map.retrying
            boss_key = vision.atlas_key
            boss_ready = bool(zone and zone == vision.atlas_zone and boss_key
                              and boss_key == (goal.get("instanceKey") or "").replace(":", "__")
                              and not priority and not departing and not manual_navigation
                              and cfg["auto_move"] and cfg["auto_attack"] and not vision.navigation_paused
                              and nav.get("atlasPosition") and not stream.get("live", {}).get("guard"))
            boss_result = audit.last or {}
            boss_killed = (boss_result.get("id") != boss_map.boss_shot
                           and boss_result.get("special") == "boss" and boss_result.get("bossFocus")
                           and boss_result.get("stage") == "kill_confirmed"
                           and 0 <= now - boss_result["sent"] <= 3)
            boss_map.boss_shot = boss_result.get("id")
            if boss_killed and boss_map.encounter and not live_boss and boss_map.encounter[:2] == (zone, boss_key):
                boss_map.finish_boss(now, "verified_kill")
                vision.save_mapping()
            elif live_boss and boss_ready:
                boss_body = verified_boss or next((b for b in boxes if b.get("kind") != "boss_hold"
                                                   and same_title(boss_bar, b.get("bossTitle"))), None)
                nearby = bool(boss_body and not boss_body.get("misses") and not perception.danger
                              and not perception.hazards and not perception.patterns
                              and math.dist((boss_body["aimX"], boss_body["aimY"]), (w*.5, h*.47)) <= h*.38)
                boss_map.note_boss(zone, boss_key, now, nearby)
            else:
                boss_map.boss_loss(zone, boss_key, now, boss_ready and not boss_bar and not boxes
                                   and not volley.active and not perception.danger and not perception.patterns
                                   and not perception.hazards and now >= danger_until and not visible_count)
            if was_returning != boss_map.retrying:
                vision.atlas_next = 0.
            if (boss_ready and not live_boss and not boxes and not perception.danger
                    and not perception.hazards and not perception.patterns
                    and (boss_map.boss_search_until > now or (boss_map.retrying and not was_returning))):
                move_due = False
                if move_held:
                    release_move_hold("boss_return")
            audit.observe(img,boxes,now,vision.tab_history.shift,effects=perception.effects)
            if getattr(audit, "last_ice_damage_ts", None) is not None and math.isfinite(audit.last_ice_damage_ts):
                vision.last_ice_damage_ts = max(vision.last_ice_damage_ts, float(audit.last_ice_damage_ts))
            if not priority and flight_recorder is not None:
                dbg_list = perception.debug_boxes if perception.debug_boxes is not None else boxes
                flight_recorder.record_frame(
                    img,
                    meta={
                        "mode": "COMBAT" if boxes else "MOVE",
                        "boxes": boxes,
                        "candidates": [b for b in dbg_list if str(b.get("state") or "") in ("DISCOVERED", "CANDIDATE")],
                        "lostTargets": [b for b in dbg_list if str(b.get("state") or "") in ("OCCLUDED", "LOST", "DYING_SUSPECT", "DEAD_CONFIRMED")],
                        "motionDiag": perception.motion_diag,
                        "worker": {"iceHeld": volley.active, "releasePending": volley.rmb_state == "WAIT_REL", "iceEpoch": volley.ice_epoch},
                        "stopReason": last_stop_reason or None,
                    },
                    frame_id=perception.frame_id,
                    frame_ts=now,
                )
                if any(b.get("kind") == "motion" and b.get("hits") == 1 for b in dbg_list):
                    flight_recorder.trigger("first_motion_candidate", now=now, extra={"frameId": perception.frame_id})
            stats["mapReview"]=vision.atlas.review if nav.get("atlasPosition") else None
            stats["mapMode"]=getattr(vision,"map_mode","local")
            stats["combatAudit"]=audit.summary()
            stats["detourReady"] = False
            stats["hasFrontier"]=bool(nav.get("frontierImg") or nav.get("fogTargets") or nav.get("atlasPath"))
            if boxes or perception.danger or volley.active:
                portal_resume_at = now + 1.2
            checking_before = motion_check.target
            checking_motion = motion_check.update(
                now, frame_id, moving=move_held or vision.previous_move is not None,
                allowed=bool(not priority and not departing and cfg["auto_move"] and cfg["auto_attack"] and not manual_navigation
                             and not perception.danger and now>=danger_until and not chasing_boss
                             and not stream.get("live",{}).get("guard") and not _is_town_or_camp_zone(zone)
                             and not nav.get("questExit") and not volley.active),
                shift=math.hypot(vision.last_bg_dx,vision.last_bg_dy) if perception.align_ok else math.inf,
                boxes=boxes,candidates=perception.debug_boxes or [],
            )
            stats["checkingMotion"]=checking_motion
            if checking_motion:
                if checking_before is None:
                    release_move_hold("motion_check")
                    vision.atlas.pending=None
                    vision.previous_move=None
                    vision.atlas.move_samples.clear()
                    log_event("agent","motion_check_start",target=motion_check.target,frame=frame_id)
                move_due=False
            elif checking_before is not None:
                log_event("agent","motion_check_end",target=checking_before,frame=frame_id,
                          confirmed=any(b.get("trackId")==checking_before for b in boxes),
                          threat=bool(perception.danger))
            exploring = (not priority and not departing and not chasing_boss and not manual_navigation and move_due and not boxes and perception.danger is None
                         and not stream.get("live", {}).get("guard"))
            exit_block = ("loot" if drops.target else "boss" if live_boss or boss_pending(boss_map, now)
                          else "paused" if manual_navigation or vision.navigation_paused or not cfg["auto_move"]
                          else "unsafe" if priority or departing or chasing_boss or boxes or perception.danger is not None
                          or perception.patterns or perception.hazards or stream.get("live", {}).get("guard")
                          else None)
            aligned = (nav.get("atlasPosition") and boss_map.aligned and boss_map.frames >= 2
                       and vision.atlas_zone == zone and boss_key == (goal.get("instanceKey") or "").replace(":", "__"))
            target = quest_interaction(img, perception.hsv, goal)
            ready = interactions.observe(goal, target, now)
            if target and not exit_block:
                if not ready:
                    exploring = move_due = False
                if move_held:
                    release_move_hold("quest_interaction")
            pin_block = ("interaction" if target else None) or exit_block or (None if aligned else "unaligned")
            if portals.update(boss_map, goal, nav.get("originImg"), now, pin_block):
                vision.atlas_next = 0.
                exploring = move_due = False
                if move_held:
                    release_move_hold("portal_replan")
            elif portals.owner and not target and not exit_block and nav.get("atlasPath") and nav.get("goalKind") == "gold":
                nav["goalKind"] = "portal_route"
            destination = quest_exit(img, perception.hsv, goal) if exploring and not exit_block and not target else None
            if _is_town_or_camp_zone(zone) and not manual_navigation and not chasing_boss:
                if (exit_block or not town_gate.ready(now) or not town_destination(goal)
                        or goal.get("zoneChanged") or goal.get("instanceChanged") or goal.get("navigationPaused")
                        or (exploring and not destination and (goal.get("worldSignObserved") or goal.get("worldSigns")
                            or not town_gate.approach(nav.get("freshTownPin"))))
                        or (destination and not safe_move_point(perception, destination[:2], allow_exit_hud=True))):
                    exploring = move_due = False
                    if move_held:
                        release_move_hold("town_exit_wait")
            if exploring:
                if nav.get("frontierImg") and nav["goalKind"] not in ("label", "gold") and not perception.patterns:
                    nav["mapScale"] = .125
                if (ready and not exit_block and interaction_allowed(perception, manual_navigation, shot.get("emergencyStopped"))
                        and safe_move_point(perception, target[:2])):
                    candidate = target[:2]
                    nav.update(questInteraction=target, goalKind="label", matchedGoalText=target[2],
                               goalImg=candidate, goalProjectedImg=candidate, goalClamped=False,
                               goalCodePath="main:quest_interaction")
                elif destination and safe_move_point(perception,destination[:2],allow_exit_hud=True):
                    candidate=destination[:2]
                    nav.update(
                        questExit=destination, goalKind="label", matchedGoalText=destination[2],
                        goalImg=candidate, goalProjectedImg=candidate, goalClamped=False,
                        goalCodePath="main:quest_exit_label",
                    )
                else:
                    if destination:
                        log_event("audit","exit_blocked",reason="unsafe_point",label=destination[2])
                    candidate = vision.explore_point(perception, now)
                if candidate != nav["moveImg"]:
                    keep_dest = bool(nav.get("frontierImg") or nav.get("atlasGuidance") or nav.get("destinationActive") or nav.get("goalImg"))
                    nav.update(
                        moveImg=candidate,
                        pathImg=nav["pathImg"] if keep_dest and nav.get("pathImg") else ([nav["originImg"],candidate] if candidate else []),
                        goalImg=nav.get("goalImg") if keep_dest else None,
                    )
            if exploring and not nav.get("routeBlocked") and not (vision.frontier and not vision.confirmed) and not safe_move_point(perception, nav["moveImg"], allow_exit_hud=bool(nav.get("questExit"))):
                vision.record_block(now, None)
                allow_detour = (vision.stuck_count >= 3) if nav.get("destinationActive") else (vision.stuck_count >= 2)
                if allow_detour and "live" in stream and not nav.get("frontierImg"):
                    alternative = vision.detour(perception, now)
                    if alternative:
                        nav.update(
                            moveImg=alternative,
                            pathImg=nav["pathImg"] if nav.get("destinationActive") and nav.get("pathImg") else [nav["originImg"], alternative],
                        )
                        stats["detourReady"] = True
            danger = perception.danger
            policy.observe(zone,boss_bar,danger.kind if danger else None,hp,now)
            if (chasing_boss or danger is not None or boxes or now<danger_until) and nav["renderInfo"]["usedTabRidge"]:
                nav["mapScale"] = .125
            group = _surrounding_enemies(boxes, w, h)
            audit.check_escape(img,perception.patterns,group,boxes,hp,now)
            exit_point = escape = None
            if (group and not waiting_impact and danger is None and cfg["auto_move"] and cfg["auto_attack"]
                    and not dodge_ready and now-last_escape>=tuning["w_cooldown"]):
                escape=pack_retreat(perception,group,skills,now)
            if group and not waiting_impact and not escape and danger is None and cfg["auto_move"]:
                exit_point = surrounded_exit(perception, group)
                if exit_point:
                    danger = perception.danger
                    evaded_pattern = None
            eligible_ordered = []
            proposal = None
            if priority:
                box, aim = (previous_hold, volley.aim) if volley.active and not danger else (None, None)
            elif escape:
                box,aim,_,exit_point=escape
            else:
                ordered=sorted(targets,key=lambda b:b["trackId"]!=volley.target) if volley.active else targets
                if finished_target is not None:
                    ordered = [b for b in ordered if b["trackId"] != finished_target]
                    finished_target = None
                if not volley.active and not danger and not has_adds:
                    if (cfg["auto_attack"] and not departing and not vision.navigation_paused and not holding_boss
                            and not last_shot and not stream.get("live",{}).get("guard")
                            and boss_bar and boss_bar[0]=="boss" and boss_bar[1]>0
                            and not any(b.get("markLocked") or b.get("outlineVerified") or b.get("frozen") for b in boxes)):
                        candidate = body_candidate
                        if candidate and not candidate.get("misses") and same_title(boss_bar,candidate.get("bossTitle")):
                            px,py = round(candidate["aimX"]),round(candidate["aimY"])
                            if (0<=px<w and 0<=py<h and not _is_in_hud_mask(px/w,py/h)
                                    and not perception.zones.forbidden[py,px]
                                    and not attack_marker(perception.zones,(px,py))
                                    and not ground_label_at(img,(px,py)) and not probes.blocks(img,candidate,now)):
                                proposal = dict(candidate,aimX=px,aimY=py)
                                ordered = [b for b in ordered if b["trackId"]!=proposal["trackId"]]
                                index = next((i for i,b in enumerate(ordered) if b["kind"] in ("motion","boss_hold")
                                              and not b.get("damageConfirmed")),len(ordered))
                                ordered.insert(index,proposal)
                    if relock.waiting and proposal is None and not any(b.get("markLocked") or b.get("outlineVerified") for b in ordered):
                        prediction = relock.predict(img,boss_bar,now,estimate_background_shift_vec)
                        if prediction is not None:
                            px,py = prediction["aimX"],prediction["aimY"]
                            if (0<=px<w and 0<=py<h and not _is_in_hud_mask(px/w,py/h)
                                    and not perception.zones.forbidden[py,px]
                                    and not attack_marker(perception.zones,(px,py))
                                    and not ground_label_at(img,(px,py)) and not probes.blocks(img,prediction,now)):
                                ordered = [prediction,*ordered]
                                log_event("agent","rollPrediction",attempted=True,point=(px,py))
                    preferred_target = relock.prioritize(ordered,boss_bar,now)
                    if relock.waiting:
                        ordered = [preferred_target] if preferred_target is not None else []
                if (cfg["auto_attack"] and not departing and not danger and not holding_boss
                        and not relock.waiting and not stream.get("live", {}).get("guard")
                        and (not volley.active or (previous_hold or {}).get("mapTemplate"))):
                    if volley.active:
                        # Match IDs are ephemeral. Keep only an independently verified hold.
                        if map_targets.on_target(img, shot, perception.zones, volley.aim):
                            ordered = [previous_hold, *ordered]
                    else:
                        hints = map_targets.hints(img, perception.zones, boxes, now)
                        if hints:
                            ordered = sorted([*ordered, *hints], key=lambda b: 1.5 if b.get("bodySearch") else _map_priority(b))
                if (hybrid_field and cfg["auto_attack"] and not reserved and not danger
                        and not volley.active and not relock.waiting and not holding_boss
                        and not stream.get("live", {}).get("guard")):
                    fused, ai_points = hybrid.fuse(ordered, perception.zones.forbidden)
                    ordered = _hybrid_order(fused)
                    if (ai_points and not ordered and not boxes and not proposal and not last_shot
                            and not previous_hold and not group and not exit_point and not waiting_impact
                            and not checking_motion and not move_due and not move_held and not manual_navigation
                            and not glow and not cue and not status.get("iceHeld") and not status.get("moveHeld")
                            and not stream.get("pendingTownTask") and not stream.get("pendingTrade")
                            and not status.get("channelHeld") and not stats.get("channelHeld")
                            and volley.rmb_state == "OFF" and volley.worker_confirmed
                            and not perception.danger and not perception.patterns and not perception.hazards
                            and not drops.target and not nav.get("questExit")
                            and nav.get("goalKind") not in ("label", "gold", "loot_return")
                            and now >= max(loot_wait, loot_grace_until, danger_until, post_release_ready_ts)
                            and skills.slots.get("RMB") == "Ice_Shot" and "RMB" in skills.ready
                            and time.monotonic() >= next_ai_probe
                            and not STOP_FLAG.exists() and not PAUSE_FLAG.exists()
                            and not detect_ground_loot_label_candidates_bgr(img, perception.zones)
                            and not detect_danger_telegraph_bgr(img)):
                        hint = _hybrid_hint(img, perception.zones, ai_points)
                        if hint:
                            ordered.append(hint)
                eligible_ordered = [b for b in ordered if _is_attack_eligible(b, volley, audit, now)[0]]
                if (current_outline and not volley.active and not relock.waiting and danger is None
                        and not waiting_impact and now >= danger_until and not last_shot):
                    eligible_ordered = _prefer_cursor(eligible_ordered, current_outline)
                if ordered and not eligible_ordered:
                    _, last_stop_reason = _is_attack_eligible(ordered[0], volley, audit, now)
                box, aim = _aim_for_target(eligible_ordered, perception.zones) if cfg["auto_attack"] and danger is None else (None, None)
            if last_shot and not danger and not escape and not volley.active:
                box, aim = last_shot
            gate_ok, gate_reason = _is_attack_eligible(box, volley, audit, now)
            if box is not None and (attack_marker(perception.zones,aim) or attack_marker(perception.zones,(box["aimX"],box["aimY"]))):
                gate_ok,gate_reason=False,"interaction_label"
                escape=None
            if box is not None and not gate_ok:
                last_stop_reason = gate_reason
                box = aim = None
            elif box is not None:
                last_stop_reason = ""
            if current_outline and (not box or box.get("trackId") != current_outline["trackId"]
                                    or aim != current_outline["hoverCursor"]):
                reason = ("danger" if danger else "impact" if priority or waiting_impact else
                          "escape" if escape else "locked" if volley.active else
                          "roll" if relock.waiting or now < danger_until else "finish" if last_shot else
                          "adds_first" if has_adds and not any(
                              b.get("trackId") == current_outline["trackId"] for b in targets) else
                          "frozen" if box and box.get("frozen") else last_stop_reason or "filtered_or_unsafe")
                _outline_event("not_selected", target=current_outline["trackId"], reason=reason,
                               selected=(box or {}).get("trackId"))
            held_at_decision = volley.active or volley.rmb_state != "OFF" or not volley.worker_confirmed
            if volley.active and (not cfg["auto_attack"] or escape or stream.get("live",{}).get("guard") or
                    not _can_continue_ice(skills, holding_boss, boss_bar) or
                    not holding_boss and (not gate_ok or ((danger or not priority) and not volley.update(img,box,now)))):
                volley.release("danger" if danger else "escape" if escape else "target_or_safety")
                holding_boss=False
                last_stop_reason = volley.stop_reason or gate_reason or "target_or_safety"
                if flight_recorder is not None:
                    flight_recorder.trigger("ice_release", now=now, extra={"frameId": perception.frame_id, "reason": last_stop_reason})
            mode = "COMBAT" if box else "MOVE"
            search_reason = None
            stats.pop("bossSearch", None)
            if (not box and not waiting_impact and not checking_motion and now >= danger_until
                    and not exit_point and _body_hover_ready(proposal, volley, audit, now)
                    and skills.slots.get("RMB") == "Ice_Shot" and "RMB" in skills.ready):
                # Keep the rejected candidate out of skill selection and counterattacks.
                box = dict(proposal, bodyHoverOnly=True)
                aim = (box["aimX"], box["aimY"])
                mode = "COMBAT"
            if chasing_boss:
                paused = (not cfg["auto_move"] or not cfg["auto_attack"] or manual_navigation
                          or vision.navigation_paused or stream.get("live", {}).get("guard")
                          or not boss_bar or boss_bar[0] != "boss")
                lost = (not paused and not held_at_decision and not box and not escape and not exit_point
                        and danger is None and now >= danger_until and not checking_motion)
                search_ready = boss_goal.search_ready(now, lost)
                # Keep predictions out of perception. Only the normal body-search
                # hover check may turn this point into a new RMB lock.
                if (lost and not priority and not waiting_impact and boss_goal.point
                        and boss_goal.probe_count < 3 and now >= boss_goal.next_probe
                        and same_title(boss_bar,boss_goal.title)
                        and skills.slots.get("RMB")=="Ice_Shot" and "RMB" in skills.ready):
                    px,py = map(round,boss_goal.point)
                    probe = dict(kind="motion",trackId=-95,x=px-30,y=py-30,w=60,h=60,
                                 aimX=px,aimY=py,bossTitle=boss_goal.title,bodySearch=True,
                                 lastSeenProbe=True,hits=0,misses=0)
                    if (0<=px<w and 0<=py<h and not _is_in_hud_mask(px/w,py/h)
                            and not perception.zones.forbidden[py,px]
                            and not attack_marker(perception.zones,(px,py))
                            and not ground_label_at(img,(px,py)) and not probes.blocks(img,probe,now)
                            and _is_attack_eligible(probe,volley,audit,now)[0]):
                        box,aim = probe,(px,py)
                        gate_ok,mode = True,"COMBAT"
                search_reason = ("boss_search_paused" if paused else "boss_search_held" if held_at_decision
                                 else "boss_search_wait" if not search_ready else "boss_search_cooldown")
            action = point = None
            if danger is None:
                evaded_pattern = None
            dodge_point=None
            if (danger is None and cfg["auto_move"] and now<danger_until and dodge_ready
                    and (not (waiting_impact or holding_boss) or drop >= tuning["dodge_hp_drop"])):
                dodge_point=damage_escape(perception)
            if dodge_point:
                action,point,mode="Space",dodge_point,"EVADE"
                exit_point=dodge_point
                vision.previous_move=None
            elif danger is not None:
                mode = "EVADE"
                step_ready = move_due or vision.previous_move is not None
                vision.previous_move = None
                vision.stuck_count = 0
                same = not glow and now-last_dodge<.55 and danger.kind != "poison" and evaded_pattern is not None and evaded_pattern.kind == danger.kind and math.dist(
                    evaded_pattern.center, danger.center) < h*0.16
                if cfg["auto_move"] and not same:
                    can_roll = dodge_ready and getattr(danger,"response","roll") != "step"
                    candidate = exit_point if danger.kind == "surrounded" else choose_boss_escape(perception, roll_ready=can_roll)
                    if candidate:
                        if can_roll and _impact_roll(danger, player, candidate, h):
                            action, point = "Space", candidate
                        elif step_ready:
                            action, point = "evade_step", candidate
            elif reserved:
                mode = "COMBAT"
                if holding_boss:
                    gate_ok = True
            elif departing and (encounter or not box or _is_boss_grade_box(box)):
                box = aim = None
                mode = "MOVE"
                vision.previous_move = None
                if (encounter and move_due and not manual_navigation and not held_at_decision
                        and not vision.navigation_paused and not stream.get("live", {}).get("guard")):
                    point = retreat_point
                    if point:
                        action, mode = "evade_step", "EVADE"
            elif holding_boss:
                # RMB here means keep-alive only. Walking uses the same verified ice_step as evasion.
                action,point,mode="RMB",volley.aim,"COMBAT"
                gate_ok=True
                box=next((b for b in boxes if b.get("trackId")==volley.target),None)
                aim=volley.aim
                if (box and box.get("frozen") and not has_adds and danger is None
                        and not attack_marker(perception.zones, (box["aimX"], box["aimY"]))):
                    body_aim = (box["aimX"], box["aimY"])
                    key = _frozen_key(box, skills, volley, now, math.dist(body_aim, (w*.5, h*.47))/w,
                                      len(boxes), hp, mp, waiting_impact, audit, boss_bar)
                    if key:
                        volley.release("frozen_combo")
                        holding_boss = False
                        action, point, aim = key, body_aim, body_aim
            elif box and (box.get("bodySearch") or box.get("aiOnly")):
                action,point = "RMB",aim
            elif box:
                if box.get("finalShot"):
                    action,point="RMB",aim
                elif escape:
                    action,point=escape[2],aim
                vision.previous_move = None
                vision.stuck_count = 0
                if box["kind"] == "hp_bar":
                    motion_shots = 0
                center_pt = (w*0.5, h*0.47)
                dist = math.dist(aim, center_pt) / w
                hp_enemy_dists = [
                    math.dist((b["aimX"], b["aimY"]), center_pt) / w
                    for b in boxes
                    if b.get("kind") == "hp_bar" and not b.get("misses")
                ]
                nearest_enemy_ratio = min(hp_enemy_dists, default=1.0)
                if cfg["auto_move"] and dodge_ready:
                    evade = compute_evade_target_xy(perception.hazards, w, h)
                    target = evade[:2] if evade else nav["moveImg"]
                    urgent = drop >= tuning["dodge_hp_drop"] or (not perception.patterns and detect_danger_telegraph_bgr(img))
                    if urgent and (not waiting_impact or drop >= tuning["dodge_hp_drop"]) and safe_move_point(perception, target):
                        action, point = "Space", target
                melee_cap = 0.095 if len(hp_enemy_dists) <= 1 and hp >= 0.75 else min(0.12, float(tuning["w_escape_dist_ratio"]))
                retreat = (
                    cfg["auto_move"]
                    and not action
                    and nearest_enemy_ratio <= melee_cap
                    and can_trigger_escape(box["kind"], min(dist, nearest_enemy_ratio), melee_cap, now, last_escape, tuning["w_cooldown"])
                    and clear_retreat(perception, aim)
                )
                if (not action and not retreat and not box.get("frozen") and box.get("rollRelock")
                        and skills.slots.get("RMB")=="Ice_Shot" and "RMB" in skills.ready):
                    action,point="RMB",aim
                if (not action and not retreat and not box.get("frozen") and not has_adds and not volley.active and boss_bar and boss_bar[0]=="boss"
                        and not box.get("markLocked") and not box.get("finalShot")
                        and box.get("kind")!="boss_hold" and (box.get("largeBody") or "bossTitle" in box)
                        and box.get("hits",0)>=2 and mark_lock.title is None and mp>.18):
                    mark_key=next((k for k,name in skills.slots.items() if skills.role(k)=="mark"
                                   and k in skills.ready and now>=skills.until.get(name,0)),None)
                    if mark_key:
                        action,point=mark_key,aim
                recent=audit.last or {}
                damaging=recent.get("hit") and recent.get("target")==box["trackId"] and now-recent["sent"]<2
                limit=burst_limit(boxes,w,h,hp,mp,damaging)
                action, point = resolve_combat_action(
                    box,
                    aim,
                    boxes,
                    perception,
                    skills,
                    volley,
                    now=now,
                    dist=dist,
                    hp=hp,
                    mp=mp,
                    retreat=retreat,
                    action=action,
                    point=point,
                    move_due=move_due,
                    just_strafed=just_strafed,
                    shots_since_orbit=shots_since_orbit,
                    limit=limit,
                    previous_side=previous_side,
                    waiting_impact=waiting_impact,
                )
            else:
                shots_since_orbit = motion_shots = 0
                just_strafed = False
                if chasing_boss:
                    if search_ready and move_due:
                        anchor = boss_goal.search_anchor
                        if anchor is None and boxes:
                            anchor = boxes[0]["aimX"], boxes[0]["aimY"]
                        approach = None
                        if (boss_goal.point and not vision.stuck_count
                                and math.dist(boss_goal.point, nav["originImg"]) > h*.25):
                            approach = boss_reapproach_point(perception,vision,boss_bar,hp,now,w,h)
                        point = boss_search_step(perception,img,anchor,vision.blocked_until,now,
                                                 boss_goal.search_turn,approach)
                        boss_goal.search_turn += 1
                        if point:
                            nav.update(moveImg=point,pathImg=[nav["originImg"],point])
                            action = "move"
                            vision.no_path_streak = 0
                            search_reason = "boss_search_step"
                        else:
                            search_reason = "boss_search_blocked"
                    stats["bossSearch"] = search_reason
                elif not manual_navigation and not stream.get("live", {}).get("guard") and move_due and safe_move_point(perception, nav["moveImg"], allow_exit_hud=bool(nav.get("questExit"))):
                    point = nav["moveImg"] if (nav.get("questInteraction") or nav.get("questExit") or nav.get("goalKind") == "boss_chase") else clear_move_target(img, perception, nav["moveImg"], prefer_vec=vision.steer_vec)
                    if point:
                        if nav.get("goalKind") != "boss_chase" and not nav.get("questExit") and not nav.get("questInteraction"):
                            point = extend_move(img, perception, point)
                            point = vision.stabilize_steer(perception, point, now, move_held=move_held, frame=img)
                        if point:
                            action = "move"
                            vision.no_path_streak = 0
                            last_hold_steer_pt = point
                        else:
                            vision.no_path_streak += 1
                            vision.record_block(now, None)
                    else:
                        vision.no_path_streak += 1
                        vision.record_block(now, None)
                elif move_due and not manual_navigation and not stream.get("live", {}).get("guard"):
                    vision.no_path_streak += 1

            if exploring and action is None and vision.no_path_streak >= 3 and not _is_town_or_camp_zone(zone):
                recovery = recovery_step(vision,perception,img,now)
                if recovery:
                    action, point = "move", recovery
                    vision.no_path_streak = 0
                    vision.reset_steering()
                    vision.atlas.replan()
                    vision.atlas_next = 0.
                    nav["moveImg"] = recovery
                    last_hold_steer_pt = recovery
                    log_event("audit","safe_detour",point=recovery,destination=vision.atlas.destination_id)
            if (mode == "COMBAT" and action in ("RMB", None) and gate_ok
                    and danger is None and not priority and not reserved and _ice_walk_due(volley, now)):
                anchor = orbit.anchor if holding_boss and boss_bar else None
                if not holding_boss and box and box.get("trackId") == volley.target and not box.get("misses"):
                    anchor = orbit.observe((box["aimX"], box["aimY"]), None, now)
                reason = ("movement_disabled" if not cfg["auto_move"] else
                          "movement_paused" if not move_due else
                          "navigation_paused" if manual_navigation or vision.navigation_paused or departing else
                          "supervisor_guard" if stream.get("live", {}).get("guard") else
                          "anchor_unverified" if anchor is None else None)
                if not reason:
                    step = boss_search_step(perception, img, anchor, vision.blocked_until, now, 0, orbit=orbit)
                    if step:
                        action, point = "strafe", step
                    else:
                        reason = "no_safe_orbit"
                if reason:
                    log_event("agent", "ice_walk_blocked", target=volley.target, reason=reason)
            if holding_boss and danger is not None and action is None:
                mode,action,point,gate_ok="COMBAT","RMB",volley.aim,True
                box,aim=None,None
            travel_reason = None
            if departing:
                travel_reason = ("imminent_danger" if danger or dodge_point else
                                 "boss_retreat" if encounter and boss_goal.last_seen is not None
                                 and 0 <= now-boss_goal.last_seen <= .45 else
                                 "boss_position_unconfirmed" if encounter else
                                 "defend" if box else "await_local_reset")
            if travel_reason != stats.get("deathTravelReason"):
                stats["deathTravelReason"] = travel_reason
                log_event("agent","death_travel",zone=zone,reason=travel_reason or "departure_ended")
            if not priority and not departing and danger is not None and action is None and not glow and (has_adds or not relock.waiting) and cfg["auto_attack"] and not stream.get("live",{}).get("guard"):
                counter_box, counter_aim = _aim_for_target(eligible_ordered, perception.zones)
                counter_key = counter_skill(skills, now)
                if counter_box and counter_key and _is_attack_eligible(counter_box, volley, audit, now)[0]:
                    box, aim = counter_box, counter_aim
                    action, point, mode = counter_key, aim, "COMBAT"
                    gate_ok = True
                    perception.counterattack = True
                    log_event("agent","counterattack",target=box["trackId"],threat=danger.kind)
            if volley.rmb_state == "WAIT_REL" and action not in (None, "move", "Space", "evade_step"):
                last_stop_reason = "worker_release_wait"
                action, point, mode = None, None, "MOVE"
            if action in ("evade_step", "Space", "strafe") or not vision.atlas.aligned:
                vision.atlas.move_samples.clear()
            if mode != "MOVE" or boxes or danger is not None:
                vision.atlas.move_samples.clear()
                vision.reset_steering()
                vision.no_path_streak = 0
                last_hold_steer_pt = None
            sync_atlas_pending_state(vision, mode, boxes, danger, now, loot_grace_until)
            skills.reload_keys()
            if skills.input_mode != logged_input_mode:
                logged_input_mode = skills.input_mode
                log_event("agent", "movement_mode", inputMode=logged_input_mode)
            if move_held and (skills.input_mode != "mouse" or mode != "MOVE" or boxes or danger is not None or manual_navigation or stream.get("live", {}).get("guard") or nav.get("questExit") or nav.get("goalKind") in ("label", "gold", "boss_chase")):
                release_move_hold("state_change")
            keep_dodge = (volley.active and volley.locked and action=="evade_step"
                          and (holding_boss or (danger is not None and gate_ok)))
            # The worker releases RMB only when the checked roll command reaches it.
            pending_roll = volley.active and action=="Space"
            if volley.active and not (keep_dodge or pending_roll) and (mode!="COMBAT" or action not in (None,"RMB","strafe")):
                volley.release("skill_or_evade")
                last_stop_reason = volley.stop_reason or "skill_or_evade"
            if not holding_boss:
                stats.pop("bossHoldMs",None)
            stats.update(iceHeld=volley.active,iceLocked=volley.locked,moveHeld=move_held,
                         rmbState=volley.rmb_state,workerConfirmed=volley.worker_confirmed,
                         stopReason=last_stop_reason or None)
            if box is not None and not priority:
                box["state"] = "ENGAGED"
                box["isTarget"] = True
                for b_ex in boxes:
                    if b_ex.get("trackId") == box.get("trackId"):
                        b_ex["state"] = "ENGAGED"
                        b_ex["isTarget"] = True
            debug_src = [] if priority else list(perception.debug_boxes if perception.debug_boxes is not None else boxes)
            active_ids = {b.get("trackId") for b in boxes}
            debug_src = [b for b in debug_src if visible_motion(b,active_ids,set(),perception.align_ok)
                         and (b.get("trackId") in active_ids or not probes.blocks(img,b,now))]
            if box:
                debug_src = [b for b in debug_src if b.get("trackId") != box["trackId"]] + [box]
            screen_boxes = [img_box_to_screen_box(b, shot) for b in debug_src]
            screen_aim = None
            vision.previous_aim = aim
            if aim and box is not None and (action in skills.ready or volley.active):
                ax, ay = img_to_screen_xy(*aim, shot)
                screen_aim = {"x": ax, "y": ay, "kind": box["kind"]}
            ordinary_move=(action=="move" and mode=="MOVE" and "--managed" in sys.argv
                           and not manual_navigation and not nav.get("questExit")
                           and not nav.get("questInteraction") and not departing
                           and nav.get("goalKind") not in ("label","gold","boss_chase")
                           and not any(stream.get(k) for k in ("manual","travel","waypoint","farmDestination")))
            if ordinary_move and waypoint_block:
                point=waypoint_detour(perception,point,waypoint_block,time.time())
                if point is None:
                    release_move_hold("waypoint_blocked")
                    vision.atlas.replan()
                    continue
                last_hold_steer_pt=point
            move_point = point if action == "move" else None
            active_route=(not departing and mode=="MOVE" and not checking_motion and not manual_navigation and not vision.navigation_paused
                          and not stream.get("live",{}).get("guard") and not danger and not boxes
                          and nav.get("atlasPosition") and nav.get("destinationActive")
                          and nav["goalKind"] not in ("label","gold","boss_chase"))
            vision.atlas.observe_execution(now,active_route,action=="move")
            stats["questAudit"]=audit.progress(zone,goal_text,now,nav.get("atlasPosition"),
                                               "PAUSED" if vision.navigation_paused else mode,
                                               exploring and not action and not boxes and not danger,
                                               stage_id=goal.get("stageId"))
            stats["bossReturn"]=dict(active=vision.atlas.retrying,relocating=vision.atlas.relocating,
                                     goal=vision.atlas.goal if vision.atlas.retrying else None)
            if not priority and audit.replan_due(now):
                vision.tab_history.reset()
                vision.blocked_until.clear()
                vision.frontier=None
                vision.confirmed=False
                if vision.atlas.goal is not None:
                    vision.atlas.set_destination(None,now,"stalled")
                else:
                    vision.atlas.replan()
                vision.atlas_next=0.
                if action=="move":
                    action=point=move_point=None
                log_event("audit","replan",zone=zone,goal=goal_text,stuck=vision.stuck_count,
                          goalKind=nav["goalKind"], frontier=nav.get("frontierImg"),
                          atlasPath=bool(nav.get("atlasPath")))
            nav_debug = build_nav_debug_payload(shot, nav, move_point) if not priority and (mode == "MOVE" or nav.get("destinationActive")) else None
            pattern_debug = _boss_pattern_payload(danger, shot, None if perception.counterattack else point, action)
            stats.update(mode=mode, detectedMonsters=len(boxes),
                         frozenTargets=sum(1 for b in boxes if b.get("frozen")),
                         markedTargets=sum(1 for b in boxes if b.get("marked")),
                         targetSource=box["kind"] if box else "none",
                         bossPattern=pattern_debug, stuckCount=vision.stuck_count,
                         lastAction="motion_check" if checking_motion else "counterattack" if perception.counterattack else "evade_hold" if danger else "tracking" if box else "move_hold")
            publish_ts = time.time()
            published = write_debug_boxes(
                screen_boxes, screen_aim, mode, max(len(boxes), int(bool(box and box.get("finalShot")))),
                hazards=[img_hazard_to_screen_box(hz, shot) for hz in perception.hazards],
                my_attacks=[img_rect_to_screen_rect(r, shot) for r in perception.effects],
                nav_debug=nav_debug, zone=zone, goal_text=goal_text, ts=publish_ts, stuck_count=vision.stuck_count,
                boss_pattern=pattern_debug,
                game_frame={key: shot[key] for key in ("path", "imageWidth", "imageHeight", "cropX", "cropY", "cropWidth", "cropHeight")},
                frame_id=perception.frame_id,
                rmb_state=volley.rmb_state,
                worker_confirmed=volley.worker_confirmed,
                stop_reason=last_stop_reason or None,
                align_ok=perception.align_ok,
            )
            if not priority and (danger or now-last_nav >= 0.18) and (render_job is None or render_job.done()):
                render_job = vision.pool.submit(render_view, img, nav, vision.visited_grid.copy(),
                                                point if danger else move_point, zone, nav.get("goalText") or goal_text, len(boxes), danger)
                last_nav = now
            if action != "RMB" or volley.active or not published:
                write_json_safe(STATUS_FILE, stats)
            if not published:
                volley.release("overlay")
            # A held boss lock sends keep-alives only. The initial ground coordinate is stale after camera movement.
            if volley.active and not holding_boss and attack_marker(perception.zones,volley.aim):
                volley.release("interaction_label")
                continue
            if volley.active and (manual_navigation or stream.get("live", {}).get("guard")):
                volley.release("manual_or_guard")
                continue
            if published and volley.active and action in ("RMB",None) and gate_ok:
                if STOP_FLAG.exists() or PAUSE_FLAG.exists() or not load_tools_state()["auto_attack"]:
                    volley.release("impact_cancelled")
                    continue
                if (not priority and not holding_boss and box and volley.aim and not departing
                        and not stream.get("live", {}).get("guard") and game_window_matches(shot)):
                    map_targets.observe(img, shot, perception.zones, box, volley.aim, now)
                keep_x, keep_y = 0, 0
                if not priority and not holding_boss and not getattr(volley,"outline_lock",False) and aim and box and not _is_in_hud_mask(aim[0] / w, aim[1] / h) and game_window_matches(shot):
                    sx, sy = img_to_screen_xy(*aim, shot)
                    if _LAST_CURSOR_XY is None or math.dist(_LAST_CURSOR_XY, (sx, sy)) > 10:
                        moved = smooth_move_cursor(call_worker, sx, sy, native=True, combat=True)
                        if isinstance(moved, tuple):
                            keep_x, keep_y = moved
                            volley.aim = aim
                keep_rep = call_worker("ice_keep", dict(x=keep_x, y=keep_y, iceEpoch=volley.ice_epoch, cmdSeq=volley.next_cmd_seq())) if game_window_matches(shot) else {"ok": False}
                volley.sync_seq(keep_rep)
                if (not keep_rep.get("ok") or keep_rep.get("iceHeld") is not True
                        or keep_rep.get("iceEpoch") != volley.ice_epoch or keep_rep.get("emergencyStopped")
                        or keep_rep.get("staleEpoch") or keep_rep.get("error") or keep_rep.get("pause")):
                    volley.release("keep_failed")
                    last_stop_reason = volley.stop_reason or "keep_failed"
                else:
                    if not priority and not holding_boss:
                        volley.last_box, volley.last_seen = dict(box), now
                    vision.last_ice_cast_ts = time.time()
                    stats["lastAction"]="ice_locked" if volley.locked else "ice_aiming"
                    if feedback and not keep_x and not keep_y:
                        feedback.observe(shot, img, zone, instance, status, stream)
                    if holding_boss:
                        stats["bossHoldMs"]=round((time.time()-volley.started)*1000)
                        write_json_safe(STATUS_FILE,stats)
                continue
            if not published or not action:
                if feedback and published and not move_held and not volley.active:
                    feedback.observe(shot, img, zone, instance, status, stream)
                if (
                    published
                    and move_held
                    and mode == "MOVE"
                    and cfg["auto_move"]
                    and not manual_navigation
                    and not stream.get("live", {}).get("guard")
                    and not boxes
                    and danger is None
                    and not nav.get("questExit")
                    and nav.get("goalKind") not in ("label", "gold", "boss_chase")
                    and last_hold_steer_pt is not None
                    and (not move_due or vision.no_path_streak <= 2)
                ):
                    now_hb = time.time()
                    if ((now_hb - last_move_keep_ts) >= 0.40 and game_window_matches(shot)
                            and safe_move_point(perception, last_hold_steer_pt)
                            and not waypoint_destination(img,last_hold_steer_pt)):
                        sx_hb, sy_hb = img_to_screen_xy(*last_hold_steer_pt, shot)
                        hb_rep = call_worker("move_keep", {"x": sx_hb, "y": sy_hb})
                        if hb_rep.get("ok") and hb_rep.get("moveHeld"):
                            last_move_keep_ts = now_hb
                        elif not hb_rep.get("ok"):
                            move_held = False
                            stats["moveHeld"] = False
                elif move_held and move_due and vision.no_path_streak >= 3:
                    release_move_hold("sustained_no_path")
                if now-last_sample >= 1 or not published:
                    reason = ("debug_unavailable" if not published else "no_verified_retreat" if travel_reason=="boss_retreat" and move_due
                              else travel_reason if travel_reason else "motion_check" if checking_motion else "dodge_cooldown" if group and not dodge_ready
                              else "no_escape" if danger else "tracking" if box else search_reason or ("moving" if not move_due else "no_path"))
                    log_event("agent", "hold", mode=mode, reason=reason, stuck=vision.stuck_count,
                              enemies=len(boxes), surrounding=len(group), hp=round(hp, 3), threat=danger.kind if danger else None, eligible=len(eligible_ordered))
                    last_sample = now
                if priority:
                    continue
                time.sleep(0.006 if mode == "COMBAT" else 0.015)
                continue
            skill_key = action if action in skills.ready else None
            if skills.input_mode == "mouse" and not priority and action == "evade_step" and not keep_dodge and not (departing and danger is None):
                skill_key = skills.travel(now)
            skill = skills.slots.get(skill_key)
            role = skills.role(skill_key)
            use_fast_move_hold = bool(
                skills.input_mode == "mouse" and action == "move" and not nav.get("questInteraction")
                and not nav.get("questExit")
                and nav.get("goalKind") not in ("label", "gold", "boss_chase")
                and perception.danger is None
                and not boxes
                and (time.time() - publish_ts) <= 0.18
            )
            if use_fast_move_hold and not move_held and time.time() < next_move_start_allowed:
                next_move = max(next_move, next_move_start_allowed)
                time.sleep(0.015)
                continue
            if move_held and (action != "move" or not use_fast_move_hold):
                release_move_hold("non_hold_input", wait_before_click=not priority, next_pt=point, span_w=float(w))
            elif not move_held and not (action == "RMB" and box):
                if point is not None and last_move_release_ts > 0 and (time.time() - last_move_release_ts) < 0.25:
                    dist_add = 0.5 * click_distance_extra_delay(last_click_img_pt, point, ref_span=float(w))
                    if dist_add > 0:
                        post_release_ready_ts = min(last_move_release_ts + 0.16, post_release_ready_ts + dist_add)
                rem_post_rel = post_release_ready_ts - time.time()
                if not priority and rem_post_rel > 0:
                    time.sleep(rem_post_rel)
            perception.attack_pool = vision.pool
            perception.attack_scan = scanner
            if action=="RMB" and box and box.get("lastSeenProbe"):
                boss_goal.probe_count += 1
                boss_goal.next_probe = now + .2
            ai_probe = action == "RMB" and box and box.get("aiOnly")
            if ai_probe:
                next_ai_probe = time.monotonic() + 1.
                stats["aiProbes"] += 1
            if feedback and feedback.enabled and not move_held and not volley.active:
                feedback.before_dispatch(shot, img, zone, instance, status, stream)
            reply = send_frame_input(
                shot, img, point, action, box, publish_ts, goal, quest, perception, skills, skill_key, volley,
                fast_verified_move=use_fast_move_hold,
                move_hold=use_fast_move_hold,
                move_already_held=(move_held and use_fast_move_hold),
            )
            if feedback and feedback.armed:
                feedback.observe(shot, img, zone, instance, status, stream, reply)
            recent_move(stats,time.time(),reply=reply,ordinary=ordinary_move,point=point,
                        origin=nav.get("originImg"),zone=zone,instance=instance)
            if ai_probe:
                _hybrid_feedback(hybrid, stats, box, reply)
            aim_reply_ms = round((time.time()-publish_ts)*1000,1) if screen_aim else None
            if (priority and reply.get("error") == "SCAN_FRAME_TIMEOUT"
                    and getattr(danger, "kind", None) == "windup" and impact.pending is None
                    and time.time() < impact.impact_at):
                # No command reached the worker. Retry through tick on the next
                # frame, retaining the original deadline and title/zone checks.
                impact.pending = danger
            if action == "Space" and reply.get("ok"):
                latency = time.time()-publish_ts
                impact.record_latency(latency)
                if danger and danger.kind == "windup":
                    log_event("audit", "impact_roll", latencyMs=round(latency*1000),
                              elapsedMs=round((time.time()-sample_time)*1000),
                              remainingMs=round((impact.impact_at-time.time())*1000))
            if action == "RMB":
                write_json_safe(STATUS_FILE, stats)
            if use_fast_move_hold:
                if reply.get("ok") and "moveHeld" in reply:
                    was_held = move_held
                    move_held = bool(reply.get("moveHeld"))
                    stats["moveHeld"] = move_held
                    if move_held:
                        last_move_keep_ts = time.time()
                    if move_held and not was_held:
                        next_move_start_allowed = time.time() + human_delay(MIN_MOVE_START_GAP_MIN, MIN_MOVE_START_GAP_MAX)
                elif not reply.get("ok") and move_held:
                    if reply.get("error")=="FORBIDDEN_POINT":
                        release_move_hold("forbidden_destination")
                    move_held = False
                    stats["moveHeld"] = False
                    last_move_release_ts = time.time()
                    post_release_ready_ts = max(
                        post_release_ready_ts,
                        last_move_release_ts + human_delay(POST_MOVE_RELEASE_CLICK_DELAY_MIN, POST_MOVE_RELEASE_CLICK_DELAY_MAX),
                    )
                    next_move_start_allowed = max(
                        next_move_start_allowed,
                        post_release_ready_ts,
                        last_move_release_ts + human_delay(MIN_MOVE_START_GAP_MIN, MIN_MOVE_START_GAP_MAX),
                    )
            if reply.get("lastSnipe"):
                stats["lastSnipe"] = reply["lastSnipe"]
            if reply.get("correctedAim"):
                point=reply["correctedAim"]
                box=reply["correctedBox"]
                img=reply["correctedFrame"]
            if reply.get("finishedTarget") is not None:
                finished_target = reply["finishedTarget"]
            if nav.get("questInteraction") and action == "move":
                interactions.issued(now, reply)
            if nav.get("questExit") and action=="move":
                if _is_town_or_camp_zone(zone):
                    town_gate.issued(now, bool(reply.get("ok")))
                elif (reply.get("ok") and not portals.pending and
                        allowed_exit(nav["questExit"][2], goal)):
                    portals.pending = (zone, nav["questExit"][2], now)
                log_event("audit","exit_attempt",zone=zone,label=nav["questExit"][2],
                          accepted=bool(reply.get("ok")),reason=reply.get("error"))
            if not reply.get("ok"):
                if skill_key and skills.role(skill_key) == "mark":
                    name = skills.slots[skill_key]
                    skills.until[name] = max(skills.until.get(name, 0), time.time() + 1.5)
                was_active = volley.active
                volley.sync_seq(reply)
                walking = action == "strafe" and was_active
                if walking:
                    log_event("agent", "ice_walk_blocked", target=volley.target,
                              stage=reply.get("stage", "guarded_worker"),
                              reason=reply.get("error") or reply.get("pause") or "rejected")
                if not (walking and holding_boss and not manual_navigation and not pending_roll
                        and not keep_dodge and reply.get("stage") == "local_move" and reply.get("lockRenewed")):
                    volley.release("input_cancelled")
                if action=="RMB" and not was_active:
                    rel_seq = volley.next_cmd_seq()
                    rel_r = call_worker("ice_release", {"releaseSeq": rel_seq})
                    volley.sync_seq(rel_r)
                    if rel_r.get("ok") and not rel_r.get("iceHeld"):
                        volley.rmb_state = "OFF"
                        volley.worker_confirmed = True
                    else:
                        volley.rmb_state = "WAIT_REL"
                        volley.worker_confirmed = False
                if box is not None and action not in (None, "move", "Space", "evade_step", "strafe"):
                    if hasattr(audit, "record_input_stage"):
                        audit.record_input_stage(box.get("trackId"), skill or action, time.time(),
                                                 accepted=False, reason=str(reply.get("error") or reply.get("pause") or "rejected"),
                                                 point=point)
                if flight_recorder is not None:
                    flight_recorder.attach_command(
                        perception.frame_id, action=action, target_id=box.get("trackId") if box else None,
                        issued_ts=publish_ts, reply_ts=time.time(),
                        result=str(reply.get("error") or reply.get("pause") or "rejected"), worker_state=reply,
                    )
                    flight_recorder.trigger(
                        "worker_error" if "HTTP" in str(reply.get("error") or "") else "target_lost_or_dead",
                        extra={"frameId": perception.frame_id, "error": reply.get("error")},
                    )
            elif action=="Space" and previous_hold is not None and not previous_hold.get("mapTemplate"):
                if pending_roll:
                    volley.release("roll")
                    stats.update(iceHeld=False,iceLocked=False)
                rolled_at=time.time()
                relock.arm(previous_hold,rolled_at)
                anchor_box=verified_boss or previous_hold
                anchor=(orbit.anchor if holding_boss else None) or (anchor_box["aimX"],anchor_box["aimY"])
                relock.remember_view(img,anchor,boss_patch,rolled_at)
                log_event("agent","roll_relock_pending",target=previous_hold["trackId"])
            elif action=="Space" and relock.rolled_again(boss_bar,time.time()):
                log_event("agent","roll_relock_renewed")
            elif keep_dodge:
                volley.sync_seq(reply)
                held = bool(reply.get("iceHeld"))
                if held:
                    volley.last_step = time.time()
                log_event("agent","boss_dodge_hold" if holding_boss else "ice_dodge_hold",held=held,target=volley.target,action=action)
                if not held:
                    volley.release("dodge_lock_lost")
            elif action=="RMB" and reply.get("iceHeld"):
                volley.sync_seq(reply)
                volley.start(box,point,time.time(),epoch=reply.get("iceEpoch", 0),cmd_seq=reply.get("cmdSeq", volley.cmd_seq))
                next_move = min(next_move, volley.started + .10)
                relock.clear()
                boss_patch = getattr(perception,"boss_patch",None) if volley.boss_lock else None
                orbit.reset()
                orbit.observe(point, None, now)
                if box.get("rollPrediction"):
                    log_event("agent","rollPrediction",approved=True,point=point)
                log_event("agent","ice_start",target=volley.target,iceEpoch=volley.ice_epoch,bossLock=volley.boss_lock,
                          outline=volley.outline_lock,afterRoll=bool(box.get("rollRelock")))
                if flight_recorder is not None:
                    flight_recorder.attach_command(
                        perception.frame_id, action=action, cmd_seq=reply.get("cmdSeq"),
                        target_id=volley.target, issued_ts=publish_ts, reply_ts=time.time(),
                        result="accepted", worker_state=reply,
                    )
                    flight_recorder.trigger("attack_approved", extra={"frameId": perception.frame_id, "target": volley.target})
            elif action=="strafe" and volley.active:
                volley.sync_seq(reply)
                if not reply.get("iceHeld"):
                    volley.release("step_lock_lost")
                    continue
                volley.last_step=time.time()
                if not holding_boss and box:
                    volley.last_box, volley.last_seen = dict(box), now
                log_event("agent","ice_locked_step",target=volley.target,point=point)
            result = reply.get("pause") or reply.get("error") or ("accepted" if reply.get("ok") else "rejected")
            death_patterns.signals.action(sample_time,"mark" if role=="mark" else action,result,point)
            log_event("agent", "input", action=action, result=result if str(result).isidentifier() else "error",
                      mode=mode, zone=zone, point=point, hp=round(hp, 3), mp=round(mp, 3),
                      key=skill_key, skill=skill, role=role, aimReplyMs=aim_reply_ms,
                      attackSource=getattr(perception,"attack_source",None),frameWaitMs=getattr(perception,"frame_wait_ms",None),
                      verifiedMs=getattr(perception,"verified_ms",None),sendMs=getattr(perception,"send_ms",None),
                      receivedMs=round(reply["receivedMs"]-publish_ts*1000,1) if reply.get("receivedMs") else None,
                      aimDownMs=round(reply["rightDownMs"]-publish_ts*1000,1) if reply.get("rightDownMs",0)>=publish_ts*1000 else None,
                      targets=[[t["trackId"], t["kind"], t.get("barPixels")] for t in boxes],
                      target=box.get("trackId") if box else None, surrounding=len(group),
                      dodgeReady=dodge_ready,dodgeKey=skills.dodge_key,dodgeMode=skills.dodge_mode, threat=danger.kind if danger else "hp_drop" if dodge_point else None,
                      escapePoint=exit_point, escapeBlocked=bool(group and not danger and not exit_point),
                      goal=nav.get("goalImg"), goalProjected=nav.get("goalProjectedImg"),
                      goalClamped=bool(nav.get("goalClamped")), goalCodePath=nav.get("goalCodePath"),
                      routeEnd=nav.get("routeEndImg"), alignmentStatus=nav.get("alignmentStatus"),
                      frontier=nav.get("frontierImg"), stuck=vision.stuck_count,
                      visitHeading=nav.get("visitHeading"),mapShift=vision.tab_history.shift,
                      goalKind=nav["goalKind"],exitLabel=nav.get("matchedGoalText"),bossReturn=vision.atlas.retrying,
                      expectedOrigin=nav["originImg"],observedOrigin=reply.get("observedOrigin"),
                      atlas=nav.get("atlasPosition"),atlasGuidance=bool(nav.get("atlasGuidance")),
                      revisiting=vision.atlas.revisiting,mapMode=stats["mapMode"],mapAssisted=vision.atlas.assisted,
                      destination=vision.atlas.goal,destinationId=vision.atlas.destination_id,
                      routeTerminal=vision.atlas.route_terminal,
                      routeRemaining=len(vision.atlas.path)*4 if vision.atlas.path else None,
                      moveHeld=move_held, moveHoldAction=reply.get("moveHoldAction"),
                      shift=round(vision.last_shift, 2), elapsedMs=round((time.time()-now)*1000))
            shut, error_streak, error = is_worker_shutdown_signal(reply, error_streak)
            if shut:
                shutdown_reason = error
                break
            if reply.get("pause"):
                pause(reply["pause"], "blocked_before_input")
                continue
            if not reply.get("ok"):
                stats["lastAction"] = reply.get("error", "input_held")
                if needs_escape_recheck(role,stats["lastAction"]) and (group or hp < 0.72 or drop >= tuning["dodge_hp_drop"]):
                    danger_until=max(danger_until,time.time()+.65)
                    log_event("audit","retreat_recheck",reason=stats["lastAction"],hp=hp)
                if action=="move" and stats["lastAction"]=="ORIGIN_CHANGED":
                    vision.atlas.replan()
                    vision.atlas_next=0.
                if action == "move" and stats["lastAction"] in ("PATH_BLOCKED","TRANSIT_BLOCKED","FORBIDDEN_POINT"):
                    cx, cy = nav["originImg"]
                    vision.record_block(now, _nearest_explore_dir_idx(point[0]-cx, point[1]-cy))
                    next_move = time.time() + tuning["move_interval_min"]
                if stats["lastAction"]=="NO_HOVER_OUTLINE" and box and not box.get("mapTemplate"):
                    probes.begin(img,box,now)
                    log_event("agent","hover_rejected",target=box.get("trackId"),point=point)
                if stats["lastAction"] in ("STATIC_BACKGROUND","NO_HOVER_OUTLINE") and box and not box.get("mapTemplate"):
                    if boss_goal.reject(box):
                        stats.update(bossGoal=boss_goal.point,bossGoalSource=boss_goal.source)
                    if vision.boss_hold and vision.boss_hold["trackId"] == box["trackId"]:
                        vision.boss_hold=None
                    if box["trackId"]==-1:
                        motion.reset()
                if stats["lastAction"] in ("TARGET_LOST","STATIC_BACKGROUND","NO_HOVER_OUTLINE") and box and box.get("kind")!="hp_bar" and not box.get("mapTemplate"):
                    vision.tracker.discard(box["trackId"])
                if not priority and (danger or stats["lastAction"] in ("TARGET_LOST", "PATTERN_CHANGED")):
                    last_nav = 0.0
                    stats.update(mode="MOVE", detectedMonsters=0, targetSource="none", bossPattern=None)
                    write_debug_boxes([], None, "MOVE", 0, zone=zone, goal_text=goal_text)
                write_json_safe(STATUS_FILE, stats)
                continue
            sent = time.time()
            if action in ("Space","evade_step") or role=="retreat":
                reason=danger.kind if danger else "surrounded" if group else "hp_drop" if dodge_point else "retreat"
                audit.escape(img,action,reason,hp,sent)
            if skill:
                skills.used(skill_key, sent)
                counts = stats["skillUses"]
                counts[skill] = counts.get(skill, 0)+1
                if role == "mark" and box is not None:
                    if boss_bar and boss_bar[0]=="boss" and (box.get("largeBody") or "bossTitle" in box):
                        mark_lock.begin(img,boss_bar,box,sent)
                        log_event("audit","boss_mark_cast",target=box["trackId"],point=point,zone=zone)
                    vision.mark_tracker.record(box, sent, boss_active=getattr(vision, "last_boss_active", False))
                    box["marked"] = True
                elif role == "channel" and box is not None:
                    if box.get("marked") or vision.mark_tracker.matches(box, sent, boss_active=getattr(vision, "last_boss_active", False)):
                        vision.mark_tracker.clear()
                        box["marked"] = False
                if action == "RMB" or role == "primary" or any(tok in skill.lower() for tok in ("ice", "frost", "freez", "glacial", "arctic")):
                    vision.last_ice_cast_ts = sent
            elif action == "RMB":
                vision.last_ice_cast_ts = sent
            if action in ("move", "strafe", "Space", "evade_step"):
                if danger:
                    evaded_pattern = danger
                if action == "move" and use_fast_move_hold and move_held:
                    interval = human_delay(0.16, 0.25)
                else:
                    interval = human_delay(tuning["move_interval_min"], tuning["move_interval_max"])
                    if action in ("strafe", "evade_step"):
                        interval *= tuning.get("combat_move_scale", 0.48)
                    interval += click_distance_extra_delay(last_click_img_pt, point, ref_span=float(w))
                if action == "move" and chasing_boss:
                    interval = max(interval, .75)
                next_move = sent + interval
                if volley.active and action in ("strafe", "evade_step"):
                    next_move = min(next_move, volley.last_step + .18)
                if action in ("move", "evade_step"):
                    if action == "move":
                        vision.previous_move = img
                        vision.previous_move_ts = sent
                        vision.previous_move_atlas_pos = vision.atlas.position if vision.atlas.aligned else None
                        if vision.atlas.aligned and nav.get("atlasPosition") and not boxes and not danger and nav["goalKind"] not in ("label","gold","boss_chase"):
                            cx,cy=nav["originImg"]
                            delta = point[0]-cx,point[1]-cy
                            atlas = vision.atlas
                            if blocked_run(atlas.move_samples,sent,atlas.destination_id,atlas.position,delta,len(atlas.path)*4):
                                release_move_hold("no_net_progress")
                                vision.reset_steering()
                                vision.record_block(sent,_nearest_explore_dir_idx(*delta))
                                atlas.pending=None
                                atlas.record_obstruction(atlas.position,delta,sent,bake=False)
                                atlas.replan()
                                vision.atlas_next=0.
                                log_event("audit","no_net_progress",destination=atlas.destination_id,position=atlas.position,delta=delta)
                            elif atlas.pending is None:
                                atlas.command(delta,sent)
                        else:
                            vision.atlas.move_samples.clear()
                    vision.direction = _nearest_explore_dir_idx(point[0]-w*0.5, point[1]-h*0.47)
                    if action == "move" and nav["goalKind"] not in ("label", "gold", "boss_chase"):
                        vision.remember_route(hsv, vision.direction, sent)
                    stats["moves"] += 1
                    if vision.stuck_count:
                        stats["unstucks"] += 1
                elif action == "Space":
                    last_dodge = sent
                    stats["dodges"] += 1
                else:
                    stats["strafes"] += 1
                    shots_since_orbit = 0
                    just_strafed = True
                    previous_side=point
            else:
                if role not in ("buff","mark"):
                    just_strafed = False
                if role == "retreat":
                    last_escape = sent
                    stats["escapeSkills"] += 1
                elif role not in ("buff", "mark"):
                    stats["attacks"] += 1
                    if "bossTitle" in box:
                        motion.shots+=1
                        log_event("audit","boss_focus",name=motion.name,skill=skill or action,zone=zone)
                    if not box.get("mapTemplate"):
                        audit.shot(img,box,skill or action,sent)
                    stats["combatAudit"]=audit.summary()
                    if box and box.get("barPixels") is not None:
                        pending_bar = (sent, box["trackId"], box["barPixels"])
                    shots_since_orbit += 1
                    if box["kind"] == "motion" and not box.get("outlineVerified") and not box.get("markLocked"):
                        if role in ("primary","area") and not box.get("markLocked"):
                            probes.begin(img,box,sent)
                        vision.tracker.record_motion_shot(box["trackId"], sent)
                        log_event("agent","motion_probe",target=box["trackId"],point=point)
                        motion_shots += 1
                    elif is_special_bar or _is_boss_grade_box(box):
                        motion_shots = 0
            if point is not None:
                last_click_img_pt = (int(point[0]), int(point[1]))
            stats["lastAction"] = f"{action} {point}"
            history.append({"t": now, "hp": hp, "action": action, "stuck": bool(vision.stuck_count), "surrounded": bool(group),
                            "minDistRatio": math.dist(point, (w*0.5, h*0.47))/w if box else 1.0})
            write_json_safe(STATUS_FILE, stats)
    except Exception as exc:
        import traceback
        shutdown_reason="agent_exception"
        stats["lastError"]=type(exc).__name__
        log_event("agent","agent_exception",trace=traceback.format_exc(limit=12),
                  zone=stats.get("currentZone"),mode=stats.get("mode"),action=stats.get("lastAction"),
                  hp=stats.get("lastHpRatio"),targets=stats.get("detectedMonsters"))
        raise
    finally:
        _legacy_feedback = None
        try:
            volley.release("shutdown")
        finally:
            hybrid.close()
            if feedback:
                feedback.close()
        if scanner is not None:
            scanner.close()
        map_targets.memory.close()
        try:
            call_worker("move_release", {})
        except Exception:
            pass
        if stats.get("channelHeld"):
            try:
                call_worker("channel_release", {})
            except Exception:
                pass
        audit.interrupt()
        stats["combatAudit"]=audit.summary()
        if "--managed" in sys.argv and shutdown_reason != "EMERGENCY_STOPPED":
            stats["tools"]=dict(auto_detect_monsters=False,auto_attack=False,auto_move=False,move_direction="AUTO")
            write_json_safe(TOOLS_STATE_FILE,stats["tools"])
        else:
            stats["tools"] = shutdown_all_linked_tools(shutdown_reason)
        stats["lastObservation"]={k:stats.get(k) for k in ("mode","lastAction","detectedMonsters","targetSource","lastHpRatio")}
        log_event("agent","agent_exit",reason=shutdown_reason,stopRequested=STOP_FLAG.exists(),observation=stats["lastObservation"])
        stats.update(running=False, mode="STOPPED", lastAction=shutdown_reason, detectedMonsters=0, frozenTargets=0, markedTargets=0, targetSource="none", bossPattern=None)
        write_debug_boxes([], None, "STOPPED", 0)
        write_json_safe(STATUS_FILE, stats)
        if flight_recorder is not None:
            flight_recorder.close()
        quest.close()
        vision.close()


if __name__ == "__main__":
    main(manual_navigation="--manual-navigation" in sys.argv[1:])
