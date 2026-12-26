"""순수 비전 AI 공용 입출력 · HUD/패널 안전 가드 · 사망/부활 · 상호작용 영역 코어.

AI 학습 이전 구 로컬 자동 진행 도구(poe2_local_reflex_bot, poe2_checkpoint, legacy_safety)에서
순수 비전 AI(vision_session, demo_recording, vision_ranged 등)가 실제로 필요로 하는
최소 공용 안전/입출력 헬퍼만 분리해 자립 모듈로 구성했다.
"""
from __future__ import annotations

import atexit
from collections import deque
import ctypes
import ctypes.wintypes
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import zipfile

import cv2
import numpy as np

from .poe2_quest_goal_matcher import (
    _label_features,
    build_goal_profile,
    classify_label_target,
    extract_dark_label_boxes_bgr,
    is_interaction_label,
    match_portal_label,
    normalize_ko_text,
    stash_pair,
)
from .state import ROOT as BASE_DIR, log_event
from .tab_atlas import instance_key

_legacy_feedback = None
_LAST_CURSOR_XY: Optional[Tuple[int, int]] = None


@lru_cache(maxsize=8)
def _get_hanning(w: int, h: int) -> np.ndarray:
    return cv2.createHanningWindow((int(w), int(h)), cv2.CV_32F)


def _is_in_hud_mask(nx: float, ny: float) -> bool:
    if ny > 0.80 or ny < 0.035:
        return True
    if 0.28 <= nx <= 0.72 and ny <= 0.14:
        return True
    if nx < 0.22 and ny > 0.71:
        return True
    if nx > 0.82 and ny > 0.71:
        return True
    if nx < 0.12 and ny < 0.14:
        return True
    if nx < 0.045 and 0.12 <= ny <= 0.50:
        return True
    if nx > 0.85 and ny < 0.30:
        return True
    return False

WORKER_FILE = BASE_DIR / "worker.json"


STATUS_FILE = BASE_DIR / "reflex_bot_status.json"


DEBUG_BOXES_FILE = BASE_DIR / "reflex_debug_boxes.json"


TOOLS_STATE_FILE = BASE_DIR / "reflex_tools_state.json"


TUNING_FILE = BASE_DIR / "reflex_tuning.json"


STOP_FLAG = BASE_DIR / "reflex_stop.flag"


PAUSE_FLAG = BASE_DIR / "reflex_pause.flag"


STREAM_STOP_FLAG = BASE_DIR / "continuous_stream_stop.flag"


OVERLAY_STOP_FLAG = BASE_DIR / "debug_overlay_stop.flag"


OVERLAY_HEARTBEAT_FILE = BASE_DIR / "overlay_heartbeat.json"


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


def flat_drop_plates(hsv):
    h,w=hsv.shape[:2]
    gold=cv2.inRange(hsv,(8,105,172),(34,220,255))
    for left,top,width,height,count in cv2.connectedComponentsWithStats(gold)[2][1:]:
        if not (.021*h<=height<=.04*h and .04*w<=width<=.20*w and count>=width*height*.65):
            continue
        patch=hsv[top:top+height,left:left+width]
        background=np.median(patch.reshape(-1,3),axis=0)
        even=np.max(np.abs(patch-background),axis=2)<12
        if even.mean()<.59 or np.count_nonzero(patch[:,:,2]<55)<12:
            continue
        if sum(side.mean()>=.7 for side in (even[:2],even[-2:],even[:,:2],even[:,-2:]))>=3:
            yield tuple(map(int,(left,top,width,height)))


def _has_panel_title(hsv: np.ndarray, x: float, y: float) -> bool:
    h, w = hsv.shape[:2]
    area = hsv[int(h*(y-0.013)):int(h*(y+0.013)), int(w*(x-0.055)):int(w*(x+0.055))]
    gold = cv2.inRange(area, (10, 35, 172), (36, 255, 255))
    if cv2.countNonZero(gold)<=gold.size*.38:
        return False
    ox,oy=int(w*(x-.055)),int(h*(y-.013))
    for left,top,width,height in flat_drop_plates(hsv):
        x1,y1=left-ox,top-oy
        if x1+width>0 and y1+height>0:
            gold[max(0,y1):y1+height,max(0,x1):x1+width]=0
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
        from .vision_atlas_mapping import _detect_inventory_panel_header
        if any(_detect_inventory_panel_header(img_bgr,h,w,client_y=v) for v in (True,False)):
            return True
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


def count_tab_overlay_wall_pixels_bgr(frame_bgr: np.ndarray) -> int:
    """중앙 시야의 PoE2 Tab 반투명 전체맵 '얇고 긴 지형선 세그먼트' 픽셀 수를 반환한다.

    파란 날개·얼음 파편·체크포인트 횃불 같은 뭉툭한 파란 덩어리(blob)를 제외하고,
    국소 채움률 < 0.38인 얇은 선분 중 대각선 길이 >= 16px인 연결 성분 픽셀만 합산한다.
    """
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return 0
    h, w = frame_bgr.shape[:2]
    if h < 160 or w < 240:
        return 0
    if (h, w) != (576, 960):
        frame_bgr = cv2.resize(frame_bgr, (960, 576), interpolation=cv2.INTER_AREA)
        h, w = 576, 960
    y0, y1 = int(h * 0.12), int(h * 0.76)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return 0
    try:
        mask, _px_count = extract_tab_minimap_walls_bgr(roi, x0, y0, w, h)
        if mask is None or mask.size == 0:
            return 0
        local_fill = cv2.blur((mask > 0).astype(np.float32), (9, 9))
        thin_mask = ((mask > 0) & (local_fill < 0.38)).astype(np.uint8) * 255
        num, _labels, stats, _ = cv2.connectedComponentsWithStats(thin_mask)
        elongated_px = 0
        for i in range(1, num):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            diag = math.hypot(bw, bh)
            fill = area / max(1.0, float(bw * bh))
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if diag >= 16.0 and (fill < 0.38 or aspect >= 3.5):
                elongated_px += area
        return int(elongated_px)
    except Exception:
        return 0


def is_tab_overlay_map_open_bgr(frame_bgr: np.ndarray, min_wall_pixels: int = 500) -> bool:
    """중앙 시야에 PoE2 Tab 반투명 전체맵(얇고 긴 파란/청록 지형선)이 켜져 있는지 순수 시각으로 판별한다."""
    return count_tab_overlay_wall_pixels_bgr(frame_bgr) >= int(min_wall_pixels)


class TabOverlayMapGuard:
    """밝은 바닥/구석에서 켜진 Tab 지도를 잘못 끄지 않도록 다중 프레임 연속 미검출 + 토글 전후 픽셀 증감 자기복원 가드."""

    def __init__(
        self,
        *,
        min_wall_pixels: int = 500,
        required_closed_frames: int = 5,
        cooldown_sec: float = 45.0,
        restore_cooldown_sec: float = 60.0,
    ) -> None:
        self.min_wall_pixels = int(min_wall_pixels)
        self.required_closed_frames = max(2, int(required_closed_frames))
        self.cooldown_sec = float(cooldown_sec)
        self.restore_cooldown_sec = float(restore_cooldown_sec)
        self._closed_streak: int = 0
        self._last_toggle_mono: float = -999.0
        self._pending_verify_before_px: Optional[int] = None
        self._pending_verify_at_mono: float = 0.0
        self._restored_once: bool = False

    def reset_for_zone(self) -> None:
        self._closed_streak = 0
        self._pending_verify_before_px = None
        self._restored_once = False
        self._last_toggle_mono = -999.0

    def evaluate(self, wall_px: int, now_mono: float) -> Optional[str]:
        """'open' (켜기), 'restore' (잘못 끈 맵 1회 복원), 또는 None(누르지 않음)을 반환한다."""
        px = int(wall_px)
        # 1. 직전 Tab 토글 후 0.35초 이상 경과 시 픽셀 증감 자기검증
        if self._pending_verify_before_px is not None and (now_mono - self._pending_verify_at_mono) >= 0.35:
            before_px = self._pending_verify_before_px
            self._pending_verify_before_px = None
            # 방금 눌렀는데 얇은 지형선 픽셀이 오히려 절반 미만으로 급감했다면 켜진 지도를 꺼버린 것 -> 1회만 즉시 복원 후 60초 쿨다운
            if before_px >= 100 and px < max(40, int(before_px * 0.5)) and not self._restored_once:
                self._restored_once = True
                self._closed_streak = 0
                self._last_toggle_mono = now_mono + max(0.0, self.restore_cooldown_sec - self.cooldown_sec)
                return "restore"
            if px >= self.min_wall_pixels:
                self._restored_once = False

        if px >= self.min_wall_pixels:
            self._closed_streak = 0
            return None

        self._closed_streak += 1
        if self._closed_streak < self.required_closed_frames:
            return None
        if (now_mono - self._last_toggle_mono) < self.cooldown_sec:
            return None

        self._closed_streak = 0
        self._last_toggle_mono = now_mono
        self._pending_verify_before_px = px
        self._pending_verify_at_mono = now_mono
        return "open"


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


def img_to_screen_xy(ix: int, iy: int, shot: Dict[str, Any]) -> Tuple[int, int]:
    img_w = max(1, int(shot.get("imageWidth") or 640))
    img_h = max(1, int(shot.get("imageHeight") or 384))
    crop_x = int(shot.get("cropX", shot.get("originX", 0)))
    crop_y = int(shot.get("cropY", shot.get("originY", 0)))
    crop_w = int(shot.get("cropWidth") or shot.get("screenWidth") or 2560)
    crop_h = int(shot.get("cropHeight") or shot.get("screenHeight") or 1440)
    return crop_x + round(ix*crop_w/img_w), crop_y + round(iy*crop_h/img_h)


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


# --- Death & Revive Safety Helpers (from poe2_checkpoint) ---
@lru_cache(maxsize=1)
def _button():
    return cv2.imread(str(Path(__file__).with_name("checkpoint_button.png")), 0)


_life_label = re.compile(r"^(?:생\s*명\s*력|life)\s*[:：]?\s*", re.I)
_reader = None
_busy = threading.Lock()


def _zero_life(lines):
    values = [_life_label.sub("", line.strip()) for line in lines
              if _life_label.match(line.strip())]
    return len(values) == 1 and bool(re.fullmatch(
        r"0\s*/\s*[1-9](?:[0-9]{0,5}|[0-9]{0,2},[0-9]{3})", values[0]))


@atexit.register
def _close_reader():
    global _reader
    reader, _reader = _reader, None
    if reader is not None:
        try:
            reader.close()
        except (OSError, subprocess.TimeoutExpired):
            pass


def _life_lines(crop):
    # WinRT startup and pipe reads can hang. Allow only one in-flight crop,
    # never reuse a late result for another frame.
    global _reader
    if not _busy.acquire(False):
        return []
    done = threading.Event()
    lines = []
    try:
        if _reader is None or _reader._closed:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            _reader = PersistentWinRtOcr("ko")
        reader = _reader
        image = crop.copy()

        def abort_stalled_read():
            if not done.is_set():
                try:
                    reader.close()
                except (OSError, subprocess.TimeoutExpired):
                    pass

        def read():
            try:
                rows = reader.recognize_bgr(image, upscale=max(2, 720/image.shape[1]))
                for row in rows:
                    if (row["x"] <= 0 or row["x"] + row["w"] >= image.shape[1]
                            or row["y"] <= 0 or row["y"] + row["h"] >= image.shape[0]):
                        if _life_label.match(row["text"]):
                            lines.clear()
                            return
                        continue
                    lines.append(row["text"])
            except Exception:
                lines.clear()
            finally:
                done.set()
                _busy.release()

        threading.Thread(target=read, daemon=True).start()
    except Exception:
        _busy.release()
        return []
    if done.wait(.35):
        return lines
    watchdog = threading.Timer(4, abort_stalled_read)
    watchdog.daemon = True
    watchdog.start()
    return []


def death_banner(frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    h, w = frame.shape[:2]
    if h < 120 or w < 160:
        return False
    hp, mp = estimate_hp_mp_ratio_bgr(frame)
    if hp > .15 or (mp < .02 and _button_point(frame) is None):
        return False
    return _zero_life(_life_lines(frame[int(.71*h):int(.79*h), :int(.15*w)]))


def _banner_visible(frame):
    red=cv2.inRange(frame[384:410,423:539],(0,0,100),(80,80,255))
    return cv2.countNonZero(red)>50


def revive_point(image, *, recap=False):
    if image is None or estimate_hp_mp_ratio_bgr(image)[0] > .02:
        return None
    point = _button_point(image)
    if point and (recap or _banner_visible(cv2.resize(image,(960,576)))):
        if death_banner(image):
            return point
    return revive_point_from_overlay(image)


def revive_point_from_overlay(image):
    """Fallback death-screen detector using red '사망했습니다' banner + center revive button OCR/fallback."""
    if image is None or getattr(image, "ndim", 0) != 3 or image.shape[2] != 3:
        return None
    frame = cv2.resize(image, (960, 576)) if image.shape[:2] != (576, 960) else image
    hp_ratio = float(estimate_hp_mp_ratio_bgr(frame)[0])
    if hp_ratio > 0.18:
        return None
    if not _banner_visible(frame):
        return None
    rows = []
    try:
        from . import panels as _panels
        crop = frame[375:455, 410:560]
        rows = _panels.passive_text(crop) or []
    except Exception:
        rows = []
    has_death = False
    death_row = None
    revive_pt = None
    for row in rows:
        txt = str(row.get("text") or "")
        low = txt.lower()
        if any(k in txt for k in ("사망", "죽었")) or any(k in low for k in ("died", "dead")):
            has_death = True
            death_row = row
        if any(k in txt for k in ("부활", "체크", "은신처", "마을")) or any(k in low for k in ("revive", "checkpoint", "resurrect")):
            rx = 410 + int(round(float(row["x"]) + float(row["w"]) * 0.5))
            ry = 375 + int(round(float(row["y"]) + float(row["h"]) * 0.5))
            revive_pt = (rx, ry)
    if has_death and revive_pt is None and death_row is not None:
        # 8px-tall revive button text can be mangled by OCR; place click directly below '사망했습니다'.
        rx = max(430, min(530, 410 + int(round(float(death_row["x"]) + float(death_row["w"]) * 0.5)) + 10))
        ry = max(418, min(442, 375 + int(round(float(death_row["y"]) + float(death_row["h"]))) + 26))
        revive_pt = (rx, ry)
    # If HP is definitively 0.0 and red death banner is visible, fall back to center revive button even if OCR mangles Korean glyphs
    if revive_pt is None and hp_ratio <= 0.02:
        revive_pt = (480, 430)
        has_death = True
    if (has_death or hp_ratio <= 0.02) and revive_pt is not None:
        ih, iw = image.shape[:2]
        return (
            round(revive_pt[0] * iw / 960),
            round(revive_pt[1] * ih / 576),
        )
    return None


def _button_point(image):
    if _button() is None:
        return None
    frame = cv2.resize(image,(960,576))
    text = _button()[:,26:-26]
    row = cv2.cvtColor(frame[415:445,342:650],cv2.COLOR_BGR2GRAY)
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(row,text,cv2.TM_CCOEFF_NORMED))
    if score<=.82:
        return None
    return round((342+x+text.shape[1]/2)*image.shape[1]/960),round((415+y+text.shape[0]/2)*image.shape[0]/576)


def _confirmed(image):
    return revive_point(image) is not None


def return_to_checkpoint(worker, capture, ready):
    if not ready():
        return False
    frame, point = capture()
    if not _confirmed(frame):
        return False

    def guarded(action, args):
        if not ready():
            return {"ok": False}
        if action == "click":
            fresh, target = capture()
            if target != point or not _confirmed(fresh) or not ready():
                return {"ok": False}
        return worker(action, args)

    reply = smooth_click(guarded, *point, button="left", settle_fn=time.sleep)
    return bool(reply.get("ok") and not reply.get("emergencyStopped"))


def chart_point(frame):
    point=revive_point(frame)
    if not point or frame.shape[:2]!=(576,960):
        return None
    x,y=point
    expected=409 if abs(x-480)<8 else 337 if abs(x-551)<8 else None
    if expected is None:
        return None
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    for cx in (expected,expected-1,expected+1):
        bars=(gray[y-7:y+6,cx-8:cx+8]>115).sum(axis=0)
        if (bars[2:4].max()>=4 and bars[5:7].max()>=9 and bars[9:11].max()>=2 and
                bars[12:14].max()>=6 and bars[[0,4,8,11,15]].max()<4):
            return expected,y
    return None


def recap_close(frame):
    from .panels import close_point,passive_text
    from .poe2_quest_goal_matcher import normalize_ko_text
    if frame is None or estimate_hp_mp_ratio_bgr(frame)[0]>.02:
        return None
    if (frame.shape[:2]==(576,960) and revive_point(frame,recap=True)
            and close_point(frame,643,206,recap=True)):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        panel = gray[231:401,310:646]
        heading = gray[199:213,454:504]
        damage = gray[254:399,314:470]
        if ((panel < 60).mean() > .84 and 50 <= (heading > 90).sum() <= 145
                and 450 <= (damage > 75).sum() <= 3200):
            return 643,206
    lines=passive_text(frame[20:134,40:921])
    titles=[r for r in lines if normalize_ko_text(r["text"]) in
            ("사망통계","사망정보","사망원인","사망요약","죽음통계","죽음요약","사망분석","deathrecap")]
    if len(titles)!=1:
        return None
    title=titles[0]
    y=20+round(title["y"]+title["h"]/2)
    x=40+title["x"]+title["w"]
    mask=cv2.inRange(frame,(0,0,75),(100,110,255))
    points=[]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        u,v,w,h=cv2.boundingRect(contour)
        pt=u+w//2,v+h//2
        if 7<=w<=20 and 7<=h<=20 and pt[0]>x and abs(pt[1]-y)<8 and close_point(frame,*pt):
            points.append(pt)
    return points[0] if len(points)==1 else None


def recap_toggle(frame,before):
    point=chart_point(before)
    if not point or frame.shape!=before.shape or revive_point(frame,recap=True)!=revive_point(before):
        return None
    x,y=point
    template=cv2.cvtColor(before[y-10:y+11,x-10:x+11],cv2.COLOR_BGR2GRAY)
    patch=cv2.cvtColor(frame[y-10:y+11,x-10:x+11],cv2.COLOR_BGR2GRAY)
    if cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]>.80:
        return point
    return None


class DeathRecap:
    def __init__(self,root):
        self.root=root
        self.started=self.clicked=None
        self.before=self.saved=None
        self.finished=False

    def advance(self,frame,click,now,detail=None):
        if self.finished:
            return True
        if frame is None:
            return False
        if self.started is None:
            self.started=now
        if self.clicked is None:
            if now-self.started>=.65 and revive_point(frame,recap=True) and not revive_point(frame):
                opened=recap_close(frame)
                if opened:
                    self.before=frame.copy()
                    self.clicked=now-.65
                    photo=detail() if detail else None
                    self.root.mkdir(parents=True,exist_ok=True)
                    path=self.root/f"death_stats_{int(self.clicked*1000)}.png"
                    if cv2.imwrite(str(path),photo if photo is not None else frame):
                        self.saved=path
                        log_event("session","death_stats_saved",image=str(path),recovered=True)
                    return False
                for path in sorted((self.root.parent/"screenshots").glob("screen_*.jpg"),reverse=True)[:12]:
                    before=cv2.imread(str(path))
                    if before is None:
                        continue
                    point=recap_toggle(frame,before)
                    if point:
                        self.before=before
                        self.clicked=now-.65
                        return False
            point=chart_point(frame)
            if point and click(point,lambda f:chart_point(f)==point):
                self.before=frame.copy()
                self.clicked=now
                log_event("session","death_stats_open",point=point)
            elif now-self.started>=2 and revive_point(frame):
                log_event("session","death_stats_unavailable",reason="chart_not_confirmed")
                self.finished=True
            return self.finished
        elapsed=now-self.clicked
        if elapsed<.65:
            return False
        if self.saved is None:
            delta=cv2.absdiff(frame[35:380],self.before[35:380])
            changed=(cv2.cvtColor(delta,cv2.COLOR_BGR2GRAY)>35).sum()>14000
            changed=bool(changed)
            if not changed and elapsed<2:
                return False
            photo=detail() if detail else None
            if photo is None:
                photo=frame
            view=cv2.resize(photo,(960,576))
            if _banner_visible(view) or not changed:
                if now-self.started<4:
                    self.before=self.clicked=None
                    log_event("session","death_stats_retry",reason="panel_not_open")
                    return False
                log_event("session","death_stats_unavailable",reason="panel_not_open")
                self.finished=True
                return True
            try:
                self.root.mkdir(parents=True,exist_ok=True)
                path=self.root/f"death_stats_{int(self.clicked*1000)}.png"
                if not cv2.imwrite(str(path),photo) or not path.stat().st_size:
                    raise OSError("save")
                self.saved=path
                log_event("session","death_stats_saved",image=str(path),panelChanged=changed)
            except (OSError,cv2.error):
                if elapsed<4:
                    return False
                log_event("session","death_stats_unavailable",reason="save_failed")
                self.finished=True
                return True
        if revive_point(frame):
            self.finished=True
            return True
        point=recap_close(frame)
        if point is None and self.before is not None:
            point=recap_toggle(frame,self.before)
            if point and click(point,lambda f:recap_toggle(f,self.before)==point):
                log_event("session","death_stats_closed")
            return False
        if point and click(point,lambda f:recap_close(f)==point):
            log_event("session","death_stats_closed")
        return False




# --- Optional Screen Panel Veto Loader ---
def _veto_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide/training/legacy_auto"


def _veto_features(frame: np.ndarray) -> np.ndarray:
    if frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected 960x576 BGR")
    gray = cv2.cvtColor(frame[26:460, :731], cv2.COLOR_BGR2GRAY)
    gray[174:, :450] = 0
    small = cv2.resize(gray, (96, 60), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 40, 100)
    return np.concatenate([cv2.resize(a, (16, 10), interpolation=cv2.INTER_AREA).ravel()
                           for a in (small, edges)]) / 255.0


def _veto_qualified(stats: np.ndarray) -> bool:
    counts, clips, correct = stats.reshape(3, 2)
    return bool(np.all(counts >= 50) and np.all(clips >= 3)
                and np.all(clips <= counts) and np.all(correct <= counts)
                and np.all(correct / counts >= [0.95, 0.98]))


def load_veto(root: Optional[Path] = None):
    try:
        with ((root or _veto_root()) / "safety.npz").open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > 8192:
                return None
            with zipfile.ZipFile(stream) as archive:
                if (sorted(archive.namelist()) != ["ridge_v1.npy", "stats.npy"]
                        or any(i.compress_type != zipfile.ZIP_STORED or i.file_size > 4096
                               for i in archive.infolist())):
                    return None
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                w, stats = data["ridge_v1"], data["stats"]
            for a, size in ((w, 321), (stats, 6)):
                if a.shape != (size,) or a.dtype != np.float64 or not np.isfinite(a).all():
                    return None
            if not _veto_qualified(stats) or np.max(np.abs(w)) > 1000:
                return None
    except (OSError, KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile):
        return None
    return lambda frame: bool(_veto_features(frame) @ w[:-1] + w[-1] >= 0)
