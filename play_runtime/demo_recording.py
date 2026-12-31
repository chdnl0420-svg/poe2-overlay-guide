"""Local human demonstrations. Resume only an explicitly started session."""
from collections import deque
import ctypes
from ctypes import wintypes
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid

import cv2
import numpy as np

from .economy_action_link import CLICK_BUTTONS, make_action_meta
from .economy_evidence import EconomyEvidenceCollector
from .demo_observation import frame_context, observed_area
from .game_frames import GameFrames
from .learning_history import RecordingClock

try:
    from .vision_activity_recorder import ActivityRecorder
except Exception:
    ActivityRecorder = None


_ACTIVITY_KINDS = frozenset({
    "inventory", "stash", "vendor", "passive", "skill", "quest", "map",
    "death", "transition", "field", "town", "hideout", "waypoint", "observation",
})
_MOUSE_ACTION_CODES = frozenset({1, 2, 4, 5, 6})
_MOUSE_ACTION_NAMES = frozenset({
    "mouse_left", "mouse_right", "mouse_middle", "mouse_x1", "mouse_x2",
})
_VETO_KEY_CODES = frozenset()
_ALLOWED_ACTION_RE = re.compile(
    r"^(?:mouse_(?:left|right|middle|x1|x2)|move_(?:up|down|left|right)|dodge|"
    r"skill_[1-8]|flask_[1-5]|ctrl|shift|alt|tab|inventory_toggle|portal)$"
)
_PASSIVE_HEADERS = frozenset({"passive", "passive_refund"})
_SKILL_HEADERS = frozenset({
    "skills", "skill", "gem_cutting", "gem_cutting_skill",
    "gem_cutting_support", "gem_cutting_spirit",
})
_MAP_HEADERS = frozenset({"world", "map"})
_SIDECAR_HEADER_WHITELIST = frozenset({
    "inventory", "stash", "vendor", "waypoint", "quest",
}) | _PASSIVE_HEADERS | _SKILL_HEADERS | _MAP_HEADERS
_SIDECAR_UI_ACTIVITY_KINDS = frozenset({"waypoint", "passive", "skill", "quest", "map"})
_IDLE_TIMEOUT_SEC = 60.0
_IDLE_TIME_EPS = 1e-9


class _End(Exception):
    def __init__(self, reason, detail="", risk_code=None):
        self.risk_code = risk_code or reason
        super().__init__(reason)
        self.detail = detail


_MESSAGES = {
    "target_changed": "게임이 종료되거나 창이 변경되었습니다. 다시 녹화를 시작하세요.",
    "no_game": "POE2를 실행하고 캐릭터로 접속한 뒤 다시 시작하세요.",
    "focus_failed": "게임 전환에 실패했습니다. 가이드와 게임의 실행 권한을 맞추고 다시 시작하세요.",
    "focus_lost": "게임 창 복귀를 기다립니다.",
    "bindings": "게임의 이동 방식과 키 설정을 저장한 뒤 다시 시도하세요.",
    "frame_timeout": "게임 화면 수신이 지연됩니다. 게임 창을 복원하고 다시 시작하세요.",
    "unsafe_screen": "채팅과 메뉴를 닫고 생명력이 보이는 플레이 화면에서 다시 시작하세요.",
    "menu_or_edit": "메뉴와 채팅을 닫으면 자동 재개됩니다.",
    "idle": "60초 동안 이동이나 입력이 없어 일시 정지했습니다. 조작하면 바로 재개됩니다.",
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


def client_view(shot, image, rect, *, native=True):
    x, y, w, h = rect
    dx, dy = x - shot["cropX"], y - shot["cropY"]
    cw, ch = shot["cropWidth"], shot["cropHeight"]
    if min(dx, dy) < 0 or w < 320 or h < 200 or dx+w > cw or dy+h > ch:
        raise _End("geometry")
    if native and (image is None or image.shape != (ch, cw, 3)):
        raise _End("geometry")
    ih, iw = image.shape[:2]
    return image[(dy*ih+ch-1)//ch:(dy+h)*ih//ch,
                 (dx*iw+cw-1)//cw:(dx+w)*iw//cw]


def _crop(shot, image, rect, *, native=False):
    region = client_view(shot, image, rect, native=native)
    x, y, w, h = rect
    u, v = (shot["cursorX"]-x)/w, (shot["cursorY"]-y)/h
    cursor = [u, v] if 0 <= u < 1 and 0 <= v < 1 else None
    return cv2.resize(region, (960, 576)), cursor


class _RecordingKeys(dict):
    """Keep slot bindings alongside the unchanged physical action map."""


def _bindings(text):
    from . import skill_bar
    mode, moves = skill_bar.movement_bindings(text)
    if mode == "unsupported":
        raise _End("bindings")
    keys = _RecordingKeys({ord(key): "move_"+direction for direction, key in moves.items()})
    keys.update({1: "mouse_left", 2: "mouse_right", 4: "mouse_middle",
                 5: "mouse_x1", 6: "mouse_x2"})
    dodge = skill_bar.dodge_binding(text)
    if dodge:
        keys.setdefault(32 if dodge == "Space" else ord(dodge), "dodge")
    keys.slots = skill_bar.bindings(text)
    for slot, key in keys.slots.items():
        if len(key) == 1:
            keys.setdefault(ord(key), f"skill_{slot}")
        elif key.startswith("F") and key[1:].isdigit():
            keys.setdefault(111 + int(key[1:]), f"skill_{slot}")
    section = "WASD_ACTION_KEYS" if "last_selected_KBM_input_mode=wasd" in (text or "") else "ACTION_KEYS"
    active = False
    flask_codes = {}
    inv_code = None
    portal_code = None
    map_code = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            active = stripped == f"[{section}]"
            continue
        if not active or "=" not in stripped:
            continue
        k, _, v = stripped.partition("=")
        k = k.strip()
        tok = v.strip().split()[0] if v.strip() else ""
        if not tok.isdigit():
            continue
        code = int(tok)
        if code <= 0:
            continue
        if (m := re.fullmatch(r"use_flask_in_slot([1-5])", k)):
            flask_codes[int(m[1])] = code
        elif k == "open_inventory_panel":
            inv_code = code
        elif k == "use_portal_scroll":
            portal_code = code
        elif k == "open_map":
            map_code = code
    for idx in range(1, 6):
        code = flask_codes.get(idx)
        keys.setdefault(code if code else (48 + idx), f"flask_{idx}")
    keys.setdefault(inv_code or 73, "inventory_toggle")
    keys.setdefault(portal_code or 66, "portal")
    keys.setdefault(map_code or 9, "tab")
    keys.setdefault(9, "tab")
    keys.setdefault(16, "shift")
    keys.setdefault(17, "ctrl")
    keys.setdefault(18, "alt")
    return keys


def _chat(frame):
    # Fixed 960x576 client coordinates. A long chat border is enough to veto.
    gray = cv2.cvtColor(frame[285:472, 16:348], cv2.COLOR_BGR2GRAY)
    edges = np.diff(gray.astype(np.int16), axis=0)
    if ((np.abs(edges) > 18).mean(axis=1) > .72).any():
        return True
    # On dim terrain require a coherent step down into the input box and
    # a step back up 10-36 pixels later, just above the globes.
    entry = edges[380-285:]
    tops = np.flatnonzero((entry < -5).mean(axis=1) > .65)
    bottoms = (entry > 5).mean(axis=1) > .65
    return any(bottoms[y+10:y+37].any() for y in tops)


def _stash_grid_explains_chat(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    chat_gray = gray[285:472, 16:348].astype(np.int16)
    chat_edges = np.diff(chat_gray, axis=0)
    strong_rows = np.flatnonzero((np.abs(chat_edges) > 18).mean(axis=1) > .72) + 285
    if strong_rows.size == 0:
        return False
    stash_gray = gray[75:415, 13:337].astype(np.int16)
    h_density = (np.abs(np.diff(stash_gray, axis=0)) > 18).mean(axis=1)
    h_rows = set((np.flatnonzero(h_density > .50) + 75).tolist())
    best_y_phase = None
    best_h_hits = set()
    best_h_score = -1.0
    for phase in range(78, 85):
        hits = {
            k for k in range(13)
            if any((phase + 27 * k + d) in h_rows for d in (-1, 0, 1))
        }
        score = sum(
            float(h_density[phase + 27 * k + d - 75])
            for k in hits
            for d in (-1, 0, 1)
        )
        if (len(hits), score) > (len(best_h_hits), best_h_score):
            best_y_phase = phase
            best_h_hits = hits
            best_h_score = score
    if best_y_phase is None or len(best_h_hits) < 5:
        return False
    if sum(1 for k in best_h_hits if k <= 7) < 2 or sum(1 for k in best_h_hits if k >= 8) < 2:
        return False
    allowed_y = {
        best_y_phase + 27 * k + d
        for k in range(8, 13)
        for d in (-1, 0, 1)
    }
    allowed_y.update((best_y_phase + 324 + 2, best_y_phase + 324 + 3))
    allowed_y_wide = set(allowed_y)
    allowed_y_wide.update(best_y_phase + 27 * k + 2 for k in range(8, 13))
    entry = chat_edges[380 - 285:]
    tops = np.flatnonzero((entry < -5).mean(axis=1) > .65)
    bottoms = (entry > 5).mean(axis=1) > .65
    pos_strong = set((np.flatnonzero((chat_edges > 18).mean(axis=1) > .72) + 285).tolist())
    neg_strong = set((np.flatnonzero((chat_edges < -18).mean(axis=1) > .72) + 285).tolist())
    k11_rows = {best_y_phase + 27 * 11 + d for d in (-1, 0, 1)}
    k12_rows = {best_y_phase + 27 * 12 + d for d in (-1, 0, 1)}
    for y in tops:
        matched_bottoms = np.flatnonzero(bottoms[y + 10:y + 37]) + y + 10
        for b in matched_bottoms:
            top_y = int(y) + 380
            bot_y = int(b) + 380
            is_grid_pair = (
                top_y in k11_rows
                and bot_y in k12_rows
                and top_y in neg_strong
                and bot_y in pos_strong
                and any((top_y - step) in pos_strong for step in (1, 2, 3))
                and any((bot_y + step) in neg_strong for step in (1, 2, 3))
            )
            if not is_grid_pair:
                return False
    if any(int(y) not in allowed_y for y in strong_rows):
        return False
    upper_edges = chat_edges[:456 - 285]
    mod_rows = np.flatnonzero((np.abs(upper_edges) > 8).mean(axis=1) > .65) + 285
    if any(int(y) not in allowed_y for y in mod_rows):
        return False
    step_neg = np.flatnonzero((upper_edges < -5).mean(axis=1) > .65) + 285
    step_pos = np.flatnonzero((upper_edges > 5).mean(axis=1) > .65) + 285
    if any(int(y) not in allowed_y_wide for y in step_neg):
        return False
    if any(int(y) not in allowed_y_wide for y in step_pos):
        return False
    for y in strong_rows:
        gap = np.abs(np.diff(gray[int(y):int(y) + 2, 339:368].astype(np.int16), axis=0))
        if (gap > 18).mean() > .55 or (gap > 10).mean() > .70:
            return False
    y_grid_top = max(75, best_y_phase + 27 * min(best_h_hits))
    y_grid_bot = min(410, best_y_phase + 324)
    if y_grid_bot - y_grid_top < 108:
        return False
    v_edges = np.abs(np.diff(gray[y_grid_top:y_grid_bot, 10:342].astype(np.int16), axis=1))
    v_density = (v_edges > 18).mean(axis=0)
    v_cols = set((np.flatnonzero(v_density > .35) + 10).tolist())
    best_x_phase = None
    best_v_hits = []
    best_v_score = -1.0
    for phase in range(11, 16):
        hits = [
            m for m in range(1, 12)
            if any((phase + 27 * m + d) in v_cols for d in (-1, 0, 1))
        ]
        score = sum(
            float(v_density[phase + 27 * m + d - 10])
            for m in hits
            for d in (-1, 0, 1)
        )
        if (len(hits), score) > (len(best_v_hits), best_v_score):
            best_x_phase = phase
            best_v_hits = hits
            best_v_score = score
    if best_x_phase is None or len(best_v_hits) < 4:
        return False
    if (best_v_hits[-1] - best_v_hits[0]) * 27 < 135:
        return False
    internal_cols = sorted(
        c for c in v_cols
        if best_x_phase + 10 <= c <= best_x_phase + 314
    )
    clusters = []
    for col in internal_cols:
        if not clusters or col - clusters[-1][-1] > 2:
            clusters.append([col])
        else:
            clusters[-1].append(col)
    allowed_x = {
        best_x_phase + 27 * m + d
        for m in range(1, 12)
        for d in (-1, 0, 1)
    }
    if not clusters:
        return False
    on_lattice = sum(1 for group in clusters if any(c in allowed_x for c in group))
    if on_lattice / len(clusters) < .75:
        return False
    upper_floors = []
    for k in sorted(best_h_hits):
        if k <= 7 and (k + 1) in best_h_hits:
            uy0 = best_y_phase + 27 * k + 3
            uy1 = best_y_phase + 27 * (k + 1) - 2
            if uy1 > uy0 + 6:
                upper_floors.append(float(np.percentile(gray[uy0:uy1, 16:336], 10)))
    if not upper_floors:
        return False
    ref_floor = float(np.median(upper_floors))
    min_band_cols = max(3, (len(best_v_hits) * 3 + 4) // 5)
    min_row_cols = max(2, len(best_v_hits) // 2)
    for k in range(8, 12):
        y0 = best_y_phase + 27 * k + 3
        y1 = best_y_phase + 27 * (k + 1) - 2
        if y1 <= y0 + 6 or y1 > gray.shape[0]:
            return False
        band = gray[y0:y1, 10:342].astype(np.int16)
        if abs(float(np.percentile(band[:, 6:326], 10)) - ref_floor) > 18.0:
            return False
        bve = np.abs(np.diff(band, axis=1))
        surviving = [
            m for m in best_v_hits
            if max(
                float((bve[:, best_x_phase + 27 * m + d - 10] > 18).mean())
                for d in (-1, 0, 1)
            ) >= .55
        ]
        if len(surviving) < min_band_cols or (surviving[-1] - surviving[0]) * 27 < 108:
            return False
        row_hits = np.column_stack([
            np.max(
                bve[:, best_x_phase + 27 * m - 1 - 10:best_x_phase + 27 * m + 2 - 10] > 18,
                axis=1,
            )
            for m in best_v_hits
        ]).sum(axis=1)
        blank_run = 0
        for count in row_hits:
            if count < min_row_cols:
                blank_run += 1
                if blank_run >= 8:
                    return False
            else:
                blank_run = 0
    return True


def _stash_grid_chat_override(frame, panels):
    if (not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3)
            or "inventory" not in panels or bool(panels - {"inventory", "stash"})):
        return False
    if not _panel_hud(frame):
        return False
    from .panels import close_point, stash_title
    if (not close_point(frame, 327, 51) or not close_point(frame, 938, 51)
            or close_point(frame, 475, 120)):
        return False
    if not _stash_grid_explains_chat(frame):
        return False
    from .inventory import selected_tab, vendor_open
    try:
        if vendor_open(frame, panels):
            return False
    except (OSError, RuntimeError, cv2.error):
        return False
    try:
        title = stash_title(frame)
    except (OSError, RuntimeError, cv2.error):
        return False
    if title == "guild_stash":
        return False
    if "stash" in panels or title == "stash":
        return True
    try:
        return bool(selected_tab(frame))
    except (OSError, RuntimeError, cv2.error):
        return False


_PANEL_HEADER_LOCK = threading.Lock()


def _left_ui_panel_open(probe: np.ndarray) -> bool:
    try:
        if _stash_grid_explains_chat(probe):
            return True
    except (ValueError, ArithmeticError, cv2.error):
        return False
    try:
        from .panels import _has_7tab_waypoint_close, close_point
        if (
            close_point(probe, 327, 51)
            or close_point(probe, 475, 105)
            or close_point(probe, 475, 120)
            or close_point(probe, 612, 32)
            or _has_7tab_waypoint_close(probe)
        ):
            return True
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        pass
    try:
        from .vision_score_scene import _close_button, _stash_close, stash_border_only
        s_close = _stash_close(probe)
        if s_close and (stash_border_only(probe, s_close) or _close_button(probe, (929, 23, 953, 54))):
            return True
        if _close_button(probe, (460, 90, 495, 135)):
            return True
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        pass
    try:
        from .vision_io_core import _has_panel_title, detect_world_or_waypoint_ui_bgr
        hsv = cv2.cvtColor(probe, cv2.COLOR_BGR2HSV)
        if (
            _has_panel_title(hsv, 0.18, 0.09)
            or _has_panel_title(hsv, 0.32, 0.11)
            or detect_world_or_waypoint_ui_bgr(probe, hsv)
        ):
            return True
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        pass
    try:
        from ui_header_detector import detect_ui_headers
        with _PANEL_HEADER_LOCK:
            panels = set(detect_ui_headers(probe).visible_panels or ())
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        panels = set()
    if panels - {"inventory"}:
        return True
    if "inventory" in panels:
        try:
            from .inventory import vendor_open
            if vendor_open(probe, panels):
                return True
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            pass
    return False


def mask_chat_only_bgr(img_bgr: np.ndarray, *, copy: bool = True, fail_closed: bool = True) -> tuple[np.ndarray, bool]:
    out = img_bgr.copy() if (copy and isinstance(img_bgr, np.ndarray)) else img_bgr
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
    ):
        return out, False
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return out, False
    y0 = 250 if (h, w) == (576, 960) else max(0, min(h, int(round(h * 250.0 / 576.0))))
    y1 = 408 if (h, w) == (576, 960) else max(y0, min(h, int(round(h * 408.0 / 576.0))))
    x1 = 380 if (h, w) == (576, 960) else max(0, min(w, int(round(w * 380.0 / 960.0))))
    try:
        probe = img_bgr if (h, w) == (576, 960) else cv2.resize(img_bgr, (960, 576), interpolation=cv2.INTER_AREA)
        if not _chat(probe):
            return out, False
        if _left_ui_panel_open(probe):
            return out, False
    except Exception:
        if not fail_closed:
            raise
    out[y0:y1, :x1] = 0
    return out, True


_DEFAULT_CHAT = _chat
_DEFAULT_STASH_GRID_EXPLAINS_CHAT = _stash_grid_explains_chat


def fast_chat_probe_bgr(half_bgr: np.ndarray) -> bool:
    if (
        half_bgr is None
        or not isinstance(half_bgr, np.ndarray)
        or half_bgr.ndim != 3
        or half_bgr.shape[2] != 3
    ):
        return True
    hh, hw = half_bgr.shape[:2]
    if hh < 120 or hw < 120:
        return True
    y0 = max(0, int(hh * 280 / 576))
    y1 = min(hh, int(hh * 476 / 576))
    x0 = max(0, int(hw * 16 / 960))
    x1 = min(hw, int(hw * 348 / 960))
    if y1 - y0 < 24 or x1 - x0 < 24:
        return True
    gray = cv2.cvtColor(half_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges = np.diff(gray.astype(np.int16), axis=0)
    if (edges > 6).mean(axis=1).max() > 0.54 or (edges < -6).mean(axis=1).max() > 0.54:
        return True
    entry_start = max(0, int(hh * 376 / 576) - y0)
    entry = edges[entry_start:]
    tops = np.flatnonzero((entry < -2).mean(axis=1) > 0.50)
    bottoms = (entry > 2).mean(axis=1) > 0.50
    step_lo = max(3, int(round(10 * hh / 576.0)) - 2)
    step_hi = max(step_lo + 2, int(round(37 * hh / 576.0)) + 2)
    return any(bottoms[y + step_lo:y + step_hi].any() for y in tops)


def default_chat_detectors_active() -> bool:
    return _chat is _DEFAULT_CHAT and _stash_grid_explains_chat is _DEFAULT_STASH_GRID_EXPLAINS_CHAT


def _human_screen(bot, frame):
    if _esc_pause_menu(frame):
        raise _End("unsafe_screen", "일시정지 메뉴", "pause_menu")
    try:
        from ui_header_detector import detect_ui_headers
        panels = set(detect_ui_headers(frame).visible_panels or ())
    except Exception:
        return None
    if "inventory" in panels:
        try:
            from .inventory import vendor_open
            if vendor_open(frame, panels):
                panels.add("vendor")
        except Exception:
            pass
    return sorted(panels)


def _check_screen(bot, frame):
    from .vision_io_core import death_banner
    from ui_header_detector import detect_ui_headers
    if _chat(frame):
        raise _End("unsafe_screen", "채팅 입력창")
    if death_banner(frame):
        raise _End("unsafe_screen", "사망 화면")
    if detect_ui_headers(frame).visible_panels or bot.detect_any_ui_panel_open_bgr(frame):
        raise _End("unsafe_screen", "메뉴 또는 패널")
    if not bot.is_active_ingame_hud_bgr(frame):
        raise _End("unsafe_screen", "HUD 미감지")
    if not bot.estimate_hp_mp_ratio_bgr(frame)[0] > .02:
        raise _End("unsafe_screen", "생명력 확인 실패")


_ATLAS_DIALOG_BLOCK_WORDS = (
    "취소", "수락", "거부", "아니오", "아니요",
    "환불", "삭제", "파괴", "재설정", "초기화", "종료", "계속",
)
_PAUSE_FORBIDDEN_WORDS = (
    "파괴", "삭제", "환불", "초기화", "재설정", "종료", "바탕화면", "로그아웃", "캐릭터선택",
    "destroy", "delete", "refund", "respec", "exit", "logout",
)
_PAUSE_SAFE_BUTTON_WORDS = (
    "취소", "아니오", "아니요", "돌아가기", "닫기", "cancel", "no", "back", "close", "resume",
)
_PAUSE_CONFIRM_WORDS = (
    "확인", "예", "수락", "계속", "적용", "ok", "yes", "accept", "confirm", "apply",
)
_ATLAS_TOOLTIP_WORDS = (
    "할당", "미할당", "패시브", "노드", "아틀라스",
    "효과", "확률", "증가", "소환", "기원", "기운", "스킬",
    "경로석", "지도", "등급", "지역", "희귀도", "수량",
    "우두머리", "선도자", "타락", "클릭하여", "포인트",
)
_ATLAS_OCR_LOCK = threading.Lock()
_ATLAS_OCR_READER = None


def _atlas_button_rects(frame, top_y, bottom_y, x0=380, x1=580):
    if frame is None or bottom_y - top_y < 16:
        return ()
    y0 = max(0, top_y)
    bx0 = max(0, int(x0))
    bx1 = min(frame.shape[1], int(x1))
    if bx1 - bx0 < 30:
        return ()
    roi = frame[y0:min(frame.shape[0], bottom_y + 1), bx0:bx1].max(axis=2).astype(np.int16)
    h, w = roi.shape
    rects = []
    for y1 in range(1, h - 13):
        t_on = (roi[y1] - roi[y1 - 1]) > 10
        if t_on.sum() < 24:
            continue
        for y2 in range(y1 + 12, min(h - 1, y1 + 33)):
            both = t_on & ((roi[y2] - roi[y2 + 1]) > 10)
            if both.sum() < 24:
                continue
            both[1:-1] |= both[:-2] & both[2:]
            padded = np.concatenate(([False], both, [False]))
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])
            for c0, c1 in zip(starts, ends):
                span = c1 - c0
                if span < 24 or span > 136:
                    continue
                left_closed = c0 > 1 and (np.abs(roi[y1:y2 + 1, c0] - roi[y1:y2 + 1, c0 - 1]) > 10).mean() >= .7
                right_closed = c1 < w - 1 and (np.abs(roi[y1:y2 + 1, c1 - 1] - roi[y1:y2 + 1, c1]) > 10).mean() >= .7
                if left_closed and right_closed:
                    rect = (bx0 + int(c0), y0 + int(y1), bx0 + int(c1), y0 + int(y2) + 1)
                    if not any(abs(r[0] - rect[0]) <= 8 and abs(r[1] - rect[1]) <= 8 and abs(r[2] - rect[2]) <= 8 for r in rects):
                        rects.append(rect)
    return tuple(sorted(rects, key=lambda r: (r[0], r[1])))


def _has_atlas_button_rect(frame, top_y, bottom_y):
    return bool(_atlas_button_rects(frame, top_y, bottom_y))


def _atlas_box_x_bounds(frame, top_y, bottom_y):
    y0 = max(0, top_y + 2)
    y1 = min(frame.shape[0], bottom_y)
    if y1 <= y0:
        return 408, 552
    band = frame[y0:y1, 360:620].max(axis=2).astype(np.int16)
    col_med = np.median(band, axis=0)
    col_diff = np.abs(np.diff(band, axis=1))
    wall = (col_diff > 15).mean(axis=0) >= .55
    top_row = frame[max(0, top_y):min(frame.shape[0], top_y + 2), 360:620].max(axis=(0, 2))
    bot_row = frame[min(frame.shape[0] - 1, bottom_y):min(frame.shape[0], bottom_y + 2), 360:620].max(axis=(0, 2))
    has_rim = np.median(top_row[80:160]) >= 60 and np.median(bot_row[80:160]) >= 60
    lx = 360
    for i in range(120, 0, -1):
        if col_med[i - 1] >= 65 or wall[i - 1] or (has_rim and top_row[i - 1] < 45 and bot_row[i - 1] < 45):
            lx = 360 + i
            break
    rx = 620
    for i in range(120, band.shape[1] - 1):
        if col_med[i + 1] >= 65 or wall[i] or (has_rim and top_row[i + 1] < 45 and bot_row[i + 1] < 45):
            rx = 360 + i + 1
            break
    if rx - lx < 80:
        return 408, 552
    return lx, rx


def _ocr_box_rows(frame, box, reader=None):
    global _ATLAS_OCR_READER
    if reader is not None:
        return reader.region(frame, box, 4.)
    from .vision_score_scene import Reader
    with _ATLAS_OCR_LOCK:
        if _ATLAS_OCR_READER is None:
            _ATLAS_OCR_READER = Reader()
        return _ATLAS_OCR_READER.region(frame, box, 4.)


def _atlas_box_ocr_text(frame, top_y, bottom_y, cache=None, bounds=None, reader=None):
    key = (top_y, bottom_y)
    if cache is not None and key in cache:
        return cache[key]
    bx0, bx1 = bounds if bounds is not None else _atlas_box_x_bounds(frame, top_y, bottom_y)
    try:
        rows = _ocr_box_rows(frame, (bx0, max(0, top_y - 4), bx1, min(frame.shape[0], bottom_y + 6)), reader)
        result = [r.get("text", "") for r in rows]
    except Exception:
        result = None
    if cache is not None:
        cache[key] = result
    return result


def _has_top_rim(frame, ty):
    band = frame[max(0, ty - 2):ty + 1, 408:552].max(axis=2)
    return band.size > 0 and float(np.median(band, axis=1).max()) >= 60.0


def _is_pure_blank_band(frame, y0, y1, bx0, bx1, skip_rows=()):
    x0 = max(bx0 + 2, 0)
    x1 = min(bx1 - 2, frame.shape[1])
    rows = [y for y in range(max(0, y0), min(frame.shape[0], y1)) if y not in skip_rows]
    if x1 <= x0 or not rows:
        return False
    return int(np.ptp(frame[rows, x0:x1].max(axis=2))) <= 10


def _has_confirm_words(texts):
    joined = " ".join(texts)
    compact = "".join(joined.split())
    return bool(
        re.search(r"(?<![가-힣])예(?![가-힣])", joined)
        or re.search(r"(?<!미)확인", compact)
        or any(w in compact for w in _ATLAS_DIALOG_BLOCK_WORDS)
    )


def _has_tooltip_words(texts):
    compact = "".join(" ".join(texts).split())
    return any(w in compact for w in _ATLAS_TOOLTIP_WORDS)


def _is_atlas_tooltip_box(frame, down, flat, lines, top, bottom, ocr_cache=None, reader=None):
    top_y = 118 + top
    bottom_y = 118 + bottom
    if _has_atlas_button_rect(frame, top_y + 1, bottom_y):
        return False
    bounds = _atlas_box_x_bounds(frame, top_y, bottom_y)
    texts = _atlas_box_ocr_text(frame, top_y, bottom_y, ocr_cache, bounds=bounds, reader=reader)
    if texts is None or _has_confirm_words(texts):
        return False
    if _has_tooltip_words(texts):
        return True
    if not _has_top_rim(frame, top_y):
        ext_bot = min(frame.shape[0], bottom_y + 95)
        if not _has_atlas_button_rect(frame, top_y + 1, ext_bot):
            ext_texts = _atlas_box_ocr_text(frame, top_y, ext_bot, ocr_cache, bounds=bounds, reader=reader)
            if ext_texts is not None and not _has_confirm_words(ext_texts) and _has_tooltip_words(ext_texts):
                return True
        return False
    bx0, bx1 = bounds
    sep_hits = [h for h in lines if 18 <= h - top <= 48 and flat[top + 1:h].mean() >= .65]
    if sep_hits:
        skip = set()
        for h in sep_hits:
            skip.add(118 + h)
            skip.add(118 + h + 1)
        if _is_pure_blank_band(frame, top_y + 1, bottom_y, bx0, bx1, skip):
            return True
    for h in np.flatnonzero(down):
        if 18 <= top - h <= 48 and flat[h + 1:top].mean() >= .65:
            hy = 118 + h
            if (
                _has_top_rim(frame, hy)
                and _is_pure_blank_band(frame, hy + 1, top_y, bx0, bx1)
                and _is_pure_blank_band(frame, top_y + 1, bottom_y, bx0, bx1)
            ):
                return True
    return False


def _has_pause_forbidden_words(texts):
    compact = "".join(" ".join(texts).lower().split())
    return any(w in compact for w in _PAUSE_FORBIDDEN_WORDS)


def _button_ocr_text(frame, rect, reader=None):
    x0, y0, x1, y1 = rect
    try:
        rows = _ocr_box_rows(
            frame,
            (max(0, x0 - 2), max(0, y0 - 2), min(frame.shape[1], x1 + 2), min(frame.shape[0], y1 + 2)),
            reader,
        )
        return "".join("".join(r.get("text", "").lower().split()) for r in rows)
    except Exception:
        return ""


def _safe_dialog_dismiss_point(frame, top_y, ext_bot, reader=None):
    rects = _atlas_button_rects(frame, top_y, ext_bot)
    for rect in rects:
        compact = _button_ocr_text(frame, rect, reader)
        if not compact:
            continue
        if any(w in compact for w in _PAUSE_FORBIDDEN_WORDS) or any(w in compact for w in _PAUSE_CONFIRM_WORDS):
            continue
        if any(w in compact for w in _PAUSE_SAFE_BUTTON_WORDS):
            return (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
    from .vision_score_scene import _close_button
    close_pt = _close_button(frame, (320, max(6, top_y - 16), 650, min(560, top_y + 28)))
    if close_pt is not None:
        return close_pt
    return None


def _six_button_esc_rows(menu):
    edges = np.diff(menu, axis=0)
    # Opposite transitions on textured ground must never add up to a line.
    up = (edges > 12).mean(axis=1) > .65
    down = (edges < -12).mean(axis=1) > .65
    level = np.median(menu, axis=1)
    flat = (level < 100) & ((np.abs(menu - level[:, None]) <= 12).mean(axis=1) >= .7)
    lines = np.flatnonzero(up | down)
    borders = []
    for y in lines:
        if flat[max(0, y-2):y+4].any() and (not borders or y - borders[-1] > 3):
            borders.append(y)
    if len(borders) >= 6 and up.sum() >= 3 and down.sum() >= 3 and flat.mean() >= .35:
        return borders, up, down, flat
    return None, up, down, flat


def _esc_pause_menu(frame):
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return False
    menu = frame[118:322, 408:552].max(axis=2).astype(np.int16)
    return _six_button_esc_rows(menu)[0] is not None


def _esc_resume_point(frame, borders, reader=None):
    rows = [int(y) for y in borders]
    pairs = [(rows[i], rows[i + 1]) for i in range(len(rows) - 1) if rows[i + 1] - rows[i] >= 12]
    if not pairs:
        return None
    resume_words = _PAUSE_SAFE_BUTTON_WORDS + ("계속하기", "게임계속하기", "continue")
    confirm_words = tuple(w for w in _PAUSE_CONFIRM_WORDS if w != "계속")
    for b0, b1 in pairs:
        top_y, bot_y = 118 + b0, 118 + b1
        compact = _button_ocr_text(frame, (410, top_y, 550, bot_y), reader)
        if not compact:
            continue
        if any(w in compact for w in _PAUSE_FORBIDDEN_WORDS):
            continue
        if any(w in compact for w in resume_words):
            return (480, (top_y + bot_y) // 2)
        if any(w in compact for w in confirm_words):
            continue
    return None


def _pause_menu_info(frame, reader=None):
    menu = frame[118:322, 408:552].max(axis=2).astype(np.int16)
    borders, up, down, flat = _six_button_esc_rows(menu)
    if borders is not None:
        return True, _esc_resume_point(frame, borders, reader)
    ocr_cache = {}
    for top in np.flatnonzero(down):
        for bottom in np.flatnonzero(up[top+38:]) + top + 38:
            if flat[top+1:bottom+1].mean() >= .65:
                top_y = 118 + top
                bottom_y = 118 + bottom
                ext_bot = min(frame.shape[0] - 1, bottom_y + 48)
                if not _has_atlas_button_rect(frame, top_y, ext_bot):
                    continue
                bounds = _atlas_box_x_bounds(frame, top_y, bottom_y)
                texts = _atlas_box_ocr_text(frame, top_y, bottom_y, ocr_cache, bounds=bounds, reader=reader)
                if texts and _has_pause_forbidden_words(texts):
                    return True, _safe_dialog_dismiss_point(frame, top_y, ext_bot, reader)
    return False, None


def _pause_menu(frame, reader=None):
    return _pause_menu_info(frame, reader)[0]


def _pause_dismiss_point(frame, reader=None):
    return _pause_menu_info(frame, reader)[1]


def _rearm_count(stable, actions):
    # A held left click can carry over from a UI interaction.
    return 0 if "mouse_left" in actions else stable + 1


def _panel_hud(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    strip = gray[-20:, 307:652]
    visible = strip.max(axis=0) > 0
    if visible.sum() * 2 < strip.shape[1]:
        return False
    strip = strip[:, visible]
    if (np.ptp(strip.mean(axis=1)) < 32 or strip.mean(axis=1).max() < 64
            or (np.ptp(strip, axis=0) >= 40).mean() < .65):
        return False
    return _textured_globe(frame, gray)


def _textured_globe(frame, gray):
    for x, channel in ((0, 2), (835, 0)):
        core = frame[491:547, x+33:x+91].astype(np.int16)
        rim = np.diff(gray[457:, x:x+125].astype(np.int16), axis=1)
        if ((np.abs(rim) > 24).mean() >= .045
                and (core[:, :, channel] - core[:, :, 2-channel] >= 36).mean() >= .05):
            return True
    return False


def _near_label(boxes, cursor):
    if cursor:
        u, v = cursor
        for x, y, w, h in boxes:
            if x-8 <= u*960 <= x+w+8 and y-8 <= v*576 <= y+h+8:
                return [int(i) for i in (x, y, w, h)]


class _FutureUI:
    """One uninterrupted verified capture interval. No training session metadata."""
    def __init__(self, root):
        self.folder = root / "ui_recordings" / uuid.uuid4().hex
        self.before = None
        self.after = 0
        self.left = False
        self.loot_held = False
        self.last_loot_box = None
        self.last_saved_action = None
        self._prev_buttons = set()
        self.count = 0

    def reset_input(self):
        self.left = False
        self.loot_held = False
        self._prev_buttons.clear()

    def sample(self, bot, frame, t, cursor, buttons, ctrl, panels, check):
        self.last_loot_box = None
        self.last_saved_action = None
        prev_buttons = self._prev_buttons
        self._prev_buttons = set(buttons)
        left = "mouse_left" in buttons
        click = left and not self.left
        self.left = left
        self.loot_held = self.loot_held and left
        if not cursor:
            self.before = None
            return 0
        row = dict(t=t, cursor=cursor, buttons=buttons, ctrl=ctrl)
        start = self.count
        if panels:
            self.before = None
            self.after = 0
            frame_rel, jpg_bytes, saved_row = self.save(frame, row, panels, check)
            fresh_click = bool(({b for b in buttons if b in CLICK_BUTTONS}) - prev_buttons)
            if fresh_click and ({"stash", "vendor"} & set(panels)):
                self.last_saved_action = make_action_meta(
                    dataset="ui_recordings",
                    folder=self.folder.name,
                    frame=frame_rel,
                    jpg_bytes=jpg_bytes,
                    manifest_row=saved_row,
                    action_kind="panel_click",
                    context=panels,
                    recording_t=t,
                )
        else:
            prior = self.before
            self.before = (frame, row)
            box = None
            if click:
                detect = bot.detect_ground_loot_label_candidates_bgr
                box = _near_label(detect(frame), cursor)
                if prior and t - prior[1]["t"] <= .3:
                    box = box or _near_label(detect(prior[0]), cursor)
                    if box and not prior[1].get("frame"):
                        self.save(*prior, ["loot_before"], check)
            if box:
                self.loot_held = True
                self.last_loot_box = tuple(box)
                row["label_xywh"] = box
                frame_rel, jpg_bytes, saved_row = self.save(frame, row, ["loot_click"], check)
                self.last_saved_action = make_action_meta(
                    dataset="ui_recordings",
                    folder=self.folder.name,
                    frame=frame_rel,
                    jpg_bytes=jpg_bytes,
                    manifest_row=saved_row,
                    action_kind="loot_click",
                    context=["loot_click"],
                    recording_t=t,
                )
                self.after = t + .35
            elif self.loot_held or t < self.after:
                self.save(frame, row, ["loot_after"], check)
        return self.count - start

    def save(self, frame, row, context, check):
        ok, jpg = cv2.imencode(".jpg", frame)
        if not ok:
            raise _End("encode_failed")
        check()
        (self.folder / "frames").mkdir(parents=True, exist_ok=True)
        row.update(frame=f"frames/{self.count:08d}.jpg", context=context)
        jpg_bytes = jpg.tobytes()
        (self.folder / row["frame"]).write_bytes(jpg_bytes)
        with (self.folder / "manifest.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row) + "\n")
        self.count += 1
        return row["frame"], jpg_bytes, dict(row)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def _last_input_tick():
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return int(info.dwTime)
    except Exception:
        pass
    return None


def _down(code):
    state = ctypes.windll.user32.GetAsyncKeyState
    state.restype = ctypes.c_short
    return bool(state(code) & 0x8000)


_ORIG_DOWN = _down
_ACTIVE_ESC_LATCH = None
_ESC_LATCH_LOCK = threading.Lock()


class PhysicalEscLatch:
    def __init__(self, *, hook=True, on_trigger=None):
        self.event = threading.Event()
        self._stop = threading.Event()
        self._hook = bool(hook)
        self._on_trigger = on_trigger
        self._hook_thread = None
        self._poll_thread = None
        self._thread_id = 0
        self._hook_ready = threading.Event()
        self._lock = threading.Lock()
        self._notified = False

    @property
    def triggered(self):
        return self.event.is_set()

    def trigger(self):
        first = not self.event.is_set()
        self.event.set()
        notify = False
        with self._lock:
            if not self._notified and self._on_trigger is not None:
                self._notified = True
                notify = True
        if notify:
            try:
                self._on_trigger()
            except Exception:
                pass
        return first

    def handle_ll_key(self, n_code, w_param, vk_code, flags):
        if n_code == 0 and w_param in (0x0100, 0x0104) and vk_code == 0x1B and (flags & 0x10) == 0:
            self.event.set()

    def start(self):
        use_os = self._hook and sys.platform == "win32" and _down is _ORIG_DOWN
        if use_os:
            try:
                user32 = ctypes.windll.user32
                user32.GetAsyncKeyState.restype = ctypes.c_short
                user32.GetAsyncKeyState(0x1B)
            except Exception:
                use_os = False
        if use_os:
            self._hook_thread = threading.Thread(target=self._run_hook, daemon=True, name="physical-esc-hook")
            self._hook_thread.start()
            self._hook_ready.wait(timeout=0.25)
        self._poll_thread = threading.Thread(
            target=self._run_poll,
            args=(use_os,),
            daemon=True,
            name="physical-esc-poll",
        )
        self._poll_thread.start()
        return self

    def _run_hook(self):
        import ctypes.wintypes as wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = int(kernel32.GetCurrentThreadId())

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("vkCode", wintypes.DWORD),
                ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        hook_proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        hhook = None

        def _proc(n_code, w_param, l_param):
            if n_code == 0 and l_param:
                try:
                    kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    self.handle_ll_key(int(n_code), int(w_param), int(kb.vkCode), int(kb.flags))
                except Exception:
                    pass
            return user32.CallNextHookEx(hhook, n_code, w_param, l_param)

        cb = hook_proc_type(_proc)
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, hook_proc_type, wintypes.HINSTANCE, wintypes.DWORD]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        try:
            hmod = kernel32.GetModuleHandleW(None)
            hhook = user32.SetWindowsHookExW(13, cb, hmod, 0) or user32.SetWindowsHookExW(13, cb, None, 0)
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            self._hook_ready.set()
            if hhook:
                while not self._stop.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            self._hook_ready.set()
        finally:
            if hhook:
                try:
                    user32.UnhookWindowsHookEx(hhook)
                except Exception:
                    pass

    def _run_poll(self, use_os):
        user32 = ctypes.windll.user32 if use_os else None
        if user32 is not None:
            user32.GetAsyncKeyState.restype = ctypes.c_short
        while not self._stop.wait(0.01):
            try:
                if self.event.is_set():
                    self.trigger()
                    return
                if user32 is not None:
                    if int(user32.GetAsyncKeyState(0x1B)) & 0x8001:
                        self.trigger()
                        return
                elif _down(27):
                    self.trigger()
                    return
            except Exception:
                continue

    def stop(self):
        self._stop.set()
        tid = self._thread_id
        if tid and sys.platform == "win32":
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, 0x0012, 0, 0)
            except Exception:
                pass
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=0.5)
        if self._hook_thread is not None and self._hook_thread.is_alive():
            self._hook_thread.join(timeout=0.5)


def set_active_esc_latch(latch):
    global _ACTIVE_ESC_LATCH
    with _ESC_LATCH_LOCK:
        prev = _ACTIVE_ESC_LATCH
        _ACTIVE_ESC_LATCH = latch
        return prev


def physical_esc_triggered():
    with _ESC_LATCH_LOCK:
        latch = _ACTIVE_ESC_LATCH
    if latch is not None and latch.triggered:
        return True
    try:
        if sys.platform == "win32" and _down is _ORIG_DOWN:
            state = ctypes.windll.user32.GetAsyncKeyState
            state.restype = ctypes.c_short
            hit = bool(int(state(0x1B)) & 0x8001)
            if hit and latch is not None:
                latch.trigger()
            return hit
        return _down(27)
    except Exception:
        return False


def _guard(*, defer_ctrl=False):
    return bool(_down(17))


def _load_bindings():
    from .skill_bar import CONFIG
    config = CONFIG
    if not config.is_file():
        documents = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) == 0:
            config = Path(documents.value).joinpath(*CONFIG.parts[-3:])
    return _bindings(config.read_text(encoding="utf-8-sig", errors="replace"))


def _allowed_key_names(keys):
    return frozenset(
        name for code, name in (keys or {}).items()
        if code not in _VETO_KEY_CODES
        and isinstance(name, str)
        and _ALLOWED_ACTION_RE.fullmatch(name)
    )


def _clean_cursor(cursor):
    if cursor is None or not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return None
    u, v = cursor
    if (isinstance(u, bool) or isinstance(v, bool)
            or not isinstance(u, (int, float)) or not isinstance(v, (int, float))):
        return None
    fu, fv = float(u), float(v)
    if not (math.isfinite(fu) and math.isfinite(fv) and 0.0 <= fu <= 1.0 and 0.0 <= fv <= 1.0):
        return None
    return [fu, fv]


def _capture_monotonic(shot):
    val = shot.get("captureStart") if isinstance(shot, dict) else None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0:
        return float(val)
    return float(time.monotonic())


def _capture_utc_ms(shot):
    val = shot.get("capturedAt") if isinstance(shot, dict) else None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
        return int(round(float(val) * 1000.0))
    return int(round(time.time() * 1000.0))


def _open_activity_recorder(root):
    cls = ActivityRecorder
    if cls is None:
        return None
    try:
        return cls(root)
    except Exception:
        return None


def _supports_active_tick(activity):
    observe_fn = getattr(activity, "observe", None)
    if not callable(observe_fn):
        return False
    try:
        sig = inspect.signature(observe_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    param = sig.parameters.get("active_tick")
    if param is None:
        return False
    return param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _observe_activity(activity, frame, t, kind, actions, cursor, utc_ms, *, active_tick=False):
    if activity is None or kind not in _ACTIVITY_KINDS:
        return 0
    if (not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3)
            or frame.dtype != np.uint8):
        return 0
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        return 0
    clean_actions = sorted(
        a for a in (actions or ())
        if isinstance(a, str) and _ALLOWED_ACTION_RE.fullmatch(a)
    )
    clean_cursor = _clean_cursor(cursor)
    kwargs = {"utc_ms": int(utc_ms)}
    if active_tick and _supports_active_tick(activity):
        kwargs["active_tick"] = True
    before_count = getattr(activity, "count", None)
    has_int_count = type(before_count) is int
    try:
        result = activity.observe(frame, float(t), kind, clean_actions, clean_cursor, **kwargs)
    except Exception:
        return 0
    if has_int_count:
        after_count = getattr(activity, "count", None)
        if type(after_count) is int:
            return max(0, after_count - before_count)
    return 1 if isinstance(result, dict) else 0


def _reset_activity(activity):
    if activity is None:
        return
    try:
        activity.reset()
    except Exception:
        pass


def _close_activity(activity):
    if activity is None:
        return
    try:
        activity.close()
    except Exception:
        pass


def _classify_zone_kind(zone):
    if not isinstance(zone, str):
        return "field"
    low = " ".join(zone.strip().lower().split())
    if not low:
        return "field"
    if "은신처" in low or "hideout" in low:
        return "hideout"
    try:
        from .poe2_quest_goal_matcher import _load_zone_catalog, normalize_ko_text
        entry = _load_zone_catalog().get(normalize_ko_text(zone))
        if isinstance(entry, dict) and "is_town" in entry:
            return "town" if entry["is_town"] is True else "field"
    except Exception:
        pass
    try:
        from ai_direction_guide import is_town_zone
        if is_town_zone(zone):
            return "town"
    except Exception:
        pass
    return "field"


_LOG_SEED_RE = re.compile(r'Generating\s+level\s+(\d+)\s+area\s+"[^"]+"\s+with\s+seed\s+(\d+)', re.IGNORECASE)
_LOG_SCENE_RE = re.compile(r"\[SCENE\]\s*Set Source\s*\[([^\]\r\n]+)\]", re.IGNORECASE)
_LOG_LOGIN_SCENE_RE = re.compile(
    r"^(?:login|title|select|character(?:\s*select(?:ion)?)?|캐릭터\s*선택|로그인)$",
    re.IGNORECASE,
)


class _ZoneContext:
    def __init__(self, game_pid=None, game_created=None):
        self.game_pid = game_pid
        self.game_created = game_created
        self.observed_area = None
        self._log_path = None
        self._stat = None
        self._path_checked_at = -10.0
        self._zone = None
        self._instance = None
        self._area_level = None
        self._seed = None
        self._scene = None
        self._login_screen = False
        self._transition_until = 0.0
        self._initialized = False

    def clear_transition(self):
        self._transition_until = 0.0

    def _read_tail_context(self, path):
        area_level = None
        seed = None
        scene = None
        login_screen = False
        last_game_pos = -1
        last_login_pos = -1
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                offset = max(0, size - 262_144)
                stream.seek(offset)
                raw = stream.read()
            if offset > 0:
                nl = raw.find(b"\n")
                if nl >= 0:
                    raw = raw[nl + 1:]
            lines = raw.decode("utf-8", errors="replace").splitlines()
            self.observed_area = observed_area(lines, self.game_pid, self.game_created)
            for idx, line in enumerate(lines):
                sm = _LOG_SEED_RE.search(line)
                if sm:
                    area_level = int(sm[1])
                    seed = sm[2]
                    last_game_pos = idx
                cm = _LOG_SCENE_RE.search(line)
                if cm:
                    sc = cm[1].strip()
                    scene = sc
                    if _LOG_LOGIN_SCENE_RE.fullmatch(sc):
                        last_login_pos = idx
                    elif sc and sc != "(null)":
                        last_game_pos = idx
            if last_login_pos > last_game_pos:
                login_screen = True
        except OSError:
            pass
        return area_level, seed, scene, login_screen

    def refresh(self, now):
        try:
            from .poe2_quest_goal_matcher import find_poe2_log_path, read_latest_instance_state
        except Exception:
            self.observed_area = None
            self._initialized = True
            return self._zone, self._instance

        if self._log_path is None or not self._log_path.is_file():
            self.observed_area = None
            if now - self._path_checked_at >= 2.0 or not self._initialized:
                self._path_checked_at = now
                try:
                    found = find_poe2_log_path()
                    self._log_path = Path(found) if found is not None else None
                except Exception:
                    self._log_path = None
            if self._log_path is None or not self._log_path.is_file():
                self._stat = None
                self._initialized = True
                return self._zone, self._instance

        try:
            st = self._log_path.stat()
            sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            self.observed_area = None
            self._log_path = None
            self._stat = None
            self._initialized = True
            return self._zone, self._instance

        if self._initialized and sig == self._stat:
            return self._zone, self._instance

        self.observed_area = None
        try:
            zone, area, seed = read_latest_instance_state(self._log_path)
        except Exception:
            self._stat = sig
            self._initialized = True
            return self._zone, self._instance

        area_level, tail_seed, scene, login_screen = self._read_tail_context(self._log_path)
        resolved_seed = seed or tail_seed
        inst = (zone, area, resolved_seed) if any((zone, area, resolved_seed)) else None
        if self._initialized:
            if inst is None:
                self._transition_until = 0.0
            elif self._instance is not None and inst != self._instance:
                self._transition_until = float(now) + 10.0
        self._stat = sig
        self._zone = zone
        self._instance = inst
        self._area_level = area_level
        self._seed = resolved_seed
        self._scene = scene
        self._login_screen = login_screen
        self._initialized = True
        return self._zone, self._instance

    def context(self, now):
        self.refresh(now)
        return {
            "zone": self._zone,
            "seed": self._seed,
            "area_level": self._area_level,
            "scene": self._scene,
            "login_screen": bool(self._login_screen),
        }

    def gameplay_kind(self, now):
        zone, _ = self.refresh(now)
        return _classify_zone_kind(zone)

    def in_verified_transition(self, now):
        _, inst = self.refresh(now)
        if self._login_screen:
            return False
        return bool(inst is not None and float(now) <= self._transition_until)


def _has_unverified_left_panel(frame):
    try:
        from .panels import close_point
        return bool(close_point(frame, 327, 51) or close_point(frame, 475, 120))
    except Exception:
        return True


def _sidecar_kind_for_human_panels(frame, panels):
    panel_set = set(panels or ())
    if panel_set == {"observation"}:
        return "observation"
    if "vendor" in panel_set:
        return "vendor"
    if "stash" in panel_set:
        return "stash"
    if "waypoint" in panel_set:
        return "waypoint"
    if panel_set & _PASSIVE_HEADERS:
        return "passive"
    if panel_set & _SKILL_HEADERS:
        return "skill"
    if "quest" in panel_set:
        return "quest"
    if panel_set & (_MAP_HEADERS | {"atlas"}):
        return "map"
    if "inventory" in panel_set:
        return "inventory"
    return None


def _classify_sidecar_blocked_screen(bot, frame, exc, zone_ctx, capture_t, had_verified_screen):
    if (not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3)
            or frame.dtype != np.uint8):
        return None
    risk = getattr(exc, "risk_code", "") or ""
    if risk in ("chat", "pause_menu", "panel_hud", "panel_cursor", "panel_unverified", "checkpoint_button"):
        return None
    if _chat(frame) or _pause_menu(frame):
        return None
    try:
        from ui_header_detector import detect_ui_headers
        visible = set(detect_ui_headers(frame).visible_panels)
    except Exception:
        return None
    if visible - _SIDECAR_HEADER_WHITELIST:
        return None
    if risk == "death":
        return "death" if not visible else None
    if visible:
        if "waypoint" in visible and visible <= {"waypoint", "world"}:
            return "waypoint"
        if visible <= _PASSIVE_HEADERS:
            return "passive"
        if (visible & _SKILL_HEADERS) and visible <= (_SKILL_HEADERS | {"inventory"}):
            return "skill"
        if visible == {"quest"}:
            return "quest"
        if visible <= _MAP_HEADERS:
            return "map"
        return None
    if risk in ("ui_panel", "hud_missing"):
        try:
            from .panels import waypoint_layout
            if waypoint_layout(frame):
                return "waypoint"
        except Exception:
            pass
    if risk == "hud_missing" and had_verified_screen:
        try:
            panel_open = bool(bot is not None and bot.detect_any_ui_panel_open_bgr(frame))
        except Exception:
            return None
        if not panel_open and zone_ctx.in_verified_transition(capture_t):
            return "transition"
    return None


class _MainIdleFilter:
    def __init__(self, *, timeout=_IDLE_TIMEOUT_SEC):
        self._timeout = float(timeout)
        self._last_active_t = None
        self._paused = False
        self._world_anchor = None
        self._last_cursor = None
        self._cursor_initialized = False
        self._last_hw_tick = None
        self._last_actions = frozenset()

    @property
    def paused(self):
        return self._paused

    def reset(self):
        self._last_active_t = None
        self._paused = False
        self._world_anchor = None
        self._last_cursor = None
        self._cursor_initialized = False
        self._last_hw_tick = None
        self._last_actions = frozenset()

    def poll_hardware_input(self):
        tick = _last_input_tick()
        if tick is None:
            return False
        if self._last_hw_tick is None:
            self._last_hw_tick = tick
            return False
        changed = tick != self._last_hw_tick
        self._last_hw_tick = tick
        return changed

    def _world_vector(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        upper = cv2.resize(gray[96:245, 192:768], (58, 15), interpolation=cv2.INTER_AREA)
        lower = cv2.resize(gray[245:450, 435:768], (34, 20), interpolation=cv2.INTER_AREA)
        return np.concatenate((upper.ravel(), lower.ravel()))

    def _cursor_moved(self, cursor):
        cur = (float(cursor[0]), float(cursor[1])) if cursor is not None else None
        if not self._cursor_initialized:
            self._last_cursor = cur
            self._cursor_initialized = True
            return False
        prev = self._last_cursor
        self._last_cursor = cur
        if cur is None:
            return False
        if prev is None:
            return True
        return cur[0] != prev[0] or cur[1] != prev[1]

    def _world_moved(self, vec):
        if self._world_anchor is None:
            self._world_anchor = vec
            return False
        diff = cv2.absdiff(vec, self._world_anchor)
        return float(diff.mean()) > 2.0 or float((diff > 14).mean()) > 0.035

    def update(
        self,
        t,
        *,
        frame=None,
        cursor=None,
        actions=(),
        edges=(),
        extra_input=False,
        hw_active=False,
        check_world=False,
        force_active=False,
    ):
        now_t = float(t)
        cur_actions = frozenset(actions or ())
        action_edge = cur_actions != self._last_actions
        self._last_actions = cur_actions
        cursor_moved = self._cursor_moved(cursor)
        world_vec = self._world_vector(frame) if (check_world and frame is not None) else None
        world_moved = self._world_moved(world_vec) if world_vec is not None else False
        active = bool(
            force_active
            or cur_actions
            or action_edge
            or edges
            or extra_input
            or hw_active
            or cursor_moved
            or world_moved
        )
        if self._last_active_t is None:
            self._last_active_t = now_t
            self._paused = False
            if world_vec is not None:
                self._world_anchor = world_vec
            return True, False, False
        if active:
            resumed = self._paused
            self._paused = False
            self._last_active_t = now_t
            if world_vec is not None:
                self._world_anchor = world_vec
            return True, False, resumed
        elapsed = max(0.0, now_t - self._last_active_t)
        if elapsed + _IDLE_TIME_EPS >= self._timeout:
            newly_paused = not self._paused
            self._paused = True
            return False, newly_paused, False
        return True, False, False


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
        self._state = dict(
            running=False,
            session=None,
            frames=0,
            ui_frames=0,
            observation_frames=0,
            activity_frames=0,
            activity_ui_frames=0,
            events=0,
            recorded_seconds=0.0,
            active_seconds=0.0,
            reason="",
        )

    def status(self):
        with self._lock:
            return self._state.copy()

    def _publish(self, stage, reason="", error="", running=False, risk_code=""):
        self._state["risk_code"] = risk_code
        message = _MESSAGES.get(reason, _MESSAGES.get(stage, "게임 창과 화면 캡처 권한을 확인하고 다시 시작하세요."))
        if stage == "paused" and running:
            hint = {
                "focus_lost": "원래 게임 창으로 돌아오세요.",
                "menu_or_edit": "메뉴와 채팅을 닫으세요.",
                "frame_timeout": "화면 수신 지연. 게임 창을 복원하세요.",
                "unsafe_screen": "채팅과 메뉴를 닫고 로딩 완료를 기다리세요.",
                "rearming": "게임 화면 전환 확인 중",
                "idle": "60초 동안 이동이나 입력이 없어 일시 정지했습니다. 조작하면 바로 재개됩니다.",
            }.get(reason, "게임 화면 확인 중")
            message = "녹화 대기 " + hint
        elif running and stage == "waiting":
            message = "재개 대기 POE2 창을 활성화하세요."
        elif running:
            message = "녹화 중" if stage == "recording" else "게임 화면 연결 중"
        if self._state.get("observation_frames"):
            message += f" 화면만 {self._state['observation_frames']}장"
        if error:
            message += f" ({error})"
        self._state.update(stage=stage, reason=reason, error=error, running=running, message=message)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / "recorder_status.json"
            data = {k: self._state[k] for k in ("stage", "reason", "error", "running", "frames", "events", "message")}
            data["ui_frames"] = self._state.get("ui_frames", 0)
            data["risk_code"] = risk_code
            data["observation_frames"] = self._state.get("observation_frames", 0)
            data["activity_frames"] = self._state.get("activity_frames", 0)
            data["activity_ui_frames"] = self._state.get("activity_ui_frames", 0)
            data["recorded_seconds"] = self._state.get("recorded_seconds", 0.0)
            data["active_seconds"] = self._state.get("active_seconds", 0.0)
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
            self._state.update(
                session=None,
                last_frame_t=None,
                frames=0,
                ui_frames=0,
                observation_frames=0,
                activity_frames=0,
                activity_ui_frames=0,
                events=0,
                recorded_seconds=0.0,
                active_seconds=0.0,
                recording_folders=(),
            )
            stage = "imports"
            try:
                from . import controller
                from . import vision_io_core as bot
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

            self._ctrl_seen = False

            def check():
                if self._stop.is_set():
                    raise _End("stopped")
                _verify(target)
                if _flags(paths) != baseline:
                    raise _End("stop_flag")
                if not foreground():
                    raise _End("focus_lost")
                if _guard(defer_ctrl=True) is True:
                    self._ctrl_seen = True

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
                    # Crop the native client before the only resize to preserve HUD edges.
                    source = GameFrames(foreground, next_id, True)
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

            self._record(read_frame, target[0], bot, keys, check, lost, game_pid=target[1], game_created=target[2])
        finally:
            if source is not None:
                source.close()

    def _record(self, read_frame, hwnd, bot, keys, check, lost, *, game_pid=None, game_created=None):
        def field_check():
            check()

        self._ctrl_seen = False
        ui = _FutureUI(self.root)
        observations = _FutureUI(self.root)
        evidence = EconomyEvidenceCollector(self.root)
        activity = _open_activity_recorder(self.root)
        zone_ctx = _ZoneContext(game_pid, game_created)
        idle_filter = _MainIdleFilter()
        allowed_actions = _allowed_key_names(keys)
        had_verified_screen = False
        folder = None
        previous = set()
        after = None
        stable = 0
        segment_has_frame = False
        index = self._state["frames"]
        elapsed = self._state.get("recorded_seconds", 0.0)
        active_elapsed = float(self._state.get("active_seconds", 0.0))
        recording_folders = self._state.get("recording_folders", ())
        segment = len(recording_folders)
        clock = RecordingClock()
        active_clock = RecordingClock()
        active_segment = 0
        sidecar_ui_active = False
        paused = ""
        due = time.monotonic()
        last_raw_capture_t = None
        last_wall_mono = None
        last_frame_mono_t = None

        def mark_active(now_t):
            active_clock.append(active_segment, float(now_t))
            return active_elapsed + active_clock.seconds

        def break_active():
            nonlocal active_segment
            if active_clock.previous is not None:
                active_segment += 1

        def next_frame_t(shot):
            nonlocal last_raw_capture_t, last_wall_mono, last_frame_mono_t
            raw_t = _capture_monotonic(shot)
            now_mono = float(time.monotonic())
            if (last_raw_capture_t is not None and raw_t == last_raw_capture_t
                    and last_wall_mono is not None and now_mono > last_wall_mono):
                frame_t = last_frame_mono_t + (now_mono - last_wall_mono)
            else:
                frame_t = raw_t
            last_raw_capture_t = raw_t
            last_wall_mono = now_mono
            last_frame_mono_t = frame_t
            return frame_t

        def enter_idle_pause():
            nonlocal segment, segment_has_frame, ui, paused, stable, sidecar_ui_active
            if folder is not None and segment_has_frame:
                segment += 1
                segment_has_frame = False
            previous.clear()
            ui = _FutureUI(self.root)
            evidence.reset_continuity()
            _reset_activity(activity)
            sidecar_ui_active = False
            break_active()
            paused = ""
            stable = 0
            with self._lock:
                self._publish("paused", "idle", running=True)

        try:
            while True:
                verified_frame = None
                verified_cursor = None
                verified_t = None
                verified_utc_ms = None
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
                    frame, cursor = _crop(shot, image, rect, native=True)
                    verified_frame = frame
                    verified_cursor = cursor
                    verified_t = next_frame_t(shot)
                    verified_utc_ms = _capture_utc_ms(shot)
                    self._stage = "screen"
                    log_ctx = zone_ctx.context(verified_t)
                    if log_ctx.get("login_screen"):
                        raise _End("unsafe_screen", "로그인 또는 캐릭터 선택 화면", "login_screen")
                    observed_panels = _human_screen(bot, frame)
                    panels = observed_panels or []
                    check()
                    actions = {name for code, name in keys.items() if code != 27 and _down(code)}
                    if paused:
                        ui.reset_input()
                        paused = ""
                    t = verified_t
                    edges = [dict(segment=segment, t=t, action=name, event="down" if name in actions else "up",
                                  cursor=cursor) for name in sorted(previous ^ actions)]
                    field_check()
                    hw_active = idle_filter.poll_hardware_input()
                    extra_input = any(k in actions for k in ("ctrl", "shift", "alt", "tab"))
                    keep_active, newly_idle_paused, resumed_from_idle = idle_filter.update(
                        t,
                        frame=verified_frame,
                        cursor=verified_cursor,
                        actions=actions,
                        edges=edges,
                        extra_input=extra_input,
                        hw_active=hw_active,
                        check_world=(not panels),
                    )
                    if not keep_active:
                        if newly_idle_paused:
                            enter_idle_pause()
                        self._ctrl_seen = False
                        previous = actions
                        due = max(due + 1/14, time.monotonic())
                        continue
                    sidecar_ui_active = False
                    zone_kind = zone_ctx.gameplay_kind(verified_t)
                    is_death = None
                    if panels:
                        activity_kind = _sidecar_kind_for_human_panels(verified_frame, panels) or zone_kind
                    else:
                        try:
                            from .vision_io_core import death_banner
                            is_death = bool(death_banner(verified_frame))
                        except Exception:
                            pass
                        activity_kind = "death" if is_death else zone_kind
                    zone_ctx.clear_transition()
                    activity_actions = sorted(a for a in actions if a in allowed_actions)
                    activity_saved = _observe_activity(
                        activity,
                        verified_frame,
                        verified_t,
                        activity_kind,
                        activity_actions,
                        verified_cursor,
                        verified_utc_ms,
                        active_tick=hw_active,
                    )
                    ui_added = 0
                    obs_added = 0
                    if panels == ["observation"]:
                        observations.save(frame, {}, "observation", field_check)
                        obs_added = 1
                    elif panels:
                        buttons = sorted(a for a in actions if a in _MOUSE_ACTION_NAMES)
                        ctrl_held = "ctrl" in actions
                        ui_added = ui.sample(
                            bot,
                            frame,
                            t,
                            cursor,
                            buttons,
                            ctrl_held,
                            panels,
                            field_check,
                        )
                        evidence.observe_panel(frame, t, panels, action_meta=ui.last_saved_action)
                    elif bot is not None:
                        ui_added = ui.sample(
                            bot,
                            frame,
                            t,
                            cursor,
                            sorted(a for a in actions if a in _MOUSE_ACTION_NAMES),
                            "ctrl" in actions,
                            [],
                            field_check,
                        )
                        if ui.last_loot_box is not None:
                            evidence.observe_loot(frame, t, ui.last_loot_box, action_meta=ui.last_saved_action)
                    if activity_saved > 0 or ui_added > 0 or obs_added > 0:
                        with self._lock:
                            if activity_saved > 0:
                                self._state["activity_frames"] = self._state.get("activity_frames", 0) + activity_saved
                                if panels and activity_kind in _SIDECAR_UI_ACTIVITY_KINDS:
                                    self._state["activity_ui_frames"] = self._state.get("activity_ui_frames", 0) + activity_saved
                            if ui_added > 0:
                                self._state["ui_frames"] = self._state.get("ui_frames", 0) + ui_added
                            if obs_added > 0:
                                self._state["observation_frames"] = self._state.get("observation_frames", 0) + obs_added
                    had_verified_screen = True
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        raise _End("encode_failed")
                    field_check()
                    jpg_bytes = jpg.tobytes()
                except _End as exc:
                    cause = str(exc)
                    sidecar_observed = False
                    sidecar_idle_paused = False
                    sidecar_kind = None
                    sidecar_saved = 0
                    if (cause == "unsafe_screen"
                            and getattr(exc, "risk_code", "") not in ("login_screen", "pause_menu")
                            and not zone_ctx.context(verified_t or time.monotonic()).get("login_screen")
                            and verified_frame is not None and not self._ctrl_seen):
                        try:
                            field_check()
                            sidecar_kind = _classify_sidecar_blocked_screen(
                                bot, verified_frame, exc, zone_ctx, verified_t, had_verified_screen
                            )
                            if sidecar_kind is not None:
                                if sidecar_kind == "transition":
                                    sidecar_actions = []
                                    sidecar_hw_active = False
                                    keep_sidecar, newly_idle_paused, _ = idle_filter.update(
                                        verified_t,
                                        frame=verified_frame,
                                        cursor=verified_cursor,
                                        check_world=False,
                                        force_active=True,
                                    )
                                else:
                                    sidecar_actions = sorted(
                                        name for code, name in keys.items()
                                        if code in _MOUSE_ACTION_CODES
                                        and name in _MOUSE_ACTION_NAMES
                                        and _down(code)
                                    )
                                    field_check()
                                    sidecar_hw_active = idle_filter.poll_hardware_input()
                                    keep_sidecar, newly_idle_paused, _ = idle_filter.update(
                                        verified_t,
                                        frame=verified_frame,
                                        cursor=verified_cursor,
                                        actions=sidecar_actions,
                                        hw_active=sidecar_hw_active,
                                        check_world=False,
                                    )
                                if keep_sidecar:
                                    sidecar_saved = _observe_activity(
                                        activity,
                                        verified_frame,
                                        verified_t,
                                        sidecar_kind,
                                        sidecar_actions,
                                        verified_cursor,
                                        verified_utc_ms,
                                        active_tick=sidecar_hw_active,
                                    )
                                    sidecar_observed = True
                                    if sidecar_kind != "transition":
                                        had_verified_screen = True
                                else:
                                    sidecar_idle_paused = True
                                    if newly_idle_paused:
                                        enter_idle_pause()
                        except _End:
                            sidecar_observed = False
                            sidecar_idle_paused = False
                            sidecar_kind = None
                            sidecar_saved = 0
                    self._ctrl_seen = False
                    if sidecar_idle_paused:
                        sidecar_ui_active = False
                        lost.clear()
                        after = time.monotonic()
                        self._stop.wait(.1)
                        due = time.monotonic()
                        continue
                    ui = _FutureUI(self.root)
                    evidence.reset_continuity()
                    if (sidecar_observed
                            and sidecar_kind in _SIDECAR_UI_ACTIVITY_KINDS
                            and (sidecar_saved > 0 or sidecar_ui_active)):
                        if sidecar_saved > 0:
                            sidecar_ui_active = True
                        if folder is not None and segment_has_frame:
                            segment += 1
                            segment_has_frame = False
                        previous.clear()
                        paused, stable = "panel", 0
                        active_sec = mark_active(verified_t) if sidecar_saved > 0 else None
                        with self._lock:
                            if sidecar_saved > 0:
                                self._state["activity_frames"] = self._state.get("activity_frames", 0) + sidecar_saved
                                self._state["activity_ui_frames"] = self._state.get("activity_ui_frames", 0) + sidecar_saved
                                self._state["active_seconds"] = active_sec
                            if (sidecar_saved > 0 or self._state["stage"] != "recording"
                                    or self._state.get("reason")):
                                self._publish("recording", running=True)
                        lost.clear()
                        after = time.monotonic()
                        self._stop.wait(.1)
                        due = time.monotonic()
                        continue
                    sidecar_ui_active = False
                    break_active()
                    if sidecar_saved > 0:
                        with self._lock:
                            self._state["activity_frames"] = self._state.get("activity_frames", 0) + sidecar_saved
                    if not sidecar_observed:
                        idle_filter.reset()
                        _reset_activity(activity)
                        zone_ctx.clear_transition()
                        had_verified_screen = False
                    if cause == "geometry":
                        cause = "frame_timeout"
                    if cause not in ("focus_lost", "unsafe_screen", "menu_or_edit", "frame_timeout"):
                        raise
                    previous.clear()
                    if folder is not None and segment_has_frame:
                        segment += 1
                        segment_has_frame = False
                    stable = 0
                    if paused != cause or self._state.get("error", "") != exc.detail:
                        paused = cause
                        with self._lock:
                            self._publish("paused", cause, error=exc.detail, running=True,
                                          risk_code=exc.risk_code)
                    lost.clear()
                    after = time.monotonic()
                    self._stop.wait(.1)
                    due = time.monotonic()
                    continue

                self._stage = "save"
                if folder is None:
                    folder = self.root / "sessions" / uuid.uuid4().hex
                    (folder / "frames").mkdir(parents=True)
                    try:
                        (folder / ".recording_active").write_bytes(b"1")
                    except OSError:
                        pass
                    recording_folders += (folder.name,)
                path = f"frames/frame_{index:08d}.jpg"
                (folder / path).write_bytes(jpg_bytes)
                row = dict(segment=segment, frame=path, t=t, actions=sorted(actions), cursor=cursor, kind=activity_kind)
                if not segment_has_frame:
                    segment_started = t
                row["capture_context"] = frame_context(folder.name, row, shot, jpg_bytes, observed_panels,
                                                       is_death, segment_started, zone_ctx.observed_area)
                if panels:
                    row["panels"] = list(panels)
                for key_name in ("zone", "seed", "area_level", "scene"):
                    val = log_ctx.get(key_name)
                    if val is not None:
                        row[key_name] = val
                row["evasion"] = None
                with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
                    for edge in edges:
                        stream.write(json.dumps(edge)+"\n")
                with (folder / "manifest.jsonl").open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                clock.append(segment, t)
                active_sec = mark_active(t)
                previous = actions
                segment_has_frame = True
                index += 1
                self._ctrl_seen = False
                with self._lock:
                    self._state.update(session=folder.name, reason="", frames=index,
                                       recorded_seconds=elapsed + clock.seconds,
                                       active_seconds=active_sec,
                                       last_frame_t=t,
                                       recording_folders=recording_folders,
                                       events=self._state["events"] + len(edges))
                    if (resumed_from_idle or paused or self._state["stage"] != "recording"
                            or self._state.get("reason") or index % 14 == 0):
                        self._publish("recording", running=True)
                due = max(due + 1/14, time.monotonic())
                paused = ""
        finally:
            if folder is not None:
                try:
                    (folder / ".recording_active").unlink(missing_ok=True)
                except OSError:
                    pass
            _close_activity(activity)
            evidence.close()
