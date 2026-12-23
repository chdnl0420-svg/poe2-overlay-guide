"""POE2 몬스터·공격위치·예상착탄 실시간 디버그 오버레이 (PySide6 투명·클릭 완전 통과).

- `MonsterDebugOverlay`: POE2 창 물리 영역 위에 1:1 정렬되어 순수 사각형 박스(7색)와 조준 십자선만 표시.
- `ModeLegendWindow`: `MODE: MOVE / COMBAT` + 7색 범례/카운트 배지를 POE2 창 바깥 별도 항상 위 창으로 분리 표시 (드래그 이동 가능).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import datetime
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from .state import ROOT as BASE_DIR
DEBUG_BOXES_FILE = BASE_DIR / "reflex_debug_boxes.json"
NAV_DEBUG_VIEW_FILE = BASE_DIR / "reflex_nav_debug_view.jpg"
OVERLAY_HEARTBEAT_FILE = BASE_DIR / "overlay_heartbeat.json"
DEBUG_OVERLAY_VISIBLE_FILE = BASE_DIR / "debug_overlay_visible.json"
STOP_OVERLAY_FLAG = BASE_DIR / "debug_overlay_stop.flag"
WORKER_FILE = BASE_DIR / "worker.json"
VISION_SESSION_STATUS_FILE = BASE_DIR / "vision_session_status.json"
BOT_STATUS_FILE = BASE_DIR / "reflex_bot_status.json"
STREAM_STATUS_FILE = BASE_DIR / "continuous_stream_status.json"
RECORDING_INTENT_FILE = BASE_DIR / "resume_recording.json"
STOP_FLAG_NAMES = (
    "debug_overlay_stop.flag",
    "reflex_stop.flag",
    "continuous_stream_stop.flag",
    "reflex_pause.flag",
)
POE2_WINDOW_TITLE = "Path of Exile 2"
POE2_PROCESS_NAMES = frozenset({"pathofexile_kg.exe", "pathofexile.exe", "pathofexilesteam.exe"})
STALE_MAX_AGE_SEC = 1.5
ACTIVE_STATUS_MAX_AGE_SEC = 2.5
VISION_STATUS_MAX_AGE_SEC = 6.0
WORKER_HEALTH_MAX_AGE_SEC = 5.0
VK_F10 = 0x79
ACTIVITY_LABELS: Dict[str, str] = {
    "practice": "● 앱 컴퓨터 제어 중 (AI 연습)  ·  Esc 즉시 중지",
    "regular": "● 앱 컴퓨터 제어 중 (AI 플레이)  ·  Esc 즉시 중지",
    "vision": "● 앱 컴퓨터 제어 중 (AI)  ·  Esc 즉시 중지",
    "local": "● 앱 컴퓨터 제어 중 (로컬 자동)  ·  Esc 즉시 중지",
}
PATTERN_NAMES = {"windup":"학습된 공격 동작", "surrounded": "근접 포위 탈출", "cone": "부채꼴 공격", "line": "직선 공격", "circle": "원형 장판", "expanding": "확장 장판",
                 "poison": "독 구름", "ground": "바닥 장판", "projectile": "투사체", "charge": "돌진"}


def read_debug_overlay_visible(visible_file: Path = DEBUG_OVERLAY_VISIBLE_FILE) -> bool:
    """디버그 오버레이 화면 표시 여부(기본값 True)를 읽습니다."""
    try:
        if not visible_file.is_file():
            return True
        raw = json.loads(visible_file.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict) and "visible" in raw:
            return bool(raw["visible"])
    except Exception:
        pass
    return True


def write_debug_overlay_visible(
    visible: bool,
    visible_file: Path = DEBUG_OVERLAY_VISIBLE_FILE,
    now: Optional[float] = None,
) -> bool:
    """디버그 오버레이 표시 여부를 원자적으로 기록합니다 (하트비트·자동 사냥은 중단하지 않음)."""
    cur_ts = time.time() if now is None else float(now)
    payload = {"visible": bool(visible), "updatedAt": cur_ts}
    tmp = visible_file.with_suffix(".tmp.json")
    try:
        visible_file.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, visible_file)
    except Exception:
        pass
    return bool(visible)


def toggle_debug_overlay_visible(
    visible_file: Path = DEBUG_OVERLAY_VISIBLE_FILE,
    debounce_sec: float = 0.0,
    now: Optional[float] = None,
) -> bool:
    """디버그 오버레이 표시 상태를 반전(ON <-> OFF)하여 저장하고 새 상태를 반환합니다."""
    cur_ts = time.time() if now is None else float(now)
    cur_vis = True
    prev_ts = 0.0
    try:
        if visible_file.is_file():
            raw = json.loads(visible_file.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                cur_vis = bool(raw.get("visible", True))
                prev_ts = float(raw.get("updatedAt", 0.0) or 0.0)
    except Exception:
        pass
    if debounce_sec > 0.0 and 0.0 <= (cur_ts - prev_ts) < float(debounce_sec):
        return cur_vis
    return write_debug_overlay_visible(not cur_vis, visible_file=visible_file, now=cur_ts)


class F10TogglePoller:
    """키보드 후킹 없이 GetAsyncKeyState(VK_F10) 엣지 감지로 디버그 화면 표시 ON/OFF를 감지합니다."""

    def __init__(self, key_state_fn: Optional[Callable[[int], int]] = None, vk_code: int = VK_F10) -> None:
        self._vk = int(vk_code)
        if key_state_fn is not None:
            self._key_state_fn: Optional[Callable[[int], int]] = key_state_fn
        elif sys.platform == "win32":
            self._key_state_fn = ctypes.windll.user32.GetAsyncKeyState
        else:
            self._key_state_fn = None
        self._prev_down = self._is_down()

    def _is_down(self) -> bool:
        if self._key_state_fn is None:
            return False
        try:
            return bool(int(self._key_state_fn(self._vk)) & 0x8000)
        except Exception:
            return False

    def poll_pressed(self) -> bool:
        down = self._is_down()
        pressed = down and not self._prev_down
        self._prev_down = down
        return pressed


def write_overlay_heartbeat(
    running: bool = True,
    heartbeat_file: Optional[Path] = None,
    capture_excluded: bool = False,
) -> None:
    """로컬 봇 일괄 인터록용 오버레이 생존 하트비트를 원자적으로 기록합니다."""
    target_file = OVERLAY_HEARTBEAT_FILE if heartbeat_file is None else heartbeat_file
    payload = {"running": bool(running), "pid": os.getpid(), "ts": time.time(), "captureExcluded": capture_excluded}
    tmp = target_file.with_suffix(".tmp.json")
    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target_file)
    except Exception:
        pass

TYPE_STYLES: Dict[str, Tuple[str, str, QtCore.Qt.PenStyle]] = {
    "hp_bar": ("#FF3B30", "HP", QtCore.Qt.PenStyle.SolidLine),
    "motion": ("#FFD60A", "MOV", QtCore.Qt.PenStyle.SolidLine),
    "aoe": ("#BF5AF2", "AOE", QtCore.Qt.PenStyle.DashLine),
    "proj": ("#FF9F0A", "PROJ", QtCore.Qt.PenStyle.SolidLine),
    "predicted": ("#32ADE6", "PRED", QtCore.Qt.PenStyle.DashLine),
    "my_atk": ("#A8FF60", "MY_ATK", QtCore.Qt.PenStyle.DashLine),
    "activeAim": ("#30D158", "AIM", QtCore.Qt.PenStyle.SolidLine),
}


def is_payload_stale(ts: Any, now: Optional[float] = None, max_age_sec: float = STALE_MAX_AGE_SEC) -> bool:
    """상태 타임스탬프가 max_age_sec 이상 오래됐으면 True 반환."""
    try:
        t = float(ts)
    except Exception:
        return True
    cur = time.time() if now is None else float(now)
    return not -0.1 <= cur - t <= max_age_sec


def _worker_pid_alive(worker_file: Optional[Path] = None) -> bool:
    wf = WORKER_FILE if worker_file is None else worker_file
    try:
        st = json.loads(wf.read_text(encoding="utf-8"))
        pid = int(st.get("pid") or 0) if isinstance(st, dict) else 0
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        import psutil
        return bool(psutil.pid_exists(pid))
    except Exception:
        return False


def query_worker_status(worker_file: Path = WORKER_FILE, timeout: float = 0.9) -> Dict[str, Any]:
    """antigravity-computer-use 워커 status를 가볍게 조회합니다."""
    try:
        st = json.loads(worker_file.read_text(encoding="utf-8"))
    except Exception:
        return {"ok": False, "error": "NO_WORKER"}
    if not isinstance(st, dict) or not st.get("port") or not st.get("token"):
        return {"ok": False, "error": "NO_WORKER"}
    body = json.dumps({"action": "status", "params": {}}).encode("utf-8")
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
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": "HTTP_ERROR", "message": str(exc)}


def should_overlay_quit(
    status_resp: Optional[Dict[str, Any]],
    error_streak: int = 0,
    stop_flag: Path = STOP_OVERLAY_FLAG,
    worker_alive: Optional[bool] = None,
) -> Tuple[bool, int]:
    """종료 플래그 또는 워커 emergencyStopped / 미응답 감지 시 True 반환."""
    if stop_flag.exists():
        return True, error_streak
    limit = 12 if (_worker_pid_alive() if worker_alive is None else bool(worker_alive)) else 2
    if not isinstance(status_resp, dict):
        next_streak = error_streak + 1
        return next_streak >= limit, next_streak
    err = str(status_resp.get("error") or "")
    if err == "EMERGENCY_STOPPED" or bool(status_resp.get("emergencyStopped")):
        return True, 0
    if err == "NO_WORKER":
        return True, error_streak + 1
    if err == "HTTP_ERROR":
        next_streak = error_streak + 1
        return next_streak >= limit, next_streak
    if status_resp.get("ok"):
        return False, 0
    return False, error_streak


def virtual_to_local_xy(
    vx: float,
    vy: float,
    win_rect_phys: Tuple[int, int, int, int],
    widget_size: Tuple[int, int],
) -> Tuple[float, float]:
    """가상 화면 물리 좌표(px)를 POE2 창 상대 비율로 오버레이 위젯 내부 좌표로 1:1 변환 (DPI 무관 오차 0px)."""
    poe_x, poe_y, poe_w, poe_h = win_rect_phys
    w_w, w_h = widget_size
    rx = (float(vx) - float(poe_x)) / float(max(1, poe_w))
    ry = (float(vy) - float(poe_y)) / float(max(1, poe_h))
    return rx * float(max(1, w_w)), ry * float(max(1, w_h))


def virtual_size_to_local_wh(
    bw: float,
    bh: float,
    win_rect_phys: Tuple[int, int, int, int],
    widget_size: Tuple[int, int],
) -> Tuple[float, float]:
    """가상 화면 물리 크기(bw, bh)를 오버레이 위젯 내부 논리 크기로 비율 변환."""
    _, _, poe_w, poe_h = win_rect_phys
    w_w, w_h = widget_size
    return (float(bw) / float(max(1, poe_w))) * float(max(1, w_w)), (float(bh) / float(max(1, poe_h))) * float(max(1, w_h))


INACTIVE_BOX_STATES = frozenset({"LOST", "DYING_SUSPECT", "DEAD_CONFIRMED"})

STATE_VISUALS: Dict[str, Tuple[str, str, QtCore.Qt.PenStyle, float, int, bool]] = {
    "DISCOVERED": ("#FFE066", "DISC", QtCore.Qt.PenStyle.DotLine, 1.8, 210, False),
    "CANDIDATE": ("#FFE066", "CAND", QtCore.Qt.PenStyle.DotLine, 1.8, 220, False),
    "ALIVE_CONFIRMED": ("#FF9500", "ALIVE", QtCore.Qt.PenStyle.SolidLine, 2.0, 255, True),
    "ENGAGED": ("#30D158", "ENGAGED", QtCore.Qt.PenStyle.SolidLine, 2.4, 255, True),
    "OCCLUDED": ("#FF9F0A", "OCCL", QtCore.Qt.PenStyle.DashLine, 2.0, 235, False),
    "FROZEN": ("#64D2FF", "FROZEN", QtCore.Qt.PenStyle.DashLine, 2.0, 240, True),
    "DYING_SUSPECT": ("#8E8E93", "DYING", QtCore.Qt.PenStyle.DotLine, 1.2, 120, False),
    "LOST": ("#8E8E93", "LOST", QtCore.Qt.PenStyle.DotLine, 1.2, 110, False),
    "DEAD_CONFIRMED": ("#636366", "DEAD", QtCore.Qt.PenStyle.DotLine, 1.1, 95, False),
}


def _box_source_tag(box: Dict[str, Any]) -> str:
    if box.get("promoted") or str(box.get("sourceLabel") or "").lower() == "promoted":
        return "promoted"
    explicit = str(box.get("sourceLabel") or "").strip()
    if explicit:
        return explicit
    kind = str(box.get("kind") or "hp_bar")
    if "bossTitle" in box or kind == "boss_hold" or box.get("largeBody"):
        return "boss"
    if kind in ("hp_bar", "ai_mob"):
        return "hp"
    if kind == "motion":
        return "mot"
    return kind


def _resolve_box_visual(box: Dict[str, Any]) -> Dict[str, Any]:
    """6단계 디버그 상태(후보·확정·가림/동결·사망추정/소실·공격허용 강조) 스타일과 라벨을 계산합니다."""
    kind = str(box.get("kind") or "hp_bar")
    if kind == "ai_mob":
        base_hex, base_tag, base_pen = ("#FF3B30", "AI_MOB", QtCore.Qt.PenStyle.DashDotLine)
    else:
        base_hex, base_tag, base_pen = TYPE_STYLES.get(kind, TYPE_STYLES["hp_bar"])

    raw_state = str(box.get("state") or "").strip().upper()
    has_meta = bool(
        raw_state
        or box.get("trackId") is not None
        or box.get("confidence") is not None
        or box.get("sourceLabel") is not None
        or box.get("promoted") is not None
        or "attackAllowed" in box
    )
    if raw_state in STATE_VISUALS:
        st_hex, st_tag, pen_style, pen_w, alpha, def_atk = STATE_VISUALS[raw_state]
        if raw_state in ("ALIVE_CONFIRMED", "ENGAGED"):
            if box.get("promoted") or str(box.get("sourceLabel") or "").lower() == "promoted":
                color_hex = "#FF9500"
            elif kind in TYPE_STYLES and raw_state == "ALIVE_CONFIRMED":
                color_hex = base_hex
            else:
                color_hex = st_hex
        else:
            color_hex = st_hex
        attack_allowed = bool(box.get("attackAllowed", def_atk))
        engaged = bool(raw_state == "ENGAGED" or box.get("isTarget"))
        short_state = st_tag
    else:
        color_hex = base_hex
        pen_style = base_pen
        pen_w = 2.0
        alpha = 255
        if box.get("frozen"):
            color_hex = "#64D2FF"
            pen_style = QtCore.Qt.PenStyle.DashLine
        attack_allowed = bool(box.get("attackAllowed", not bool(box.get("misses"))))
        engaged = bool(box.get("isTarget"))
        short_state = "FROZEN" if box.get("frozen") else ("NO_ATK" if not attack_allowed else "ALIVE")

    color = QtGui.QColor(color_hex)
    color.setAlpha(alpha)

    if has_meta:
        tid = box.get("trackId")
        tid_str = f"#{tid}" if tid is not None else "#?"
        src = _box_source_tag(box)
        conf_val = box.get("confidence")
        try:
            conf_str = f"{float(conf_val):.2f}" if conf_val is not None else "--"
        except Exception:
            conf_str = "--"
        state_badge = short_state
        if not attack_allowed and raw_state not in ("DISCOVERED", "CANDIDATE", "DYING_SUSPECT", "LOST", "DEAD_CONFIRMED"):
            state_badge = f"{short_state}:NO_ATK"
        label = f"{tid_str} | {src} | {conf_str} | {state_badge}"
    else:
        label = base_tag

    return {
        "color": color,
        "penStyle": pen_style,
        "penWidth": pen_w,
        "label": label,
        "attackAllowed": attack_allowed,
        "engaged": engaged,
        "inactive": raw_state in INACTIVE_BOX_STATES,
    }


def _format_rmb_badge(payload: Dict[str, Any]) -> Tuple[str, str]:
    """우클릭 유지 상태(HELD/WAIT_REL/OFF), 워커 확인 여부, 차단 사유(stopReason)를 요약합니다."""
    raw_rmb = payload.get("rmbState") or payload.get("iceState")
    if raw_rmb:
        rmb_state = str(raw_rmb).strip().upper()
    elif payload.get("iceHeld"):
        rmb_state = "HELD"
    else:
        rmb_state = "OFF"
    wconf = payload.get("workerConfirmed")
    w_tag = "✓" if wconf is True else ("?" if wconf is False else "")
    rmb_txt = f"RMB:{rmb_state}{w_tag}"
    stop_reason = str(payload.get("stopReason") or "").strip()
    return rmb_txt, stop_reason


def build_legend_counts(payload: Dict[str, Any]) -> Dict[str, int]:
    """현재 프레임의 7종 탐지 카운트 집계."""
    counts = {"hp_bar": 0, "motion": 0, "aoe": 0, "proj": 0, "predicted": 0, "my_atk": 0, "activeAim": 0}
    for b in payload.get("boxes") or []:
        if str(b.get("state") or "").strip().upper() in INACTIVE_BOX_STATES:
            continue
        k = str(b.get("kind") or "")
        if k == "ai_mob":
            counts["hp_bar"] += 1
        elif k in counts:
            counts[k] += 1
    for hz in payload.get("hazards") or []:
        k = str(hz.get("kind") or "")
        if k in counts:
            counts[k] += 1
    counts["my_atk"] = len(payload.get("myAttacks") or [])
    if isinstance(payload.get("activeAim"), dict):
        counts["activeAim"] = 1
    return counts


def compute_outside_legend_pos(
    poe_rect_phys: Optional[Tuple[int, int, int, int]],
    screen_geoms: List[Tuple[int, int, int, int, float]],
    badge_w: int = 420,
    badge_h: int = 336,
) -> Optional[Tuple[int, int]]:
    if not screen_geoms:
        return 25, 25
    for sx, sy, sw, sh, dpr in screen_geoms:
        for x, y in ((25, 25), (sw-badge_w-25, 25), (25, sh-badge_h-25), (sw-badge_w-25, sh-badge_h-25)):
            if x < 0 or y < 0 or x+badge_w > sw or y+badge_h > sh:
                continue
            if poe_rect_phys:
                px, py, pw, ph = poe_rect_phys
                if (sx+x*dpr < px+pw and sx+(x+badge_w)*dpr > px
                        and sy+y*dpr < py+ph and sy+(y+badge_h)*dpr > py):
                    continue
            return sx+x, sy+y
    return None


def map_panel_layout(game_rect, geoms):
    for scale in (1, .9, .8, .7, .6, .5):
        width = round(1448 * scale) + 20
        height = round(432 * scale) + 40
        pos = compute_outside_legend_pos(
            game_rect, geoms, badge_w=width, badge_h=height + 80
        )
        if pos is not None:
            x, y = pos
            return x, y + 80, width, height
    return None


def _position_panel(widget: QtWidgets.QWidget, rect, offset_y: int) -> bool:
    app = QtWidgets.QApplication.instance()
    screens = sorted(app.screens(), key=lambda s: s != app.primaryScreen())
    geoms = [(g.x(), g.y(), g.width(), g.height(), screen.devicePixelRatio())
             for screen in screens for g in (screen.geometry(),)]
    if isinstance(widget,NavVisionDebugWindow):
        layout = map_panel_layout(rect,geoms)
        if layout is None:
            widget.hide()
            return False
        x,y,width,height = layout
        widget.setFixedSize(width,height)
        widget.move(x,y)
        return True
    position = compute_outside_legend_pos(rect, geoms)
    if position is None:
        widget.hide()
        return False
    widget.move(position[0], position[1]+offset_y)
    return True


def _read_json_dict(path: Path) -> Dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _parse_iso_timestamp(raw: Any) -> Optional[float]:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(text)
        return float(dt.timestamp())
    except Exception:
        return None


def _is_fresh_ts(ts: Any, now: float, max_age_sec: float, future_slack: float = 1.0) -> bool:
    try:
        t = float(ts)
    except Exception:
        return False
    if not math.isfinite(t) or t <= 0.0:
        return False
    return -float(future_slack) <= (float(now) - t) <= float(max_age_sec)


def _is_pid_alive(pid: Any, pid_exists_fn: Optional[Callable[[int], bool]] = None) -> bool:
    if isinstance(pid, bool):
        return False
    try:
        pid_int = int(pid)
    except Exception:
        return False
    if pid_int <= 0:
        return False
    if pid_exists_fn is not None:
        try:
            return bool(pid_exists_fn(pid_int))
        except Exception:
            return False
    try:
        import psutil
        return bool(psutil.pid_exists(pid_int))
    except Exception:
        return False


def resolve_active_input_session(
    *,
    base_dir: Path = BASE_DIR,
    worker_ok: bool,
    worker_status: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
    pid_exists_fn: Optional[Callable[[int], bool]] = None,
    status_max_age_sec: float = ACTIVE_STATUS_MAX_AGE_SEC,
    vision_status_max_age_sec: float = VISION_STATUS_MAX_AGE_SEC,
) -> Optional[Dict[str, str]]:
    """실제 입력을 보낼 수 있는 확인된 AI/로컬 자동 플레이 세션일 때만 표시 메타데이터를 반환합니다.

    녹화(resume_recording.json), 미리보기(mode='preview'), 정지/대기/복구/만료/긴급중지 상태에서는
    반드시 None을 반환해 거짓 표시를 차단합니다.
    """
    if not worker_ok:
        return None
    if isinstance(worker_status, dict):
        if worker_status.get("emergencyStopped") or str(worker_status.get("error") or "") == "EMERGENCY_STOPPED":
            return None

    root = Path(base_dir)
    for flag_name in STOP_FLAG_NAMES:
        if (root / flag_name).exists():
            return None
    if (root / RECORDING_INTENT_FILE.name).exists():
        return None

    cur_now = time.time() if now is None else float(now)

    vision_status = _read_json_dict(root / VISION_SESSION_STATUS_FILE.name)
    bot_status = _read_json_dict(root / BOT_STATUS_FILE.name)
    stream_path = root / STREAM_STATUS_FILE.name
    stream_status = _read_json_dict(stream_path)

    bot_mode_low = str(bot_status.get("mode") or "").strip().lower()
    stream_mode_low = str(stream_status.get("mode") or "").strip().lower()

    bot_pid_ok = ("pid" not in bot_status) or _is_pid_alive(bot_status.get("pid"), pid_exists_fn)
    stream_pid_ok = ("pid" not in stream_status) or _is_pid_alive(stream_status.get("pid"), pid_exists_fn)

    bot_vision_fresh = bool(
        bot_status.get("running") is True
        and bot_mode_low == "vision"
        and bot_pid_ok
        and _is_fresh_ts(bot_status.get("updatedAt"), cur_now, status_max_age_sec)
    )
    stream_vision_fresh = bool(
        stream_status.get("running") is True
        and stream_mode_low == "vision"
        and stream_pid_ok
        and _is_fresh_ts(stream_status.get("ts"), cur_now, status_max_age_sec)
    )

    if vision_status:
        v_running = vision_status.get("running") is True
        v_mode = str(vision_status.get("mode") or "").strip().lower()
        v_state = str(vision_status.get("state") or "").strip().lower()
        if v_running and v_mode == "preview":
            return None
        if v_running and v_mode in ("practice", "regular"):
            if v_state != "running":
                return None
            v_ts = _parse_iso_timestamp(vision_status.get("updated_at"))
            v_started_ts = _parse_iso_timestamp(vision_status.get("started_at"))
            if bot_mode_low == "vision":
                bot_ts_raw = bot_status.get("updatedAt")
                bot_ts_val = float(bot_ts_raw) if isinstance(bot_ts_raw, (int, float)) else None
                belongs_to_current = (
                    v_started_ts is None
                    or bot_ts_val is None
                    or bot_ts_val >= v_started_ts - 1.0
                )
                if bot_status.get("running") is False:
                    if v_ts is None or (bot_ts_val is not None and bot_ts_val >= v_ts - 0.5):
                        return None
                elif bot_status.get("running") is True and belongs_to_current and not bot_vision_fresh:
                    return None
            if stream_mode_low == "vision" and stream_status.get("running") is True and not stream_vision_fresh:
                stream_ts_raw = stream_status.get("ts")
                stream_ts_val = float(stream_ts_raw) if isinstance(stream_ts_raw, (int, float)) else None
                if v_started_ts is None or stream_ts_val is None or stream_ts_val >= v_started_ts - 1.0:
                    return None
            diag_fresh = _is_fresh_ts(v_ts, cur_now, vision_status_max_age_sec)
            if bot_vision_fresh or stream_vision_fresh or diag_fresh:
                return {
                    "kind": f"vision_{v_mode}",
                    "mode": v_mode,
                    "label": ACTIVITY_LABELS[v_mode],
                }
            return None
    elif bot_vision_fresh and stream_vision_fresh:
        return {
            "kind": "vision_active",
            "mode": "vision",
            "label": ACTIVITY_LABELS["vision"],
        }

    bot_is_local = (
        bot_status.get("running") is True
        and bot_mode_low not in ("", "vision", "stopped")
        and bot_pid_ok
        and _is_fresh_ts(bot_status.get("updatedAt"), cur_now, status_max_age_sec)
    )
    stream_ts = stream_status.get("ts")
    if stream_ts is None and stream_status:
        try:
            stream_ts = stream_path.stat().st_mtime
        except OSError:
            stream_ts = None
    stream_is_local = (
        stream_status.get("running") is True
        and stream_mode_low != "vision"
        and stream_pid_ok
        and _is_fresh_ts(stream_ts, cur_now, status_max_age_sec)
    )
    if bot_is_local and stream_is_local:
        return {
            "kind": "local_auto",
            "mode": "local",
            "label": ACTIVITY_LABELS["local"],
        }
    return None


def find_foreground_game_rect_phys(title_substr: str = POE2_WINDOW_TITLE) -> Optional[Tuple[int, int, int, int]]:
    """POE2 창이 실제로 전면(foreground)이고 최소화/숨김이 아닐 때만 물리 좌표를 반환합니다."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.wintypes.HWND
        user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
        hwnd = user32.FindWindowW("POEWindowClass", title_substr) or user32.FindWindowW(None, title_substr)
        if not hwnd:
            return None
        fg_hwnd = user32.GetForegroundWindow()
        if not fg_hwnd or int(fg_hwnd) != int(hwnd):
            return None
        hwnd_arg = ctypes.wintypes.HWND(int(hwnd))
        if user32.IsIconic(hwnd_arg):
            return None
        if hasattr(user32, "IsWindowVisible") and not user32.IsWindowVisible(hwnd_arg):
            return None
        pid = ctypes.wintypes.DWORD()
        if not user32.GetWindowThreadProcessId(hwnd_arg, ctypes.byref(pid)) or not pid.value:
            return None
        try:
            import psutil
            proc_name = str(psutil.Process(int(pid.value)).name() or "").lower()
            if proc_name not in POE2_PROCESS_NAMES:
                return None
        except Exception:
            return None
        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(hwnd_arg, ctypes.byref(rect)):
            return None
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w < 100 or h < 100:
            return None
        return int(rect.left), int(rect.top), int(w), int(h)
    except Exception:
        return None


def find_window_rect_phys(title_substr: str = POE2_WINDOW_TITLE) -> Optional[Tuple[int, int, int, int]]:
    """Windows API로 POE2 창 물리 가상 좌표 (left, top, width, height) 조회 (멀티모니터 지원)."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.wintypes.HWND
        hwnd = user32.FindWindowW(None, title_substr)
        if not hwnd or user32.IsIconic(hwnd):
            return None
        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w < 100 or h < 100:
            return None
        return int(rect.left), int(rect.top), int(w), int(h)
    except Exception:
        return None


def _enable_per_monitor_dpi_v2() -> bool:
    """QApplication 생성 전 Win32 PER_MONITOR_AWARE_V2(-4) 설정 (멀티모니터 좌표 이중 스케일링 방지)."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        return bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)))
    except Exception:
        return False


def _get_hwnd_rect_phys(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    if sys.platform != "win32" or not hwnd:
        return None
    try:
        rect = ctypes.wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            return None
        return int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top)
    except Exception:
        return None


def _set_win32_window_pos_phys(hwnd: int, left: int, top: int, width: int, height: int) -> bool:
    """Win32 SetWindowPos로 오버레이 창을 POE2 창 물리 픽셀 영역에 1:1 정확히 정렬."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowPos.argtypes = [
            ctypes.wintypes.HWND,
            ctypes.wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = ctypes.wintypes.BOOL
        hwnd_topmost = ctypes.c_void_p(-1)
        swp_noactivate = 0x0010
        swp_showwindow = 0x0040
        return bool(
            user32.SetWindowPos(
                ctypes.c_void_p(int(hwnd)),
                hwnd_topmost,
                int(left),
                int(top),
                int(width),
                int(height),
                swp_noactivate | swp_showwindow,
            )
        )
    except Exception:
        return False


def _apply_win32_click_through(hwnd: int) -> None:
    """Windows 확장 스타일에 WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE 적용."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        gwl_exstyle = -20
        ws_ex_layered = 0x00080000
        ws_ex_transparent = 0x00000020
        ws_ex_noactivate = 0x08000000
        ws_ex_toolwindow = 0x00000080
        cur = user32.GetWindowLongW(hwnd, gwl_exstyle)
        user32.SetWindowLongW(
            hwnd,
            gwl_exstyle,
            cur | ws_ex_layered | ws_ex_transparent | ws_ex_noactivate | ws_ex_toolwindow,
        )
    except Exception:
        pass


class ModeLegendWindow(QtWidgets.QWidget):
    """POE2 창 바깥에 띄우는 독립 상태/7색 범례 미니 창 (드래그 이동 가능)."""

    def __init__(self) -> None:
        super().__init__(
            None,
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool,
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(420, 74)
        self._payload: Dict[str, Any] = {}
        self._drag_offset: Optional[QtCore.QPoint] = None

    def set_payload(self, payload: Dict[str, Any]) -> None:
        self._payload = dict(payload) if isinstance(payload, dict) else {}
        self.update()

    def position_outside_poe2(self, poe_rect_phys: Optional[Tuple[int, int, int, int]]) -> bool:
        return _position_panel(self, poe_rect_phys, 0)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event: QtGui.QMouseEvent) -> None:
        self._drag_offset = None

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        counts = build_legend_counts(self._payload)
        mode = str(self._payload.get("mode") or "IDLE")

        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 80), 1.0))
        p.setBrush(QtGui.QColor(12, 14, 20, 225))
        p.drawRoundedRect(QtCore.QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0), 8.0, 8.0)

        p.setFont(QtGui.QFont("Segoe UI", 9, QtGui.QFont.Weight.Bold))
        mode_color = QtGui.QColor({"COMBAT": "#FF453A", "EVADE": "#FFD166"}.get(mode, "#30D158"))
        p.setPen(mode_color)
        rmb_txt, stop_reason = _format_rmb_badge(self._payload)
        has_combat_meta = any(k in self._payload for k in ("rmbState", "iceState", "iceHeld", "workerConfirmed", "stopReason"))
        header = (
            f"MODE: {mode} | HP:{counts['hp_bar']} MOV:{counts['motion']} "
            f"AOE:{counts['aoe']} PROJ:{counts['proj']} "
            + (f"{rmb_txt} " if has_combat_meta else f"PRED:{counts['predicted']} MY:{counts['my_atk']} ")
            + "[F10 숨김]"
        )
        p.drawText(QtCore.QRectF(12.0, 6.0, self.width() - 24.0, 20.0), QtCore.Qt.AlignmentFlag.AlignVCenter, header)

        p.setFont(QtGui.QFont("Segoe UI", 8, QtGui.QFont.Weight.Bold))
        legend_items = ("hp_bar", "motion", "aoe", "proj", "predicted", "my_atk", "activeAim")
        x_cur = 12.0
        for key in legend_items:
            hex_c, tag, _ = TYPE_STYLES[key]
            c = QtGui.QColor(hex_c)
            p.fillRect(QtCore.QRectF(x_cur, 32.0, 9.0, 9.0), c)
            p.setPen(c)
            slot_w = 62.0 if key == "my_atk" else 52.0
            p.drawText(QtCore.QRectF(x_cur + 12.0, 27.0, slot_w - 12.0, 18.0), QtCore.Qt.AlignmentFlag.AlignVCenter, tag)
            x_cur += slot_w

        nav = self._payload.get("navDebug") if isinstance(self._payload.get("navDebug"), dict) else {}
        zone_txt = str(self._payload.get("zone") or nav.get("zone") or "-")
        goal_txt = str(self._payload.get("goalText") or nav.get("goalText") or "프론티어")
        align_state = str(nav.get("alignmentStatus") or "")
        if align_state in ("lost_hold", "relocalizing"):
            goal_txt = f"{goal_txt} (위치 확인 중)"
        p.setFont(QtGui.QFont("Malgun Gothic", 8, QtGui.QFont.Weight.Bold))
        detail = f"ZONE: {zone_txt} | GOAL: {goal_txt}"
        if stop_reason:
            detail = f"{detail} | STOP:{stop_reason}"
        if self._payload.get("alignOk") is False:
            detail = f"[ALIGN_BAD] {detail}"
        warning = self._payload.get("bossPattern")
        if warning:
            title = PATTERN_NAMES.get(warning["kind"], "공격 예고")
            state = {"ROLL": "구르기", "STEP": "회피 이동", "HOLD": "입력 보류"}[warning["state"]]
            time_left = f"약 {warning['impactMs']}ms 후 접근" if warning["impactMs"] else "현재 위험"
            detail = f"{title}  |  {time_left}  |  {state}"
        p.setPen(QtGui.QColor("#FFD166" if warning else ("#FF9F0A" if stop_reason else "#00F5D4")))
        p.drawText(
            QtCore.QRectF(12.0, 49.0, self.width() - 24.0, 20.0),
            QtCore.Qt.AlignmentFlag.AlignVCenter,
            detail,
        )


class NavVisionDebugWindow(QtWidgets.QWidget):
    """POE2 창 바깥(좌상단 x=25, y=105 부근)에 띄우는 이동 도구의 실시간 인식 맵 뷰어 (드래그 가능)."""

    def __init__(self, view_file: Path = NAV_DEBUG_VIEW_FILE) -> None:
        super().__init__(
            None,
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool,
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(1468, 472)
        self._view_file = view_file
        self._payload: Dict[str, Any] = {}
        self._pixmap: Optional[QtGui.QPixmap] = None
        self._last_mtime_ns: int = -1
        self._zone_since = 0.0
        self._drag_offset: Optional[QtCore.QPoint] = None

        self._reload_timer = QtCore.QTimer(self)
        self._reload_timer.setInterval(120)
        self._reload_timer.timeout.connect(self.reload_view_if_changed)

    def start(self) -> None:
        self.reload_view_if_changed(force=True)
        self.show()
        self._reload_timer.start()

    def stop(self) -> None:
        self._reload_timer.stop()
        self.close()

    def set_payload(self, payload: Dict[str, Any]) -> None:
        previous = self._payload
        self._payload = dict(payload) if isinstance(payload, dict) else {}
        cur_mode = self._payload.get("mode")
        prev_mode = previous.get("mode")
        if self._payload.get("zone") != previous.get("zone") or (cur_mode == "MOVE" and prev_mode not in ("MOVE", None)):
            self._zone_since = max(self._zone_since, float(self._payload.get("ts") or 0.0) - 0.35) if previous else 0.0
            if self._payload.get("zone") != previous.get("zone"):
                self._pixmap = None
        if not self._payload or cur_mode not in ("MOVE", "COMBAT", "EVADE", None):
            self._pixmap = None
            self._last_mtime_ns = -1
        self.update()

    def position_outside_poe2(self, poe_rect_phys: Optional[Tuple[int, int, int, int]]) -> bool:
        return _position_panel(self, poe_rect_phys, 80)

    def reload_view_if_changed(self, force: bool = False) -> None:
        if not self._payload or self._payload.get("mode") not in ("MOVE", "COMBAT", "EVADE", None):
            self._pixmap = None
            return
        try:
            st = self._view_file.stat()
            if st.st_mtime < self._zone_since or float(self._payload.get("ts") or 0.0) - st.st_mtime > STALE_MAX_AGE_SEC:
                self._pixmap = None
                self.update()
                return
            mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        except Exception:
            if self._pixmap is not None:
                self._pixmap = None
                self.update()
            return
        if not force and mtime_ns == self._last_mtime_ns:
            return
        pm = QtGui.QPixmap()
        try:
            data = self._view_file.read_bytes()
            if data and pm.loadFromData(data):
                self._pixmap = pm
                self._last_mtime_ns = mtime_ns
                self.update()
        except Exception:
            pass

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event: QtGui.QMouseEvent) -> None:
        self._drag_offset = None

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 245, 212, 110), 1.0))
        p.setBrush(QtGui.QColor(12, 14, 20, 232))
        p.drawRoundedRect(QtCore.QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0), 8.0, 8.0)

        image_rect = QtCore.QRectF(10.0, 10.0, self.width()-20, self.height()-40)
        if self._pixmap is not None and not self._pixmap.isNull():
            p.drawPixmap(image_rect, self._pixmap, QtCore.QRectF(self._pixmap.rect()))
        else:
            p.setPen(QtGui.QColor("#D2DAE0"))
            p.drawText(image_rect, QtCore.Qt.AlignmentFlag.AlignCenter, str(self._payload.get("mode") or "지도 인식 대기"))
        p.setFont(QtGui.QFont("Malgun Gothic", 7))
        x = 12
        for text, color in (("벽", "#17D8FF"), ("안개", "#4084FF"), ("방문", "#719EC9"), ("WP / EXIT", "#FF6060"),
                            ("입구", "#FFD515"), ("PATH", "#61FF9F"), ("GOAL", "#FF66BC"), ("MOVE", "#FFFFFF")):
            p.fillRect(QtCore.QRect(x, self.height()-19, 7, 7), QtGui.QColor(color))
            p.setPen(QtGui.QColor("#EBF3FF"))
            p.drawText(QtCore.QRect(x+10, self.height()-25, 62, 18), QtCore.Qt.AlignmentFlag.AlignVCenter, text)
            x += p.fontMetrics().horizontalAdvance(text) + 19


class ActivityBorderOverlay(QtWidgets.QWidget):
    """F10 디버그 표시와 완전히 분리된 필수 활동 테두리 + Esc 중지 안내 오버레이.

    확인된 활성 AI/로컬 자동 입력 세션 + 전면 POE2 게임 창일 때만 표시되며,
    포커스 탈취·입력 가로채기 없이 게임 창 물리 영역에 1:1 밀착되고 WGC 캡처에서 제외됩니다.
    """

    def __init__(self) -> None:
        super().__init__(
            None,
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self._active_session: Optional[Dict[str, str]] = None
        self._win_rect_phys: Tuple[int, int, int, int] = (0, 0, 1280, 720)
        self._last_rect: Optional[Tuple[int, int, int, int]] = None
        self._capture_excluded: bool = False
        self._win32_configured: bool = False
        self._screen_signal_connected: bool = False

    @property
    def capture_excluded(self) -> bool:
        return self._capture_excluded

    @property
    def active_session(self) -> Optional[Dict[str, str]]:
        return dict(self._active_session) if self._active_session is not None else None

    @property
    def banner_text(self) -> str:
        if not self._active_session:
            return ""
        return str(self._active_session.get("label") or ACTIVITY_LABELS["vision"])

    def configure_native(self) -> None:
        if sys.platform != "win32" or QtWidgets.QApplication.platformName() != "windows":
            return
        hwnd = int(self.winId())
        _apply_win32_click_through(hwnd)
        self._capture_excluded = bool(
            ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.wintypes.HWND(hwnd), 0x11)
        )
        if not self._screen_signal_connected and self.windowHandle() is not None:
            self.windowHandle().screenChanged.connect(self._on_screen_changed)
            self._screen_signal_connected = True
        self._win32_configured = True

    def _on_screen_changed(self, _screen) -> None:
        QtCore.QTimer.singleShot(0, self._resync_current_geometry)

    def _resync_current_geometry(self) -> None:
        if self._active_session is not None and self._last_rect is not None:
            self.sync_active_window(self._last_rect, self._active_session, force=True)

    def sync_active_window(
        self,
        rect_phys: Optional[Tuple[int, int, int, int]],
        session: Optional[Dict[str, str]],
        force: bool = False,
    ) -> bool:
        if rect_phys is None or not session:
            self._active_session = None
            self._last_rect = None
            if self.isVisible():
                self.hide()
            return False

        prev_label = self.banner_text
        self._active_session = dict(session)
        left, top = int(rect_phys[0]), int(rect_phys[1])
        width, height = max(1, int(rect_phys[2])), max(1, int(rect_phys[3]))
        rect = (left, top, width, height)
        label_changed = self.banner_text != prev_label
        rect_changed = rect != self._last_rect

        if sys.platform == "win32" and QtWidgets.QApplication.platformName() == "windows":
            if not self._win32_configured or not self._capture_excluded:
                self.configure_native()
            if not self._capture_excluded:
                if self.isVisible():
                    self.hide()
                return False
            if not self.isVisible():
                self.show()
                force = True
            hwnd = int(self.winId())
            cur_phys = _get_hwnd_rect_phys(hwnd)
            needs_sync = force or (rect != self._win_rect_phys) or (cur_phys != rect)
            self._win_rect_phys = rect
            self._last_rect = rect
            if needs_sync:
                _set_win32_window_pos_phys(hwnd, left, top, width, height)
                after_phys = _get_hwnd_rect_phys(hwnd)
                if after_phys != rect:
                    _set_win32_window_pos_phys(hwnd, left, top, width, height)
        else:
            self._win_rect_phys = rect
            self._last_rect = rect
            if (self.x(), self.y(), self.width(), self.height()) != rect:
                self.setGeometry(left, top, width, height)
            if not self.isVisible():
                self.show()

        if force or label_changed or rect_changed:
            self.update()
        return True

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        if not self._active_session:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        win_rect = self._win_rect_phys
        w_size = (float(max(1, self.width())), float(max(1, self.height())))
        if QtWidgets.QApplication.platformName() == "windows":
            scale = max(0.25, float(self.devicePixelRatioF() or 1.0))
            w_size = (win_rect[2] / scale, win_rect[3] / scale)

        cyan = QtGui.QColor("#50ddff")
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(QtGui.QPen(cyan, 3.0))
        border_rect = QtCore.QRectF(1.5, 1.5, max(1.0, w_size[0] - 3.0), max(1.0, w_size[1] - 3.0))
        p.drawRoundedRect(border_rect, 4.0, 4.0)

        label = self.banner_text
        font = QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Weight.DemiBold)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        text_w = float(fm.horizontalAdvance(label))
        pill_w = min(max(240.0, text_w + 32.0), max(120.0, w_size[0] - 20.0))
        pill_h = 28.0
        pill_x = max(6.0, (w_size[0] - pill_w) * 0.5)
        badge = QtCore.QRectF(pill_x, 4.0, pill_w, pill_h)
        p.setBrush(QtGui.QColor(10, 20, 34, 232))
        p.setPen(QtGui.QPen(cyan, 1.2))
        p.drawRoundedRect(badge, 7.0, 7.0)
        p.setPen(QtGui.QColor("#ecfbff"))
        p.drawText(badge, QtCore.Qt.AlignmentFlag.AlignCenter, label)


class MonsterDebugOverlay(QtWidgets.QWidget):
    """POE2 창 위에 1:1 정렬되어 순수 사각형 박스·조준선만 그리는 투명 클릭통과 디버그 오버레이."""

    def __init__(
        self,
        boxes_file: Path = DEBUG_BOXES_FILE,
        legend_window: Optional[ModeLegendWindow] = None,
        nav_window: Optional[NavVisionDebugWindow] = None,
        visible_file: Path = DEBUG_OVERLAY_VISIBLE_FILE,
        hotkey_poller: Optional[F10TogglePoller] = None,
        border_overlay: Optional[ActivityBorderOverlay] = None,
        base_dir: Optional[Path] = None,
        foreground_rect_fn: Optional[Callable[[], Optional[Tuple[int, int, int, int]]]] = None,
        worker_status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        pid_exists_fn: Optional[Callable[[int], bool]] = None,
        now_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        super().__init__(
            None,
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self._boxes_file = boxes_file
        self._legend_window = legend_window
        self._nav_window = nav_window
        self._visible_file = visible_file
        self._base_dir = Path(base_dir) if base_dir is not None else Path(visible_file).parent
        self._owns_border_overlay = border_overlay is None
        self._border_overlay = border_overlay if border_overlay is not None else ActivityBorderOverlay()
        self._foreground_rect_fn = foreground_rect_fn
        self._worker_status_fn = worker_status_fn
        self._pid_exists_fn = pid_exists_fn
        self._now_fn = now_fn
        self._f10_poller = hotkey_poller if hotkey_poller is not None else F10TogglePoller()
        self._debug_visible: bool = read_debug_overlay_visible(self._visible_file)
        self._win_rect_phys: Tuple[int, int, int, int] = (0, 0, 1280, 720)
        self._payload: Dict[str, Any] = {}
        self._last_rect = None
        self._worker_error_streak: int = 0
        self._last_worker_resp: Optional[Dict[str, Any]] = None
        self._last_worker_ok: bool = False
        self._last_worker_check_ts: float = 0.0
        self._capture_excluded = False

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(70)  # ~14fps
        self._timer.timeout.connect(self._on_tick)

        self._worker_timer = QtCore.QTimer(self)
        self._worker_timer.setInterval(400)
        self._worker_timer.timeout.connect(self._check_worker_alive)

    @property
    def debug_visible(self) -> bool:
        return self._debug_visible

    @property
    def border_overlay(self) -> ActivityBorderOverlay:
        return self._border_overlay

    def _now(self) -> float:
        return time.time() if self._now_fn is None else float(self._now_fn())

    def _get_foreground_game_rect(self) -> Optional[Tuple[int, int, int, int]]:
        if self._foreground_rect_fn is not None:
            return self._foreground_rect_fn()
        return find_foreground_game_rect_phys(POE2_WINDOW_TITLE)

    def _sync_activity_border(self, force: bool = False) -> bool:
        now = self._now()
        worker_fresh = (
            self._last_worker_ok
            and self._last_worker_check_ts > 0.0
            and -1.0 <= (now - self._last_worker_check_ts) <= WORKER_HEALTH_MAX_AGE_SEC
        )
        session = resolve_active_input_session(
            base_dir=self._base_dir,
            worker_ok=worker_fresh,
            worker_status=self._last_worker_resp,
            now=now,
            pid_exists_fn=self._pid_exists_fn,
        )
        rect = self._get_foreground_game_rect() if session is not None else None
        return self._border_overlay.sync_active_window(rect, session, force=force)

    def set_debug_visible(self, visible: bool) -> None:
        """디버그 화면 표시(박스·범례·지도)만 즉시 켜거나 끄며, 활동 테두리·생존 하트비트는 유지합니다."""
        new_vis = bool(visible)
        self._debug_visible = new_vis
        if not new_vis:
            self.hide()
            if self._legend_window is not None:
                self._legend_window.hide()
            if self._nav_window is not None:
                self._nav_window._reload_timer.stop()
                self._nav_window.hide()
        else:
            self._last_rect = None
            self._sync_window_geometry(force=True)
            self.update()
            self._sync_activity_border(force=True)

    def start(self) -> None:
        self._debug_visible = read_debug_overlay_visible(self._visible_file)
        if self._debug_visible:
            self.show()
        if sys.platform == "win32" and QtWidgets.QApplication.platformName() == "windows":
            _apply_win32_click_through(int(self.winId()))
            self._capture_excluded = bool(
                ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.wintypes.HWND(int(self.winId())), 0x11)
            )
            if self.windowHandle() is not None:
                self.windowHandle().screenChanged.connect(self._on_screen_changed)
            self._border_overlay.configure_native()
        if self._debug_visible:
            self._sync_window_geometry(force=True)
        else:
            self.set_debug_visible(False)
        if self._check_worker_alive():
            return
        self._timer.start()
        self._worker_timer.start()

    def _quit_overlay(self) -> None:
        self._timer.stop()
        self._worker_timer.stop()
        self._last_worker_ok = False
        write_overlay_heartbeat(running=False)
        if self._border_overlay is not None:
            self._border_overlay.hide()
            self._border_overlay.close()
        if self._nav_window is not None:
            self._nav_window.stop()
        if self._legend_window is not None:
            self._legend_window.close()
        self.close()
        QtWidgets.QApplication.quit()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._owns_border_overlay and self._border_overlay is not None:
            self._border_overlay.hide()
            self._border_overlay.close()
        super().closeEvent(event)

    def _resolve_stop_flag(self) -> Path:
        default_flag = BASE_DIR / "debug_overlay_stop.flag"
        if STOP_OVERLAY_FLAG != default_flag:
            return STOP_OVERLAY_FLAG
        return self._base_dir / "debug_overlay_stop.flag"

    def _check_worker_alive(self) -> bool:
        resp = self._worker_status_fn() if self._worker_status_fn is not None else query_worker_status(timeout=0.55)
        self._last_worker_resp = resp if isinstance(resp, dict) else None
        quit_now, self._worker_error_streak = should_overlay_quit(
            resp,
            error_streak=self._worker_error_streak,
            stop_flag=self._resolve_stop_flag(),
        )
        if quit_now:
            self._quit_overlay()
            return True
        if isinstance(resp, dict) and resp.get("ok") and not resp.get("emergencyStopped"):
            self._last_worker_ok = True
            self._last_worker_check_ts = self._now()
        elif not (self._worker_error_streak > 0 and _worker_pid_alive()):
            self._last_worker_ok = False
        running_ok = bool((resp and resp.get("ok")) or (self._worker_error_streak > 0 and _worker_pid_alive()))
        combined_excluded = bool(self._capture_excluded and self._border_overlay.capture_excluded)
        write_overlay_heartbeat(running=running_ok, capture_excluded=combined_excluded)
        self._sync_activity_border()
        return False

    def set_payload(self, payload: Dict[str, Any]) -> None:
        self._payload = dict(payload) if isinstance(payload, dict) else {}
        if self._legend_window is not None:
            self._legend_window.set_payload(self._payload)
        if self._nav_window is not None:
            self._nav_window.set_payload(self._payload)
        self.update()

    def set_window_rect_phys(self, rect_phys: Tuple[int, int, int, int]) -> None:
        """테스트 및 외부 지정용 POE2 물리 창 좌표 설정."""
        self._win_rect_phys = (
            int(rect_phys[0]),
            int(rect_phys[1]),
            max(1, int(rect_phys[2])),
            max(1, int(rect_phys[3])),
        )

    def _on_screen_changed(self, _screen) -> None:
        QtCore.QTimer.singleShot(0, self._sync_window_geometry)

    def _sync_window_geometry(self, force: bool = False) -> None:
        if not self._debug_visible:
            if self.isVisible():
                self.hide()
            if self._legend_window is not None and self._legend_window.isVisible():
                self._legend_window.hide()
            if self._nav_window is not None and self._nav_window.isVisible():
                self._nav_window.hide()
            return
        rect = find_window_rect_phys(POE2_WINDOW_TITLE)
        if force or rect != self._last_rect:
            self._last_rect = rect
            if self._legend_window is not None and self._legend_window.position_outside_poe2(rect):
                self._legend_window.show()
            if self._nav_window is not None and self._nav_window.position_outside_poe2(rect):
                self._nav_window.start()
        if rect is None:
            self.hide()
            return
        left, top, width, height = rect
        if QtWidgets.QApplication.platformName() != "windows":
            self._win_rect_phys = rect
            if (self.x(), self.y(), self.width(), self.height()) != rect:
                self.setGeometry(left, top, width, height)
            if not self.isVisible():
                self.show()
            return
        if not self.isVisible():
            self.show()
            force = True
        hwnd = int(self.winId())
        cur_phys = _get_hwnd_rect_phys(hwnd)
        needs_sync = force or (rect != self._win_rect_phys) or (cur_phys != rect)
        self._win_rect_phys = rect
        if needs_sync:
            _set_win32_window_pos_phys(hwnd, left, top, width, height)
            after_phys = _get_hwnd_rect_phys(hwnd)
            if after_phys != rect:
                _set_win32_window_pos_phys(hwnd, left, top, width, height)

    def _on_tick(self) -> None:
        if self._resolve_stop_flag().exists():
            self._quit_overlay()
            return
        if self._f10_poller.poll_pressed():
            toggle_debug_overlay_visible(self._visible_file, debounce_sec=0.30)
        cur_vis = read_debug_overlay_visible(self._visible_file)
        if cur_vis != self._debug_visible:
            self.set_debug_visible(cur_vis)
        if not self._debug_visible:
            self._sync_activity_border()
            return
        self._sync_window_geometry()
        self._sync_activity_border()
        try:
            raw = json.loads(self._boxes_file.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        if not isinstance(raw, dict) or is_payload_stale(raw.get("ts")):
            if self._payload:
                self.set_payload({})
            return
        self.set_payload(raw)

    def _draw_tag(self, p: QtGui.QPainter, x: float, y: float, text: str, color: QtGui.QColor) -> None:
        font = QtGui.QFont("Segoe UI", 8, QtGui.QFont.Weight.Bold)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(text) + 8
        th = fm.height() + 2
        ty = max(2.0, y - th - 1.0)
        p.fillRect(QtCore.QRectF(x, ty, tw, th), QtGui.QColor(0, 0, 0, 175))
        p.setPen(color)
        p.drawText(QtCore.QRectF(x + 4, ty, tw - 4, th), QtCore.Qt.AlignmentFlag.AlignVCenter, text)

    def _draw_nav_tag(self, p, x, y, text, color, slot_key=None):
        offset = {"GOAL": (-74, -36), "MOVE": (20, 39), "PATH": (20, -27)}
        dx, dy = offset[slot_key or text]
        tx = max(2, min(self.width()-48, x+dx))
        ty = max(20, min(self.height()-3, y+dy))
        p.setPen(QtGui.QPen(color, 1))
        p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(tx+20, ty-8))
        self._draw_tag(p, tx, ty, text, color)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        if not self._debug_visible:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        win_rect = self._win_rect_phys
        w_size = (max(1, self.width()), max(1, self.height()))
        if QtWidgets.QApplication.platformName() == "windows":
            scale = max(0.25, float(self.devicePixelRatioF() or 1.0))
            w_size = (win_rect[2] / scale, win_rect[3] / scale)
        payload = self._payload
        rmb_txt, stop_reason = _format_rmb_badge(payload)
        show_combat_strip = any(k in payload for k in ("rmbState", "iceState", "iceHeld", "workerConfirmed", "stopReason", "alignOk", "frameId"))
        if show_combat_strip:
            strip_parts = [rmb_txt]
            if stop_reason:
                strip_parts.append(f"STOP:{stop_reason}")
            if payload.get("alignOk") is False:
                strip_parts.append("ALIGN_BAD")
            if payload.get("frameId") is not None:
                strip_parts.append(f"F#{payload['frameId']}")
            strip_txt = "  |  ".join(strip_parts)
            p.save()
            strip_rect = QtCore.QRectF(w_size[0] / 2 - 190, 35, 380, 20)
            p.setBrush(QtGui.QColor(12, 24, 41, 215))
            strip_col = "#FF453A" if "HELD" in rmb_txt else ("#FF9F0A" if stop_reason else "#50ddff")
            p.setPen(QtGui.QPen(QtGui.QColor(strip_col), 1))
            p.drawRoundedRect(strip_rect, 5, 5)
            p.setFont(QtGui.QFont("Segoe UI", 8, QtGui.QFont.Weight.Bold))
            p.setPen(QtGui.QColor("#ecfbff"))
            p.drawText(strip_rect, QtCore.Qt.AlignmentFlag.AlignCenter, strip_txt)
            p.restore()
        warning = payload.get("bossPattern")
        if warning:
            def local_point(pt):
                return QtCore.QPointF(*virtual_to_local_xy(pt["x"], pt["y"], win_rect, w_size))

            polygon = QtGui.QPolygonF([local_point(pt) for pt in warning["area"]])
            p.setBrush(QtGui.QColor(255, 149, 72, 40))
            p.setPen(QtGui.QPen(QtGui.QColor("#FFD166"), 2, QtCore.Qt.PenStyle.DashLine))
            p.drawPolygon(polygon)
            if warning.get("source"):
                p.setPen(QtGui.QPen(QtGui.QColor("#FBAC74"), 2))
                p.drawPolygon(QtGui.QPolygonF([local_point(pt) for pt in warning["source"]]))

        for box in payload.get("boxes") or []:
            vis = _resolve_box_visual(box)
            color = vis["color"]
            lx, ly = virtual_to_local_xy(box.get("x", 0), box.get("y", 0), win_rect, w_size)
            lw, lh = virtual_size_to_local_wh(box.get("w", 20), box.get("h", 20), win_rect, w_size)
            lw, lh = max(6.0, lw), max(6.0, lh)
            p.setPen(QtGui.QPen(color, vis["penWidth"], vis["penStyle"]))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawRect(QtCore.QRectF(lx, ly, lw, lh))
            if vis["engaged"] and vis["attackAllowed"]:
                hi_col = QtGui.QColor("#FFFFFF")
                hi_col.setAlpha(220)
                p.setPen(QtGui.QPen(hi_col, 1.5, QtCore.Qt.PenStyle.SolidLine))
                p.drawRect(QtCore.QRectF(lx - 3.0, ly - 3.0, lw + 6.0, lh + 6.0))
            if vis["attackAllowed"] and box.get("aimX") is not None and box.get("aimY") is not None:
                bax, bay = virtual_to_local_xy(box["aimX"], box["aimY"], win_rect, w_size)
                aim_col = QtGui.QColor("#30D158" if vis["engaged"] else color.name())
                p.setPen(QtGui.QPen(aim_col, 1.5))
                p.drawLine(QtCore.QPointF(bax - 5.0, bay), QtCore.QPointF(bax + 5.0, bay))
                p.drawLine(QtCore.QPointF(bax, bay - 5.0), QtCore.QPointF(bax, bay + 5.0))
            self._draw_tag(p, lx, ly, vis["label"], color)

        for hz in payload.get("hazards") or []:
            kind = str(hz.get("kind") or "aoe")
            hex_c, tag, pen_style = TYPE_STYLES.get(kind, TYPE_STYLES["aoe"])
            color = QtGui.QColor(hex_c)
            lx, ly = virtual_to_local_xy(hz.get("x", 0), hz.get("y", 0), win_rect, w_size)
            lw, lh = virtual_size_to_local_wh(hz.get("w", 24), hz.get("h", 24), win_rect, w_size)
            lw, lh = max(8.0, lw), max(8.0, lh)
            p.setPen(QtGui.QPen(color, 2.5 if kind == "aoe" else 2.0, pen_style))
            fill = QtGui.QColor(color)
            fill.setAlpha(38 if kind == "aoe" else 24)
            p.setBrush(fill)
            p.drawRect(QtCore.QRectF(lx, ly, lw, lh))
            if warning and kind == "predicted":
                self._draw_tag(p, lx+lw+4, ly+lh, tag, color)
            else:
                self._draw_tag(p, lx, ly, tag, color)

            if kind == "predicted" and "fromX" in hz and "fromY" in hz:
                fx, fy = virtual_to_local_xy(hz["fromX"], hz["fromY"], win_rect, w_size)
                cx, cy = virtual_to_local_xy(hz.get("cx", 0), hz.get("cy", 0), win_rect, w_size)
                p.setPen(QtGui.QPen(color, 1.8, QtCore.Qt.PenStyle.SolidLine))
                p.drawLine(QtCore.QPointF(fx, fy), QtCore.QPointF(cx, cy))
                ang = math.atan2(cy - fy, cx - fx)
                head = 7.0
                p1 = QtCore.QPointF(cx - head * math.cos(ang - 0.5), cy - head * math.sin(ang - 0.5))
                p2 = QtCore.QPointF(cx - head * math.cos(ang + 0.5), cy - head * math.sin(ang + 0.5))
                p.drawLine(QtCore.QPointF(cx, cy), p1)
                p.drawLine(QtCore.QPointF(cx, cy), p2)

        my_hex, my_tag, my_style = TYPE_STYLES["my_atk"]
        my_color = QtGui.QColor(my_hex)
        for ma in payload.get("myAttacks") or []:
            lx, ly = virtual_to_local_xy(ma.get("x", 0), ma.get("y", 0), win_rect, w_size)
            lw, lh = virtual_size_to_local_wh(ma.get("w", 20), ma.get("h", 20), win_rect, w_size)
            lw, lh = max(8.0, lw), max(8.0, lh)
            p.setPen(QtGui.QPen(my_color, 2.0, my_style))
            fill = QtGui.QColor(my_color)
            fill.setAlpha(20)
            p.setBrush(fill)
            p.drawRect(QtCore.QRectF(lx, ly, lw, lh))
            self._draw_tag(p, lx, ly, my_tag, my_color)

        if warning:
            bounds = polygon.boundingRect()
            tx = min(max(2, bounds.center().x()-21), w_size[0]-86)
            ty = max(20, bounds.top()-21)
            amber = QtGui.QColor("#FFD166")
            p.setPen(QtGui.QPen(amber, 1))
            p.drawLine(QtCore.QPointF(tx+20, ty), min(polygon, key=lambda pt: pt.y()))
            self._draw_tag(p, tx, ty, warning["kind"].upper(), amber)
            if warning.get("attackFrom") and warning.get("attackTo"):
                start = local_point(warning["attackFrom"])
                end = local_point(warning["attackTo"])
                line = QtCore.QLineF(start, end)
                if line.length() > 0:
                    unit = line.unitVector().p2() - start
                    head = min(16., line.length() * .45)
                    base = end - unit * head
                    side = QtCore.QPointF(-unit.y(), unit.x()) * (head * .55)
                    red = QtGui.QColor("#FF4E18")
                    p.save()
                    p.setPen(QtGui.QPen(red, 3))
                    p.setBrush(red)
                    p.drawLine(start, end)
                    p.drawPolygon(QtGui.QPolygonF([end, base + side, base - side]))
                    p.restore()
            origin = QtCore.QPointF(w_size[0]*0.5, w_size[1]*0.47)
            if warning.get("escapePoint"):
                point = local_point(warning["escapePoint"])
                color = QtGui.QColor("#63FFAF")
                p.setPen(QtGui.QPen(color, 2.5))
                p.setBrush(color)
                p.drawLine(origin, point)
                p.drawEllipse(point, 4, 4)
                angle = math.atan2(point.y()-origin.y(), point.x()-origin.x())
                for turn in (-0.50, 0.50):
                    p.drawLine(point, point-QtCore.QPointF(math.cos(angle+turn)*12, math.sin(angle+turn)*12))
                self._draw_tag(p, point.x()+6, point.y()-4, f"회피 {warning['state']}", color)

        aim = payload.get("activeAim")
        if isinstance(aim, dict) and "x" in aim and "y" in aim:
            color = QtGui.QColor(TYPE_STYLES["activeAim"][0])
            ax, ay = virtual_to_local_xy(aim["x"], aim["y"], win_rect, w_size)
            p.setPen(QtGui.QPen(color, 2.2))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawEllipse(QtCore.QPointF(ax, ay), 10.0, 10.0)
            p.drawLine(QtCore.QPointF(ax - 15.0, ay), QtCore.QPointF(ax + 15.0, ay))
            p.drawLine(QtCore.QPointF(ax, ay - 15.0), QtCore.QPointF(ax, ay + 15.0))
            self._draw_tag(p, ax + 12.0, ay - 2.0, "AIM", color)

        nav = payload.get("navDebug")
        if str(payload.get("mode") or "") == "MOVE" and isinstance(nav, dict):
            pts_raw = nav.get("path") or []
            qpts = []
            if len(pts_raw) >= 2:
                for pt in pts_raw:
                    if isinstance(pt, dict) and "x" in pt and "y" in pt:
                        lx, ly = virtual_to_local_xy(pt["x"], pt["y"], win_rect, w_size)
                        qpts.append(QtCore.QPointF(lx, ly))
                if len(qpts) >= 2:
                    p.setPen(QtGui.QPen(QtGui.QColor("#00F5D4"), 2.0, QtCore.Qt.PenStyle.SolidLine))
                    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    p.drawPolyline(QtGui.QPolygonF(qpts))
                    mid = qpts[len(qpts)//2]
                    self._draw_nav_tag(p, mid.x(), mid.y(), "PATH", QtGui.QColor("#00F5D4"))

            goal_pt = nav.get("goal")
            if isinstance(goal_pt, dict) and "x" in goal_pt and "y" in goal_pt:
                gx, gy = virtual_to_local_xy(goal_pt["x"], goal_pt["y"], win_rect, w_size)
                g_color = QtGui.QColor("#FF2D92")
                pen_style = QtCore.Qt.PenStyle.DashLine if nav.get("alignmentStatus") in ("lost_hold", "relocalizing") else QtCore.Qt.PenStyle.SolidLine
                p.setPen(QtGui.QPen(g_color, 2.2, pen_style))
                p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                p.drawEllipse(QtCore.QPointF(gx, gy), 8.0, 8.0)
                g_label = "GOAL (위치 확인 중)" if nav.get("alignmentStatus") in ("lost_hold", "relocalizing") else "GOAL"
                self._draw_nav_tag(p, gx, gy, g_label, g_color, slot_key="GOAL")

            mv_pt = nav.get("movePoint")
            if isinstance(mv_pt, dict) and "x" in mv_pt and "y" in mv_pt:
                mx, my = virtual_to_local_xy(mv_pt["x"], mv_pt["y"], win_rect, w_size)
                m_color = QtGui.QColor("#FFFFFF")
                p.setPen(QtGui.QPen(m_color, 2.2))
                p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                p.drawEllipse(QtCore.QPointF(mx, my), 7.0, 7.0)
                origin = qpts[0] if qpts else QtCore.QPointF(w_size[0] * 0.50, w_size[1] * 0.47)
                p.drawLine(origin, QtCore.QPointF(mx, my))
                self._draw_nav_tag(p, mx, my, "MOVE", m_color)

            dir_vecs = {
                "N": (0.0, -1.0),
                "NE": (0.707, -0.707),
                "E": (1.0, 0.0),
                "SE": (0.707, 0.707),
                "S": (0.0, 1.0),
                "SW": (-0.707, 0.707),
                "W": (-1.0, 0.0),
                "NW": (-0.707, -0.707),
            }
            cx_l, cy_l = w_size[0] * 0.50, w_size[1] * 0.47
            ring_r = min(w_size[0], w_size[1]) * 0.14
            p.setPen(QtGui.QPen(QtGui.QColor("#FF3B30"), 2.4))
            for dname in nav.get("blockedDirs") or []:
                dv = dir_vecs.get(str(dname).upper())
                if not dv:
                    continue
                bx = cx_l + dv[0] * ring_r
                by = cy_l + dv[1] * ring_r
                p.drawLine(QtCore.QPointF(bx - 6.0, by - 6.0), QtCore.QPointF(bx + 6.0, by + 6.0))
                p.drawLine(QtCore.QPointF(bx - 6.0, by + 6.0), QtCore.QPointF(bx + 6.0, by - 6.0))


def main() -> None:
    _enable_per_monitor_dpi_v2()
    if STOP_OVERLAY_FLAG.exists() and "--managed" not in sys.argv:
        try:
            STOP_OVERLAY_FLAG.unlink()
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv)
    border = ActivityBorderOverlay()
    legend = ModeLegendWindow()
    nav_win = NavVisionDebugWindow()
    overlay = MonsterDebugOverlay(
        legend_window=legend,
        nav_window=nav_win,
        border_overlay=border,
        base_dir=BASE_DIR,
    )
    QtCore.QTimer.singleShot(0, overlay.start)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
