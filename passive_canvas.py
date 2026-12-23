"""POE2 패시브 트리 투명 좌표변환 오버레이 캔버스 (메모리 읽기/후킹 없음)."""
from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from win_utils import (
    WindowRectInfo,
    capture_rect_physical_bgr,
    get_client_rect_physical,
    get_cursor_pos_physical,
    get_window_rect_physical,
    move_window_physical,
    set_exclude_from_capture,
    set_window_click_through,
    set_window_no_activate,
    set_window_rect_physical,
)

# POE2 실제 패시브 창 스크린샷 실측 기준 기본 레인저 시작점(50459) 비율 및 1080p 기본 줌 스케일
# Ranger(50459) ↔ 첫 인접 노드(56651/13828) 거리 ≈ 261.2 → 70px / 261.2 ≈ 0.27
DEFAULT_ORIGIN_X_RATIO = 0.265
DEFAULT_ORIGIN_Y_RATIO = 0.43
DEFAULT_SCALE = 0.27
MIN_VALID_SCALE = 0.06

IS_WINDOWS = sys.platform == "win32"
VK_LBUTTON = 0x01
VK_NAV_KEYS = (0x25, 0x26, 0x27, 0x28, 0x57, 0x41, 0x53, 0x44)  # Arrow Left/Up/Right/Down + W/A/S/D
WH_MOUSE_LL = 14
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_MOUSEWHEEL = 0x020A
WM_QUIT = 0x0012


DEFAULT_MIN_SCALE = 0.07
DEFAULT_MAX_SCALE = 0.66


def apply_cursor_zoom(
    origin_x: float,
    origin_y: float,
    scale: float,
    cursor_x: float,
    cursor_y: float,
    wheel_steps: float,
    zoom_factor: float = 1.12,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> Tuple[float, float, float]:
    """커서 위치(cursor_x, cursor_y)를 고정점으로 삼아 줌 스케일과 원점을 함께 갱신합니다.

    이미 min_scale/max_scale 경계에 도달한 상태에서 초과 휠 입력이 들어오면
    스케일과 오프셋(pan)을 전혀 변경하지 않고 즉시 무시(no-op)합니다.
    """
    cur_scale = float(scale) if scale and scale > 0 else DEFAULT_SCALE
    steps = float(wheel_steps)
    lo = float(min_scale)
    hi = float(max_scale)
    if (steps < 0 and cur_scale <= lo + 1e-6) or (steps > 0 and cur_scale >= hi - 1e-6) or steps == 0.0:
        return float(origin_x), float(origin_y), max(lo, min(hi, cur_scale))

    new_scale = cur_scale * (float(zoom_factor) ** steps)
    new_scale = max(lo, min(hi, new_scale))
    if abs(new_scale - cur_scale) < 1e-9:
        return float(origin_x), float(origin_y), cur_scale
    ratio = new_scale / cur_scale
    new_origin_x = float(cursor_x) - (float(cursor_x) - float(origin_x)) * ratio
    new_origin_y = float(cursor_y) - (float(cursor_y) - float(origin_y)) * ratio
    return new_origin_x, new_origin_y, new_scale


def learn_zoom_factor(
    current_factor: float,
    scale_prev: float,
    scale_new: float,
    delta_ticks: float,
    ema_alpha: float = 0.35,
    min_factor: float = 1.03,
    max_factor: float = 1.35,
) -> float:
    """비전 잠금 간 실제 스케일 변화와 휠 틱 수로부터 휠 1틱당 확대 배율을 EMA 자동 학습합니다."""
    if not delta_ticks or abs(delta_ticks) < 0.5 or scale_prev <= 0 or scale_new <= 0:
        return float(current_factor)
    ratio = float(scale_new) / float(scale_prev)
    # 휠 방향과 스케일 변화 방향이 일치하지 않으면(최소/최대 한계 걸림 등) 무시
    if (delta_ticks > 0 and ratio <= 1.01) or (delta_ticks < 0 and ratio >= 0.99):
        return float(current_factor)
    try:
        measured = ratio ** (1.0 / float(delta_ticks))
    except Exception:
        return float(current_factor)
    if not (min_factor <= measured <= max_factor):
        return float(current_factor)
    return float(current_factor) * (1.0 - ema_alpha) + float(measured) * ema_alpha


def vision_to_canvas_transform(
    tf_origin_x: float,
    tf_origin_y: float,
    tf_px_per_tree: float,
    img_w: float,
    img_h: float,
    canvas_w: float,
    canvas_h: float,
) -> Tuple[float, float, float]:
    """비전 이미지 좌표(img_w x img_h)의 변환을 Qt 논리 캔버스(canvas_w x canvas_h) 좌표로 정확히 변환합니다.

    150% DPI 등 고배율 환경에서도 scale이 1.5배 부풀려지지 않도록 canvas_w/img_w 비율을 적용합니다.
    반환값: (canvas_origin_x, canvas_origin_y, canvas_eff_scale_1080p)
    """
    if img_w <= 0 or img_h <= 0 or canvas_w <= 0 or canvas_h <= 0:
        return float(tf_origin_x), float(tf_origin_y), DEFAULT_SCALE
    rx = float(canvas_w) / float(img_w)
    ry = float(canvas_h) / float(img_h)
    canvas_ox = float(tf_origin_x) * rx
    canvas_oy = float(tf_origin_y) * ry
    canvas_px_per_tree = float(tf_px_per_tree) * rx
    canvas_eff_scale = canvas_px_per_tree * (1080.0 / float(canvas_h))
    return canvas_ox, canvas_oy, canvas_eff_scale


def is_point_on_passive_node(
    cursor_x: float,
    cursor_y: float,
    screen_pts: Dict[str, Tuple[float, float]],
    hit_radius_px: float = 18.0,
) -> bool:
    """좌클릭 시작 좌표가 투영된 패시브 노드 클릭 반경 안인지 판별합니다.

    POE2에서는 노드 위에서 좌클릭 드래그 시 화면이 패닝되지 않으므로,
    True이면 해당 드래그 동안 오버레이 pan 이동을 차단합니다.
    """
    r2 = float(hit_radius_px) * float(hit_radius_px)
    cx, cy = float(cursor_x), float(cursor_y)
    for nx, ny in screen_pts.values():
        dx = cx - nx
        dy = cy - ny
        if dx * dx + dy * dy <= r2:
            return True
    return False


def compute_frame_diff(prev_gray: Any, curr_gray: Any) -> float:
    """두 다운샘플 그레이스케일 프레임 간의 이동 감지 점수를 계산합니다.

    POE2 패시브 트리는 80% 이상이 어두운 배경이므로 단순 평균만 보면 작은 이동을 놓칠 수 있습니다.
    전체 평균 + 상위 5% 변화량(95th percentile) + 변화 픽셀 비율(>10)을 함께 반영해
    정지 화면은 ~0.0, 5~20px 이동만 발생해도 임계값(1.8)을 확실히 초과하도록 설계했습니다.
    """
    if prev_gray is None or curr_gray is None:
        return 999.0
    try:
        import numpy as np

        a = np.asarray(prev_gray, dtype=np.float32)
        b = np.asarray(curr_gray, dtype=np.float32)
        if a.shape != b.shape or a.size == 0:
            return 999.0
        abs_diff = np.abs(a - b)
        mean_diff = float(np.mean(abs_diff))
        p95_diff = float(np.percentile(abs_diff, 95))
        changed_pct = float(np.mean(abs_diff > 10.0)) * 100.0
        return max(mean_diff, p95_diff * 0.25, changed_pct * 0.4)
    except Exception:
        return 999.0


def detect_camera_motion(
    prev_gray: Any,
    curr_gray: Any,
    quad_threshold: float = 2.4,
    min_changed_quads: int = 3,
) -> bool:
    """중앙 패시브 영역을 4사분면(2x2)으로 나누어 '실제 카메라 이동(패닝·줌)'만 판별합니다.

    - 마우스 커서 이동 / 노드 설명 툴팁 팝업: 1~2개 사분면만 변화 -> False (깜빡임 차단!)
    - 배경 미세 안개·노드 반짝임: 사분면별 변화량 미달 -> False (깜빡임 차단!)
    - 실제 드래그·가장자리 스크롤·휠 줌: 최소 3개 이상 사분면 동시 변화 -> True (즉시 숨김 + 재잠금!)
    """
    if prev_gray is None or curr_gray is None:
        return True
    try:
        import numpy as np

        a = np.asarray(prev_gray, dtype=np.float32)
        b = np.asarray(curr_gray, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 4 or a.shape[1] < 4:
            return True
        mh = a.shape[0] // 2
        mw = a.shape[1] // 2
        quads = (
            (a[:mh, :mw], b[:mh, :mw]),
            (a[:mh, mw:], b[:mh, mw:]),
            (a[mh:, :mw], b[mh:, :mw]),
            (a[mh:, mw:], b[mh:, mw:]),
        )
        changed = 0
        for qa, qb in quads:
            if compute_frame_diff(qa, qb) > quad_threshold:
                changed += 1
        return changed >= int(min_changed_quads)
    except Exception:
        return True


_HANNING_CACHE: Dict[Tuple[int, int], Any] = {}


def estimate_frame_shift_px(
    prev_gray: Any,
    curr_gray: Any,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    min_response: float = 0.15,
    max_shift_px: float = 80.0,
) -> Tuple[float, float, float]:
    """cv2.phaseCorrelate로 두 프레임 간 실제 화면 이동량 (dx, dy, response)을 ~1ms 만에 실측합니다."""
    if prev_gray is None or curr_gray is None:
        return 0.0, 0.0, 0.0
    try:
        import cv2
        import numpy as np

        a = np.asarray(prev_gray, dtype=np.float32)
        b = np.asarray(curr_gray, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 16 or a.shape[1] < 16:
            return 0.0, 0.0, 0.0
        h, w = a.shape
        win = _HANNING_CACHE.get((w, h))
        if win is None:
            win = cv2.createHanningWindow((w, h), cv2.CV_32F)
            _HANNING_CACHE[(w, h)] = win
        (sx, sy), resp = cv2.phaseCorrelate(a * win, b * win)
        dx = float(sx) * float(scale_x)
        dy = float(sy) * float(scale_y)
        mag = math.hypot(dx, dy)
        if float(resp) < float(min_response) or mag < 0.3 or mag > float(max_shift_px):
            return 0.0, 0.0, float(resp)
        return dx, dy, float(resp)
    except Exception:
        return 0.0, 0.0, 0.0


def compute_anchor_drag_pan(
    anchor_pan_x: float,
    anchor_pan_y: float,
    drag_origin_phys_x: float,
    drag_origin_phys_y: float,
    curr_phys_x: float,
    curr_phys_y: float,
    phys_w: float,
    phys_h: float,
    canvas_w: float,
    canvas_h: float,
) -> Tuple[float, float]:
    """부동소수점 앵커 기반 1:1 드래그 좌표를 계산합니다 (누적 오차 0.0px · 실제 물리↔논리 비율 적용)."""
    if phys_w <= 0 or phys_h <= 0 or canvas_w <= 0 or canvas_h <= 0:
        return float(anchor_pan_x), float(anchor_pan_y)
    scale_x = float(canvas_w) / float(phys_w)
    scale_y = float(canvas_h) / float(phys_h)
    pan_x = float(anchor_pan_x) + (float(curr_phys_x) - float(drag_origin_phys_x)) * scale_x
    pan_y = float(anchor_pan_y) + (float(curr_phys_y) - float(drag_origin_phys_y)) * scale_y
    return pan_x, pan_y


def apply_drag_closed_loop_correction(
    anchor_pan_x: float,
    anchor_pan_y: float,
    curr_pan_x: float,
    curr_pan_y: float,
    pred_dx: float,
    pred_dy: float,
    actual_dx: float,
    actual_dy: float,
    response: float,
    min_response: float = 0.25,
    max_corr_px: float = 80.0,
) -> Tuple[float, float, float, float, bool]:
    """드래그 중 phaseCorrelate 실측 변위(actual)와 마우스 예측 변위(pred) 오차를 앵커에 즉시 보정합니다.

    맵 끝 걸림·데드존·감도 차이 등으로 화면이 덜 움직였을 때 드래그 도중에도 밀림을 0px로 교정합니다.
    """
    if float(response) < float(min_response):
        return float(anchor_pan_x), float(anchor_pan_y), float(curr_pan_x), float(curr_pan_y), False
    err_x = float(actual_dx) - float(pred_dx)
    err_y = float(actual_dy) - float(pred_dy)
    mag = math.hypot(err_x, err_y)
    if mag < 0.35 or mag > float(max_corr_px):
        return float(anchor_pan_x), float(anchor_pan_y), float(curr_pan_x), float(curr_pan_y), False
    return (
        float(anchor_pan_x) + err_x,
        float(anchor_pan_y) + err_y,
        float(curr_pan_x) + err_x,
        float(curr_pan_y) + err_y,
        True,
    )


def compute_velocity_lead(
    prev_vx: float,
    prev_vy: float,
    dx: float,
    dy: float,
    is_moving: bool,
    alpha: float = 0.55,
    lead_factor: float = 0.65,
    max_lead_px: float = 24.0,
) -> Tuple[float, float, float, float]:
    """이동 중 프레임 속도(vx, vy)를 EMA 평활화해 DWM 합성 1프레임 지연 상쇄용 선행 오프셋(lead_x, lead_y)을 반환합니다.

    정지 시(is_moving=False 또는 dx==0, dy==0) 즉시 (0.0, 0.0, 0.0, 0.0)으로 리셋해 오버슈트/흔들림 0px를 보장합니다.
    """
    if not is_moving or (float(dx) == 0.0 and float(dy) == 0.0):
        return 0.0, 0.0, 0.0, 0.0
    a = float(alpha)
    vx = float(prev_vx) * (1.0 - a) + float(dx) * a
    vy = float(prev_vy) * (1.0 - a) + float(dy) * a
    cap = float(max_lead_px)
    lead_x = max(-cap, min(cap, vx * float(lead_factor)))
    lead_y = max(-cap, min(cap, vy * float(lead_factor)))
    return vx, vy, lead_x, lead_y


def should_check_frame_diff(
    is_locked: bool,
    is_moving: bool,
    seconds_since_input: float,
    inertia_window_sec: float = 0.4,
) -> bool:
    """입력 게이트(Input-Gated Motion): 잠금 완료 + 정지 상태(입력 후 0.4초 경과)에서는 캡처·차분을 완전히 차단합니다.

    최대 확대 시 배경 3D 안개·오라 애니메이션이나 노드 설명 툴팁이 떠도 가만히 있으면 깜빡임 0.00% 보장!
    """
    if is_locked and not is_moving and float(seconds_since_input) > float(inertia_window_sec):
        return False
    return True


def compute_edge_scroll_delta(
    cursor_x: float,
    cursor_y: float,
    poe_rect: Any,
    dt_sec: float,
    margin_px: int = 48,
    speed_px_per_sec: float = 650.0,
) -> Tuple[float, float]:
    """POE2 실제 게임 화면(ClientRect 또는 WindowRectInfo) 가장자리(margin_px)에 커서가 닿았을 때 이동량 (dx, dy)을 계산합니다."""
    if poe_rect is None or dt_sec <= 0:
        return 0.0, 0.0
    if isinstance(poe_rect, (tuple, list)) and len(poe_rect) >= 4:
        left, top, right, bottom = float(poe_rect[0]), float(poe_rect[1]), float(poe_rect[2]), float(poe_rect[3])
        width = right - left
        height = bottom - top
    else:
        left, top, right, bottom = float(poe_rect.left), float(poe_rect.top), float(poe_rect.right), float(poe_rect.bottom)
        width, height = float(poe_rect.width), float(poe_rect.height)
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    if not (left <= cursor_x <= right and top <= cursor_y <= bottom):
        return 0.0, 0.0

    scale_h = height / 1080.0
    step = float(speed_px_per_sec) * float(dt_sec) * scale_h
    dx = 0.0
    dy = 0.0
    if cursor_x <= left + margin_px:
        dx = step
    elif cursor_x >= right - margin_px:
        dx = -step

    if cursor_y <= top + margin_px:
        dy = step
    elif cursor_y >= bottom - margin_px:
        dy = -step

    return dx, dy


def _clean_search_name(raw_name: str) -> str:
    """'연마된 본능 (Honed Instincts)' 같은 표기에서 한글 검색어만 깔끔히 추출합니다."""
    txt = (raw_name or "").strip()
    if "(" in txt:
        head = txt.split("(", 1)[0].strip()
        if head:
            return head
    return txt


class PassiveQuickSearchBar(QtWidgets.QWidget):
    """패시브 창 상단에 뜨는 클릭 가능한 '다음 노드·리스펙 원클릭 검색 복사' 미니 바."""

    def __init__(self, on_reset_view: Optional[Callable[[], None]] = None) -> None:
        super().__init__()
        self._on_reset_view = on_reset_view
        self._default_hint = "클릭→복사 후 우상단 검색창 Ctrl+V"

        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.bar = QtWidgets.QFrame(self)
        self.bar.setFixedHeight(36)
        self.bar.setStyleSheet(
            "QFrame { background-color: rgba(11, 16, 24, 228); "
            "border: 1px solid rgba(56, 189, 248, 185); border-radius: 10px; }"
        )
        self.bar_layout = QtWidgets.QHBoxLayout(self.bar)
        self.bar_layout.setContentsMargins(10, 4, 10, 4)
        self.bar_layout.setSpacing(6)
        outer.addWidget(self.bar)

        self.lbl_feedback = QtWidgets.QLabel(self._default_hint)
        self.lbl_feedback.setStyleSheet(
            "color: #93B4CC; font-family: 'Malgun Gothic'; font-size: 11px; border: none; background: transparent;"
        )

        self.lbl_lock_badge = QtWidgets.QLabel("○ 화면 기준점 탐색 중")
        self.lbl_lock_badge.setStyleSheet(
            "color: #E0B05C; background-color: rgba(42, 32, 19, 210); "
            "border: 1px solid #6E5327; border-radius: 6px; padding: 2px 7px; "
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold;"
        )

        self._feedback_timer = QtCore.QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._reset_feedback)

        self._chip_buttons: List[QtWidgets.QPushButton] = []
        self.set_nodes([], [], [])

    def set_vision_locked(self, locked: bool, detail: str = "", moving: bool = False) -> None:
        if moving:
            self.lbl_lock_badge.setText("◌ 화면 이동 중")
            self.lbl_lock_badge.setStyleSheet(
                "color: #93B4CC; background-color: rgba(18, 28, 42, 215); "
                "border: 1px solid #35506B; border-radius: 6px; padding: 2px 7px; "
                "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold;"
            )
        elif locked:
            txt = f"● 자동정렬 ON ({detail})" if detail else "● 자동정렬 ON"
            self.lbl_lock_badge.setText(txt)
            self.lbl_lock_badge.setStyleSheet(
                "color: #34D399; background-color: rgba(15, 43, 36, 225); "
                "border: 1px solid #1E5B4A; border-radius: 6px; padding: 2px 7px; "
                "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold;"
            )
        else:
            self.lbl_lock_badge.setText("○ 화면 기준점 탐색 중")
            self.lbl_lock_badge.setStyleSheet(
                "color: #E0B05C; background-color: rgba(42, 32, 19, 210); "
                "border: 1px solid #6E5327; border-radius: 6px; padding: 2px 7px; "
                "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold;"
            )
        self.bar.adjustSize()
        self.adjustSize()

    def set_nodes(
        self,
        next_names: List[str],
        remove_names: List[str],
        add_names: List[str],
    ) -> None:
        # 기존 위젯 정리 (lbl_feedback, lbl_lock_badge는 유지)
        while self.bar_layout.count():
            item = self.bar_layout.takeAt(0)
            w = item.widget()
            if w and w not in (self.lbl_feedback, self.lbl_lock_badge):
                w.deleteLater()
        self._chip_buttons.clear()

        def _make_chip(label: str, copy_text: str, style: str) -> QtWidgets.QPushButton:
            btn = QtWidgets.QPushButton(label)
            btn.setFixedHeight(26)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(style)
            btn.clicked.connect(lambda _=False, t=copy_text: self._copy_node_name(t))
            self.bar_layout.addWidget(btn)
            self._chip_buttons.append(btn)
            return btn

        next_style = (
            "QPushButton { background-color: rgba(18, 44, 68, 235); color: #A6ECFF; "
            "border: 1px solid #38BDF8; border-radius: 6px; padding: 0px 8px; "
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: rgba(28, 68, 102, 245); }"
        )
        rem_style = (
            "QPushButton { background-color: rgba(56, 20, 28, 235); color: #FFA2AF; "
            "border: 1px solid #F87171; border-radius: 6px; padding: 0px 8px; "
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: rgba(82, 28, 40, 245); }"
        )
        add_style = (
            "QPushButton { background-color: rgba(15, 50, 44, 235); color: #75FFD6; "
            "border: 1px solid #34D399; border-radius: 6px; padding: 0px 8px; "
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: rgba(22, 74, 64, 245); }"
        )
        reset_style = (
            "QPushButton { background-color: rgba(28, 38, 54, 235); color: #E2EEF8; "
            "border: 1px solid #4A6482; border-radius: 6px; padding: 0px 8px; "
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { border-color: #5FD3FF; color: #FFFFFF; }"
        )

        for raw in next_names[:4]:
            clean = _clean_search_name(raw)
            if clean:
                _make_chip(f"★ {clean}", clean, next_style)
        for raw in remove_names[:2]:
            clean = _clean_search_name(raw)
            if clean:
                _make_chip(f"✕ {clean}", clean, rem_style)
        for raw in add_names[:2]:
            clean = _clean_search_name(raw)
            if clean:
                _make_chip(f"+ {clean}", clean, add_style)

        btn_reset = QtWidgets.QPushButton("↺ 다시 맞추기")
        btn_reset.setFixedHeight(26)
        btn_reset.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        btn_reset.setStyleSheet(reset_style)
        btn_reset.clicked.connect(self._handle_reset_click)
        self.bar_layout.addWidget(btn_reset)

        self.bar_layout.addWidget(self.lbl_feedback)
        self.bar_layout.addWidget(self.lbl_lock_badge)
        self.bar.adjustSize()
        self.adjustSize()

    def _copy_node_name(self, name: str) -> None:
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(name)
        self.lbl_feedback.setStyleSheet(
            "color: #34D399; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; border: none; background: transparent;"
        )
        self.lbl_feedback.setText(f"✔ '{name}' 복사됨! 검색창에 Ctrl+V")
        self.bar.adjustSize()
        self.adjustSize()
        self._feedback_timer.start(2500)

    def _handle_reset_click(self) -> None:
        if self._on_reset_view is not None:
            self._on_reset_view()
        self.lbl_feedback.setStyleSheet(
            "color: #5FD3FF; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; border: none; background: transparent;"
        )
        self.lbl_feedback.setText("↺ 현재 화면 기준으로 다시 맞추는 중...")
        self.bar.adjustSize()
        self.adjustSize()
        self._feedback_timer.start(2000)

    def _reset_feedback(self) -> None:
        self.lbl_feedback.setStyleSheet(
            "color: #93B4CC; font-family: 'Malgun Gothic'; font-size: 11px; border: none; background: transparent;"
        )
        self.lbl_feedback.setText(self._default_hint)
        self.bar.adjustSize()
        self.adjustSize()

    def sync_position(self, poe_rect: Optional[WindowRectInfo]) -> None:
        self.bar.adjustSize()
        self.adjustSize()
        set_window_no_activate(int(self.winId()))
        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 300:
            tx = int(poe_rect.left + 14)
            ty = int(poe_rect.top + 74)
            if not move_window_physical(int(self.winId()), tx, ty):
                self.move(tx, ty)
        else:
            self.move(14, 74)


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _ReadOnlyWheelListener:
    """읽기 전용 WH_MOUSE_LL 패스스루 마우스(휠·드래그) 감지기 (게임 입력을 절대 차단하지 않음)."""

    def __init__(self, on_event: Optional[Callable[[], None]] = None) -> None:
        self.events: deque[Tuple[int, int, float]] = deque(maxlen=64)
        self.drag_events: deque[Tuple[str, int, int]] = deque(maxlen=128)
        self._on_event = on_event
        self._last_ping_ts: float = 0.0
        self._lbtn_down: bool = False
        self._thread: Optional[threading.Thread] = None
        self._thread_id: int = 0
        self._hook: int = 0
        self._running = False
        self._proc_ref: Any = None

    def start(self) -> None:
        if not IS_WINDOWS or self._running:
            return
        self._running = True
        self._lbtn_down = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if IS_WINDOWS and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass

    def drain(self) -> List[Tuple[int, int, float]]:
        out: List[Tuple[int, int, float]] = []
        while self.events:
            try:
                out.append(self.events.popleft())
            except IndexError:
                break
        return out

    def drain_drag(self) -> List[Tuple[str, int, int]]:
        out: List[Tuple[str, int, int]] = []
        while self.drag_events:
            try:
                out.append(self.drag_events.popleft())
            except IndexError:
                break
        return out

    def _notify_gui(self) -> None:
        cb = self._on_event
        if cb is None:
            return
        now = time.monotonic()
        # 최소 4ms(240Hz 상한) coalescing으로 과도한 연속 repaint 방지
        if (now - self._last_ping_ts) >= 0.004:
            self._last_ping_ts = now
            try:
                cb()
            except Exception:
                pass

    def _run_loop(self) -> None:
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            self._thread_id = int(kernel32.GetCurrentThreadId())

            hook_proc_t = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_int,
                wintypes.WPARAM,
                wintypes.LPARAM,
            )
            user32.SetWindowsHookExW.argtypes = [
                ctypes.c_int,
                hook_proc_t,
                wintypes.HINSTANCE,
                wintypes.DWORD,
            ]
            user32.SetWindowsHookExW.restype = wintypes.HHOOK
            user32.CallNextHookEx.argtypes = [
                wintypes.HHOOK,
                ctypes.c_int,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
            user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
            user32.UnhookWindowsHookEx.restype = wintypes.BOOL

            def _low_level_proc(n_code: int, w_param: int, l_param: int) -> int:
                if n_code >= 0 and l_param:
                    wp = int(w_param)
                    try:
                        if wp == WM_MOUSEWHEEL:
                            info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                            raw_delta = ctypes.c_short((int(info.mouseData) >> 16) & 0xFFFF).value
                            if raw_delta != 0:
                                self.events.append((int(info.pt.x), int(info.pt.y), raw_delta / 120.0))
                                self._notify_gui()
                        elif wp == WM_LBUTTONDOWN:
                            self._lbtn_down = True
                            info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                            self.drag_events.append(("down", int(info.pt.x), int(info.pt.y)))
                        elif wp == WM_LBUTTONUP:
                            if self._lbtn_down:
                                self._lbtn_down = False
                                info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                                self.drag_events.append(("up", int(info.pt.x), int(info.pt.y)))
                                self._notify_gui()
                        elif wp == WM_MOUSEMOVE and self._lbtn_down:
                            info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                            self.drag_events.append(("move", int(info.pt.x), int(info.pt.y)))
                            self._notify_gui()
                    except Exception:
                        pass
                # 무조건 즉시 다음 훅으로 전달 (패스스루 — 입력 차단 절대 없음)
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            self._proc_ref = hook_proc_t(_low_level_proc)
            hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._proc_ref, None, 0)
            if not hook:
                return
            self._hook = int(hook)

            msg = wintypes.MSG()
            while self._running:
                rc = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if rc <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            pass
        finally:
            if self._hook:
                try:
                    ctypes.windll.user32.UnhookWindowsHookEx(wintypes.HHOOK(self._hook))
                except Exception:
                    pass
                self._hook = 0
            self._running = False


def is_passive_tree_bgr(bgr: Optional["np.ndarray"]) -> bool:
    """순수 BGR 이미지(전체 화면 또는 상단 14% 띠)에서 POE2 '패시브 스킬' 창 열림 여부를 판별합니다."""
    if bgr is None or not hasattr(bgr, "ndim") or bgr.ndim != 3:
        return False
    h, w = bgr.shape[:2]
    if w < 100 or h < 16:
        return False

    # 전체 화면(h/w > 0.35)이 들어오면 상단 14% 띠만 잘라 동일 좌표계로 분석
    if float(h) / float(w) > 0.35:
        top = bgr[: max(20, int(h * 0.14)), :]
    else:
        top = bgr
    ih, iw = top.shape[:2]
    if iw < 100 or ih < 16:
        return False

    def _roi_stats(x0f: float, x1f: float, y0f: float, y1f: float) -> Tuple[float, float, float]:
        x0 = max(0, min(iw - 1, int(iw * x0f)))
        x1 = max(x0 + 1, min(iw, int(iw * x1f)))
        y0 = max(0, min(ih - 1, int(ih * y0f / 0.14)))
        y1 = max(y0 + 1, min(ih, int(ih * y1f / 0.14)))
        roi = top[y0:y1, x0:x1]
        b = roi[:, :, 0].astype("int16")
        g = roi[:, :, 1].astype("int16")
        r = roi[:, :, 2].astype("int16")
        gold = float(((r >= 130) & (g >= 95) & (b <= 125) & ((r - b) >= 28)).mean())
        bright_gold = float(((r >= 165) & (g >= 135) & (b <= 145) & ((r - b) >= 30)).mean())
        dark = float(((r <= 55) & (g <= 55) & (b <= 65)).mean())
        return gold, bright_gold, dark

    # 1) 상단 중앙 황금색 '패시브 스킬' 배너 (x: 42~58%, y: 0.0~4.5%)
    c_gold, c_bgold, _ = _roi_stats(0.42, 0.58, 0.00, 0.045)
    if c_gold < 0.08 or c_bgold < 0.06:
        return False

    # 2) 배너 좌우 여백(x: 20~40%, 60~80%)은 황금색이 없어야 함 (전체 폭 밝은 화면·보스바·메뉴 오탐 차단)
    l_gold, _, _ = _roi_stats(0.20, 0.40, 0.00, 0.045)
    rf_gold, _, _ = _roi_stats(0.60, 0.80, 0.00, 0.045)
    if l_gold >= 0.05 or rf_gold >= 0.05:
        return False

    # 3) 배너 바로 아래 어두운 패시브 트리 배경 (x: 42~58%, y: 4.5~11.5%)
    _, _, below_dark = _roi_stats(0.42, 0.58, 0.045, 0.115)
    if below_dark < 0.55:
        return False

    # 4) 우상단 스킬 포인트/검색창 어두운 패널 (x: 85~99%, y: 0.0~12.0%)
    _, _, r_dark = _roi_stats(0.85, 0.99, 0.00, 0.120)
    if r_dark < 0.50:
        return False

    return True


def is_passive_tree_screen_open(poe_rect: Optional[WindowRectInfo]) -> bool:
    """Win32 물리 좌표 상단 14% 띠 캡처(DPI 100~200% 정확)로 POE2 '패시브 스킬' 창 열림 여부를 감지합니다."""
    if not poe_rect or poe_rect.is_minimized or poe_rect.width < 400 or poe_rect.height < 300:
        return False
    try:
        from win_utils import capture_rect_physical_bgr, get_client_rect_physical

        crect = get_client_rect_physical(int(poe_rect.hwnd))
        if crect is not None:
            cx0, cy0, cx1, cy1 = crect
            cw, ch = int(cx1 - cx0), int(cy1 - cy0)
        else:
            cx0, cy0, cw, ch = int(poe_rect.left), int(poe_rect.top), int(poe_rect.width), int(poe_rect.height)
        if cw < 400 or ch < 300:
            return False
        ch_top = max(24, int(round(ch * 0.14)))
        top_bgr = capture_rect_physical_bgr(cx0, cy0, cw, ch_top, max_width=960)
        return is_passive_tree_bgr(top_bgr)
    except Exception:
        return False


def tree_to_screen(
    rx: float,
    ry: float,
    origin_x: float,
    origin_y: float,
    scale: float,
    poe_height: float,
) -> Tuple[float, float]:
    """레인저 원점 기준 상대 좌표 (rx, ry)를 POE2 화면 좌표 (sx, sy)로 변환합니다."""
    factor = float(scale) * (float(poe_height) / 1080.0)
    sx = float(origin_x) + float(rx) * factor
    sy = float(origin_y) + float(ry) * factor
    return sx, sy


def _calc_node_radius_px(kind: str, px_per_tree: float) -> float:
    k = (kind or "small").lower()
    if k == "keystone":
        return max(8.0, 108.0 * px_per_tree)
    if k in ("notable", "jewel"):
        return max(6.2, 74.0 * px_per_tree)
    return max(3.6, 50.0 * px_per_tree)


def detect_allocated_node_ids_from_bgr(
    bgr: Optional[Any],
    screen_pts: Dict[str, Tuple[float, float]],
    nodes_dict: Dict[str, Dict[str, Any]],
    px_per_tree: float,
    threshold: float = 0.14,
    edges: Optional[Iterable[Any]] = None,
) -> Set[str]:
    """패시브 스킬트리 BGR 프레임에서 금색 발광 연결선(edge) + 링/내부 색으로 이미 배운 노드를 정밀 감지합니다."""
    allocated: Set[str] = set()
    for nid in screen_pts:
        nd = nodes_dict.get(nid, {})
        if str(nd.get("kind", "")).lower() in ("start", "origin"):
            allocated.add(nid)

    if bgr is None or not hasattr(bgr, "ndim") or bgr.ndim != 3:
        return allocated
    h, w = bgr.shape[:2]
    if h < 16 or w < 16 or px_per_tree <= 0.0:
        return allocated

    import numpy as np

    # 화면 내 노드들 사이의 인접 엣지 맵 구축 (연결선 금색 발광 판정용)
    vis_adj: Dict[str, List[str]] = {}
    if edges is not None:
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) < 2:
                continue
            u, v = str(edge[0]), str(edge[1])
            if u in screen_pts and v in screen_pts:
                vis_adj.setdefault(u, []).append(v)
                vis_adj.setdefault(v, []).append(u)

    edge_ts = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)

    for nid, (sx, sy) in screen_pts.items():
        if nid in allocated:
            continue

        # 1순위: 인접 이웃과의 연결선 구간(t in [0.25, 0.75] 11점, 5x5 패치)에 금색/크림색 발광 비율 >= 0.65
        best_edge = 0.0
        for nb in vis_adj.get(nid, ()):
            nx, ny = screen_pts[nb]
            hits = 0
            valid_samples = 0
            for t in edge_ts:
                px_i = int(round(sx + (nx - sx) * t))
                py_i = int(round(sy + (ny - sy) * t))
                if px_i < 0 or px_i >= w or py_i < 0 or py_i >= h:
                    continue
                valid_samples += 1
                ex0, ex1 = max(0, px_i - 2), min(w, px_i + 3)
                ey0, ey1 = max(0, py_i - 2), min(h, py_i + 3)
                patch = bgr[ey0:ey1, ex0:ex1]
                pb = patch[:, :, 0].astype(np.int16)
                pg = patch[:, :, 1].astype(np.int16)
                pr = patch[:, :, 2].astype(np.int16)
                if np.any((pr >= 155) & (pg >= 115) & ((pr - pb) >= 35)):
                    hits += 1
            if valid_samples >= 5:
                ratio = float(hits) / float(valid_samples)
                if ratio > best_edge:
                    best_edge = ratio
        if best_edge >= 0.65:
            allocated.add(nid)
            continue

        # 2순위: 노드 링 + 내부 밝기 결합 판정
        nd = nodes_dict.get(nid, {})
        kind = str(nd.get("kind", "small")).lower()
        r = _calc_node_radius_px(kind, float(px_per_tree))
        r_in = r * 0.85
        r_out = r * 1.35
        r_inner_max = r * 0.95
        pad = int(math.ceil(r_out)) + 1
        cx_i, cy_i = int(round(sx)), int(round(sy))
        if cx_i < 0 or cx_i >= w or cy_i < 0 or cy_i >= h:
            continue
        x0 = max(0, cx_i - pad)
        x1 = min(w, cx_i + pad + 1)
        y0 = max(0, cy_i - pad)
        y1 = min(h, cy_i + pad + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        roi = bgr[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist2 = (xx.astype(np.float32) - float(sx)) ** 2 + (yy.astype(np.float32) - float(sy)) ** 2
        ring_mask = (dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)
        ring_count = int(ring_mask.sum())
        if ring_count < 6:
            continue

        b_ch = roi[:, :, 0].astype(np.int16)
        g_ch = roi[:, :, 1].astype(np.int16)
        r_ch = roi[:, :, 2].astype(np.int16)
        gold_old = float((ring_mask & (r_ch >= 150) & (g_ch >= 105) & ((r_ch - b_ch) >= 45)).sum()) / float(ring_count)
        warm_soft = float((ring_mask & (r_ch >= 120) & (g_ch >= 85) & ((r_ch - b_ch) >= 25)).sum()) / float(ring_count)
        inner_mask = dist2 <= r_inner_max * r_inner_max
        inner_count = int(inner_mask.sum())
        bright_inner = (
            float((inner_mask & ((g_ch >= 110) | (r_ch >= 125))).sum()) / float(inner_count)
            if inner_count >= 4
            else 0.0
        )
        if gold_old >= float(threshold) or (warm_soft >= 0.14 and bright_inner >= 0.35):
            allocated.add(nid)

    return allocated


def compute_unallocated_node_order(
    target_ids: Iterable[str],
    allocated_ids: Iterable[str],
    nodes_dict: Dict[str, Dict[str, Any]],
    edges: Iterable[Any],
    next_ids: Optional[Iterable[str]] = None,
    add_ids: Optional[Iterable[str]] = None,
    remove_ids: Optional[Iterable[str]] = None,
    start_node_id: Optional[str] = None,
) -> Dict[str, int]:
    """시작점/이미 배운 노드로부터 실제 게임에서 1칸씩 바로 찍을 수 있는 1-hop 연결 순서(1, 2, 3...)를 계산합니다."""
    target_set: Set[str] = set(str(x) for x in (target_ids or ()))
    alloc_set: Set[str] = set(str(x) for x in (allocated_ids or ()))
    rem_set: Set[str] = set(str(x) for x in (remove_ids or ()))
    next_set: Set[str] = set(str(x) for x in (next_ids or ()))
    add_set: Set[str] = set(str(x) for x in (add_ids or ()))

    if start_node_id and str(start_node_id) in nodes_dict:
        origin_ids: Set[str] = {str(start_node_id)}
    else:
        origin_ids = {
            nid
            for nid, nd in nodes_dict.items()
            if str(nd.get("kind", "")).lower() in ("start", "origin")
        }
        if not origin_ids:
            if "50459" in nodes_dict:
                origin_ids = {"50459"}
            else:
                origin_ids = {
                    nid
                    for nid, nd in nodes_dict.items()
                    if str(nd.get("kind", "")).lower() == "class_start"
                }

    excluded = alloc_set | rem_set | origin_ids
    remaining = [nid for nid in target_set if nid not in excluded and nid in nodes_dict]
    if not remaining:
        return {}

    build_nodes: Set[str] = (target_set | alloc_set | origin_ids) - rem_set
    sub_adj: Dict[str, Set[str]] = {}
    full_adj: Dict[str, Set[str]] = {}
    for edge in edges or ():
        if isinstance(edge, dict):
            u = str(edge.get("u", "") or "")
            v = str(edge.get("v", "") or "")
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            u, v = str(edge[0]), str(edge[1])
        else:
            continue
        if not u or not v or u == v:
            continue
        full_adj.setdefault(u, set()).add(v)
        full_adj.setdefault(v, set()).add(u)
        if u in build_nodes and v in build_nodes:
            sub_adj.setdefault(u, set()).add(v)
            sub_adj.setdefault(v, set()).add(u)

    seeds = alloc_set | origin_ids
    # 1단계: 빌드 경로 서브그래프 내부 BFS로 시작/할당 노드 기준 최단 홉 거리 계산
    dist: Dict[str, int] = {}
    q: deque[str] = deque()
    for s in seeds:
        dist[s] = 0
        q.append(s)

    while q:
        cur = q.popleft()
        cur_d = dist[cur]
        for nxt in sub_adj.get(cur, ()):
            if nxt not in dist:
                dist[nxt] = cur_d + 1
                q.append(nxt)

    # 2단계: 서브그래프에서 단절된 원거리 클러스터가 있으면 전체 그래프 BFS로 폴백(+1000 오프셋)
    unreached = [nid for nid in remaining if nid not in dist]
    if unreached:
        full_dist: Dict[str, int] = {}
        fq: deque[str] = deque()
        for s in seeds:
            full_dist[s] = 0
            fq.append(s)
        while fq:
            cur = fq.popleft()
            cur_d = full_dist[cur]
            for nxt in full_adj.get(cur, ()):
                if nxt not in full_dist:
                    full_dist[nxt] = cur_d + 1
                    fq.append(nxt)
        for nid in unreached:
            if nid in full_dist:
                dist[nid] = 1000 + full_dist[nid]

    def _stage_rank(nid: str) -> int:
        stg = str(nodes_dict.get(nid, {}).get("stage_id", "") or "").lower()
        for idx in range(1, 10):
            if stg.startswith(f"stage{idx}") or stg.startswith(f"stage_{idx}"):
                return idx
        return 99

    # 3단계: 실제 인게임 찍기 순서 보장 — 매 스텝 현재 찍힌 영역(taken)과 1-hop 직접 연결된 후보만 선택!
    taken: Set[str] = set(seeds)
    remaining_set: Set[str] = set(remaining)
    ordered: List[str] = []
    last_picked: Optional[str] = None

    while remaining_set:
        frontier = [nid for nid in remaining_set if bool(sub_adj.get(nid, set()) & taken)]
        if frontier:
            def _frontier_key(nid: str) -> Tuple[int, int, int, int, int, str]:
                nd = nodes_dict.get(nid, {})
                kind = str(nd.get("kind", "small")).lower()
                s_rank = _stage_rank(nid)
                prio_flag = 0 if (nid in add_set or nid in next_set) else 1
                cont_flag = 0 if (last_picked is not None and last_picked in sub_adj.get(nid, set())) else 1
                hop = dist.get(nid, 9999)
                big_flag = 0 if kind in ("notable", "keystone") else 1
                return (s_rank, prio_flag, cont_flag, hop, big_flag, str(nid))

            best = min(frontier, key=_frontier_key)
        else:
            # 단절된 섬이 남아 있으면 전체 그래프 기준 가장 가까운 노드부터 이어서 부여
            best = min(
                remaining_set,
                key=lambda nid: (dist.get(nid, 9999), _stage_rank(nid), str(nid)),
            )

        ordered.append(best)
        taken.add(best)
        remaining_set.remove(best)
        last_picked = best

    return {nid: idx + 1 for idx, nid in enumerate(ordered)}


# 외부 JSON(passive_tree_layout.json / all_passive_coords.json) 미존재 시 내장 폴백 트리
FALLBACK_TREE_LAYOUT: Dict[str, Any] = {
    "nodes": [
        {"id": "ranger_start", "name_ko": "레인저 시작점", "name_en": "Ranger Start", "rx": 0, "ry": 0, "kind": "origin"},
        {"id": "honed_instincts", "name_ko": "연마된 본능", "name_en": "Honed Instincts", "rx": 115, "ry": -55, "kind": "notable"},
        {"id": "flow_like_water", "name_ko": "흐르는 물처럼", "name_en": "Flow Like Water", "rx": 220, "ry": -110, "kind": "notable"},
        {"id": "clean_shot", "name_ko": "깔끔한 사격", "name_en": "Clean Shot", "rx": 145, "ry": 65, "kind": "notable"},
        {"id": "lightning_cluster", "name_ko": "감전/번개 피해", "name_en": "Lightning / Shock Nodes", "rx": 260, "ry": 115, "kind": "notable"},
        {"id": "cold_heart", "name_ko": "혹한의 손길", "name_en": "Heart of Ice", "rx": 310, "ry": -45, "kind": "notable"},
        {"id": "freeze_buildup", "name_ko": "동결 축적", "name_en": "Endless Blizzard", "rx": 410, "ry": -105, "kind": "notable"},
        {"id": "master_fletching", "name_ko": "화살 제작의 대가", "name_en": "Master Fletching", "rx": 340, "ry": 70, "kind": "notable"},
        {"id": "deadly_force", "name_ko": "치명타 확률 & 배율", "name_en": "Deadly Force", "rx": 445, "ry": 35, "kind": "notable"},
        {"id": "subterfuge_mask", "name_ko": "교묘한 가면", "name_en": "Subterfuge Mask", "rx": 290, "ry": -195, "kind": "notable"},
        {"id": "spectral_ward", "name_ko": "스펙트럴 수호", "name_en": "Spectral Ward", "rx": 395, "ry": -220, "kind": "notable"},
    ],
    "edges": [
        ["ranger_start", "honed_instincts"],
        ["honed_instincts", "flow_like_water"],
        ["ranger_start", "clean_shot"],
        ["clean_shot", "lightning_cluster"],
        ["honed_instincts", "cold_heart"],
        ["cold_heart", "freeze_buildup"],
        ["clean_shot", "master_fletching"],
        ["master_fletching", "deadly_force"],
        ["flow_like_water", "subterfuge_mask"],
        ["subterfuge_mask", "spectral_ward"],
    ],
}


def _norm(text: str) -> str:
    return "".join(ch.lower() for ch in (text or "") if ch.isalnum() or "\uac00" <= ch <= "\ud7a3")


def load_passive_tree_layout(data_dir: Path) -> Dict[str, Any]:
    """data/passive_tree_layout.json 및 data/all_passive_coords.json을 유연하게 로드합니다."""
    nodes_by_id: Dict[str, Dict[str, Any]] = {}
    edges: List[Tuple[str, str]] = []
    stage_routes: Dict[str, Any] = {}
    origin_node_id: str = ""

    def _ingest_nodes(raw_nodes: Any) -> None:
        if isinstance(raw_nodes, list):
            for idx, item in enumerate(raw_nodes):
                if not isinstance(item, dict):
                    continue
                nid = str(item.get("id", f"n_{idx}"))
                rx = item.get("rx", item.get("x", 0.0))
                ry = item.get("ry", item.get("y", 0.0))
                nodes_by_id[nid] = {
                    "id": nid,
                    "name_ko": str(item.get("name_ko", item.get("name", nid))),
                    "name_en": str(item.get("name_en", item.get("en", ""))),
                    "rx": float(rx),
                    "ry": float(ry),
                    "kind": str(item.get("kind", item.get("type", "small"))),
                    "stage_id": str(item.get("stage_id", "") or ""),
                }
        elif isinstance(raw_nodes, dict):
            for nid, item in raw_nodes.items():
                if not isinstance(item, dict):
                    continue
                rx = item.get("rx", item.get("x", 0.0))
                ry = item.get("ry", item.get("y", 0.0))
                nodes_by_id[str(nid)] = {
                    "id": str(nid),
                    "name_ko": str(item.get("name_ko", item.get("name", nid))),
                    "name_en": str(item.get("name_en", item.get("en", ""))),
                    "rx": float(rx),
                    "ry": float(ry),
                    "kind": str(item.get("kind", item.get("type", "small"))),
                    "stage_id": str(item.get("stage_id", "") or ""),
                }

    def _ingest_edges(raw_edges: Any) -> None:
        if not isinstance(raw_edges, list):
            return
        for e in raw_edges:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                edges.append((str(e[0]), str(e[1])))
            elif isinstance(e, dict):
                a = e.get("from", e.get("source", e.get("a")))
                b = e.get("to", e.get("target", e.get("b")))
                if a is not None and b is not None:
                    edges.append((str(a), str(b)))

    loaded_any = False
    for fname in ("all_passive_coords.json", "passive_tree_layout.json"):
        fpath = data_dir / fname
        if not fpath.is_file():
            continue
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                raw_origin = str(raw.get("origin_node_id", "") or "").strip()
                if raw_origin:
                    origin_node_id = raw_origin
                if "nodes" in raw:
                    _ingest_nodes(raw["nodes"])
                    loaded_any = True
                if "edges" in raw:
                    _ingest_edges(raw["edges"])
                if "stage_overlays" in raw and isinstance(raw["stage_overlays"], dict):
                    stage_routes.update(raw["stage_overlays"])
                elif "stages" in raw and isinstance(raw["stages"], dict):
                    stage_routes.update(raw["stages"])
                elif "stage_routes" in raw and isinstance(raw["stage_routes"], dict):
                    stage_routes.update(raw["stage_routes"])
        except Exception:
            continue

    if not loaded_any or not nodes_by_id:
        _ingest_nodes(FALLBACK_TREE_LAYOUT["nodes"])
        _ingest_edges(FALLBACK_TREE_LAYOUT["edges"])

    if not origin_node_id and "50459" in nodes_by_id:
        origin_node_id = "50459"

    unique_edges = list(dict.fromkeys(edges))
    return {
        "nodes": nodes_by_id,
        "edges": unique_edges,
        "stage_routes": stage_routes,
        "origin_node_id": origin_node_id,
        "from_external": loaded_any,
    }


class PassiveTreeOverlayCanvas(QtWidgets.QWidget):
    """POE2 창 위에 투명하게 겹쳐 패시브 경로·리스펙 노드를 그리는 클릭통과 캔버스."""

    calibration_saved = QtCore.Signal(dict)
    zoom_factor_learned = QtCore.Signal(float)
    closed_by_user = QtCore.Signal()
    _vision_ready = QtCore.Signal(int, object, float, float, object)  # (gen, tf, img_w, img_h, thumb_gray)
    _mouse_hook_ping = QtCore.Signal()

    def __init__(self, data_dir: Path, calibration: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.layout_data = load_passive_tree_layout(data_dir)

        cal = calibration or {}
        self.origin_dx: float = float(cal.get("dx", 0.0))
        self.origin_dy: float = float(cal.get("dy", 0.0))
        raw_scale = float(cal.get("scale", DEFAULT_SCALE))
        # 구버전 잔재(< 0.12, 예: 0.045) 또는 구 기본값(1.0, dx=0, dy=0)이면 실측 기본 스케일(0.27)로 보정
        if raw_scale < MIN_VALID_SCALE or (
            abs(raw_scale - 1.0) < 1e-6 and self.origin_dx == 0.0 and self.origin_dy == 0.0
        ):
            raw_scale = DEFAULT_SCALE
        self.scale: float = raw_scale

        # 실시간 패닝/줌 동기화 오프셋 (패시브 창 새로 열릴 때마다 0/1.0 리셋)
        self._live_pan_x: float = 0.0
        self._live_pan_y: float = 0.0
        self._live_zoom_mul: float = 1.0
        self.zoom_factor: float = float(cal.get("zoom_factor", 1.12))
        if not (1.03 <= self.zoom_factor <= 1.35):
            self.zoom_factor = 1.12
        self.min_scale: float = float(cal.get("min_scale", DEFAULT_MIN_SCALE))
        self.max_scale: float = float(cal.get("max_scale", DEFAULT_MAX_SCALE))
        self._ticks_since_vision: float = 0.0
        self._raw_ticks_since_vision: float = 0.0
        self._last_vision_scale: Optional[float] = None
        self._last_vision_tf: Any = None
        self._vision_tracker: Any = None
        self._vision_busy: bool = False
        self._vision_status_text: str = ""
        # 정지 시에만 비전 정합 후 표시 (이동·스크롤·줌 중에는 즉시 숨김 + 구 잠금 좌표 완전 초기화)
        self._is_moving: bool = False
        self._needs_vision_relock: bool = True
        self._vision_gen: int = 0
        self._last_input_motion_ts: float = 0.0
        self._last_small_gray: Any = None
        self._last_pc_gray: Any = None
        self._last_pc_ts: float = 0.0
        self._locked_thumb: Any = None
        self._last_diff_check_ts: float = 0.0
        self._frame_diff_threshold: float = 1.8
        # 전용 백그라운드 비전 워커 (최신 1개 프레임만 큐잉, 이전 요청 자동 드롭)
        self._vision_lock = threading.Lock()
        self._vision_event = threading.Event()
        self._vision_stop = False
        self._pending_vision_job: Optional[Tuple[int, Any, float, float, Any]] = None
        self._vision_worker_thread = threading.Thread(target=self._vision_worker_loop, daemon=True)
        self._vision_worker_thread.start()
        # DWM 합성 1프레임 지연 상쇄용 속도 선행 보정 (렌더링 전용, 정지 시 즉시 0 리셋)
        self._vel_x: float = 0.0
        self._vel_y: float = 0.0
        self._lead_x: float = 0.0
        self._lead_y: float = 0.0
        # 부동소수점 앵커 기반 1:1 드래그 + 5px 데드존 + 32ms Closed-Loop 오차 보정 상태
        self._drag_deadzone_px: float = 5.0
        self._drag_down_phys: Optional[Tuple[int, int]] = None
        self._drag_origin_phys: Optional[Tuple[int, int]] = None
        self._drag_anchor_pan: Tuple[float, float] = (0.0, 0.0)
        self._drag_active: bool = False
        self._drag_pred_ref_pan: Tuple[float, float] = (0.0, 0.0)
        self._last_drag_pc_gray: Any = None
        self._last_drag_pc_ts: float = 0.0
        self._pan_last_cursor: Optional[Tuple[int, int]] = None
        self._prev_lbtn_down: bool = False
        self._drag_blocked_on_node: bool = False
        self._last_screen_pts: Dict[str, Tuple[float, float]] = {}
        self._detected_allocated_ids: Set[str] = set()
        self._last_poe_rect: Optional[WindowRectInfo] = None
        self._last_sync_ts: float = time.monotonic()
        self._wheel_listener = _ReadOnlyWheelListener(on_event=self._mouse_hook_ping.emit)
        self.quick_bar = PassiveQuickSearchBar(on_reset_view=self.reset_live_view)
        self._vision_ready.connect(self._on_vision_ready)
        self._mouse_hook_ping.connect(
            self._on_mouse_hook_immediate, QtCore.Qt.ConnectionType.QueuedConnection
        )

        self.show_bg_tree: bool = True
        self.calibration_mode: bool = False
        self._drag_last: Optional[QtCore.QPointF] = None
        self._pulse_phase: float = 0.0

        # 현재 단계 하이라이트 대상 노드 ID 집합
        self.stage_title: str = ""
        self.taken_ids: set[str] = set()
        self.next_ids: set[str] = set()
        self.remove_ids: set[str] = set()
        self.add_ids: set[str] = set()

        self._setup_window()
        self._build_calibration_hud()

        self._pulse_timer = QtCore.QTimer(self)
        self._pulse_timer.timeout.connect(self._tick_pulse)
        self._pulse_timer.start(80)

        # 60fps(16ms) 실시간 하이브리드 추적 타이머 (드래그·휠 즉시 반영 + 가장자리/관성 phaseCorrelate)
        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.timeout.connect(self._poll_motion_and_settle)
        self._sync_timer.start(16)

        # 이동 정지 후 80ms 시점 무깜빡임 백그라운드 미세 스냅 타이머
        self._settle_timer = QtCore.QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.timeout.connect(self._on_motion_settled)

        self._alloc_rescan_timer = QtCore.QTimer(self)
        self._alloc_rescan_timer.timeout.connect(self._rescan_visible_allocations)

    def _setup_window(self) -> None:
        self.setWindowTitle("POE2 패시브 트리 투명 오버레이")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setGeometry(0, 0, 1920, 1080)

    def _build_calibration_hud(self) -> None:
        self.cal_bar = QtWidgets.QFrame(self)
        self.cal_bar.setStyleSheet(
            "QFrame { background-color: rgba(13, 20, 32, 235); border: 1.5px solid #5FD3FF; border-radius: 8px; }"
            "QLabel { color: #E6F6FF; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; }"
            "QPushButton { background-color: #1D3B54; color: #FFFFFF; border: 1px solid #5FD3FF; "
            "border-radius: 5px; padding: 4px 10px; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; }"
            "QPushButton:hover { background-color: #295273; }"
        )
        lay = QtWidgets.QHBoxLayout(self.cal_bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)

        self.lbl_cal_info = QtWidgets.QLabel(
            "🎯 좌표 맞추기 모드 — 드래그: 원점 이동 | 마우스 휠: 줌 조절"
        )
        lay.addWidget(self.lbl_cal_info)

        btn_reset = QtWidgets.QPushButton("초기화")
        btn_reset.clicked.connect(self._reset_calibration)
        lay.addWidget(btn_reset)

        btn_bg = QtWidgets.QPushButton("배경 트리 토글")
        btn_bg.clicked.connect(self._toggle_bg_tree)
        lay.addWidget(btn_bg)

        btn_save = QtWidgets.QPushButton("저장 및 잠금 (Alt+P)")
        btn_save.setStyleSheet(
            "background-color: #185B4A; border: 1px solid #4CE0B3; color: #FFFFFF; padding: 4px 12px; border-radius: 5px;"
        )
        btn_save.clicked.connect(lambda: self.set_calibration_mode(False, save=True))
        lay.addWidget(btn_save)

        self.cal_bar.adjustSize()
        self.cal_bar.setVisible(False)

    def reload_layout(self) -> None:
        self.layout_data = load_passive_tree_layout(self.data_dir)
        self.update()

    def sync_to_target_rect(self, poe_rect: Optional[WindowRectInfo]) -> None:
        self._last_poe_rect = poe_rect
        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 200 and poe_rect.height >= 200:
            hwnd = int(self.winId())
            cur = get_window_rect_physical(hwnd)
            target = (poe_rect.left, poe_rect.top, poe_rect.right, poe_rect.bottom)
            if cur != target:
                if not set_window_rect_physical(hwnd, poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height):
                    self.setGeometry(poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height)
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            if screen:
                g = screen.geometry()
                if self.geometry() != g:
                    self.setGeometry(g)
        self._position_cal_bar()
        if self.quick_bar.isVisible():
            self.quick_bar.sync_position(poe_rect)

    def _position_cal_bar(self) -> None:
        self.cal_bar.adjustSize()
        x = max(12, (self.width() - self.cal_bar.width()) // 2)
        self.cal_bar.move(x, 18)

    def set_stage_highlights(
        self,
        stage: Dict[str, Any],
        checked_names: Optional[set[str]] = None,
    ) -> None:
        """현재 패시브 단계(passive_progression.json)를 캔버스 노드에 매칭합니다."""
        self.stage_title = str(stage.get("title", ""))
        self.taken_ids.clear()
        self.next_ids.clear()
        self.remove_ids.clear()
        self.add_ids.clear()

        nodes = self.layout_data.get("nodes", {})
        checked_norm = {_norm(x) for x in (checked_names or set())}

        stage_id = str(stage.get("id", ""))
        route_cfg = self.layout_data.get("stage_routes", {}).get(stage_id)
        if isinstance(route_cfg, dict):
            self.taken_ids.update(str(x) for x in route_cfg.get("taken", []) if str(x) in nodes)
            self.taken_ids.update(str(x) for x in route_cfg.get("active_path", []) if str(x) in nodes)
            self.next_ids.update(str(x) for x in route_cfg.get("take_next", []) if str(x) in nodes)
            self.next_ids.update(str(x) for x in route_cfg.get("next_nodes", []) if str(x) in nodes)
            self.remove_ids.update(str(x) for x in route_cfg.get("respec_remove", []) if str(x) in nodes)
            self.add_ids.update(str(x) for x in route_cfg.get("respec_add", []) if str(x) in nodes)
            for nid in list(self.next_ids):
                nd = nodes.get(nid, {})
                if _norm(nd.get("name_ko", "")) in checked_norm or _norm(nd.get("name_en", "")) in checked_norm:
                    self.next_ids.discard(nid)
                    self.taken_ids.add(nid)
            self.next_ids -= self.remove_ids
            self.add_ids -= self.remove_ids
        else:
            def _match_node_list(items: List[Dict[str, Any]]) -> List[str]:
                found: List[str] = []
                for it in items:
                    ko = _norm(it.get("name_ko", ""))
                    en = _norm(it.get("name_en", ""))
                    matched_id: Optional[str] = None
                    for nid, nd in nodes.items():
                        nko = _norm(nd.get("name_ko", ""))
                        nen = _norm(nd.get("name_en", ""))
                        if (ko and nko and ko == nko) or (en and nen and en == nen):
                            matched_id = nid
                            break
                    if matched_id is None:
                        for nid, nd in nodes.items():
                            nko = _norm(nd.get("name_ko", ""))
                            nen = _norm(nd.get("name_en", ""))
                            if (ko and nko and (ko in nko or nko in ko)) or (en and nen and (en in nen or nen in en)):
                                matched_id = nid
                                break
                    if matched_id is not None:
                        found.append(matched_id)
                return found

            for nid in _match_node_list(stage.get("take_next", [])):
                nd = nodes.get(nid, {})
                if _norm(nd.get("name_ko", "")) in checked_norm or _norm(nd.get("name_en", "")) in checked_norm:
                    self.taken_ids.add(nid)
                else:
                    self.next_ids.add(nid)

            for nid in _match_node_list(stage.get("respec_remove", [])):
                self.remove_ids.add(nid)

            for nid in _match_node_list(stage.get("respec_add", [])):
                self.add_ids.add(nid)

        origin_id = str(self.layout_data.get("origin_node_id", "") or "")
        if origin_id and origin_id in nodes:
            self.taken_ids.add(origin_id)
            self.remove_ids.discard(origin_id)
        else:
            for nid, nd in nodes.items():
                if nd.get("kind") == "origin" or "start" in nid.lower():
                    self.taken_ids.add(nid)

        # 클릭 가능한 원클릭 검색 복사 바에 현재 단계 다음 노드·리스펙 노드 반영
        next_chip_names: List[str] = []
        for it in stage.get("take_next", []):
            nko = str(it.get("name_ko", "")).strip()
            nen = str(it.get("name_en", "")).strip()
            if _norm(nko) not in checked_norm and _norm(nen) not in checked_norm:
                next_chip_names.append(nko or nen)
        rem_chip_names = [str(it.get("name_ko") or it.get("name_en") or "").strip() for it in stage.get("respec_remove", [])]
        add_chip_names = [str(it.get("name_ko") or it.get("name_en") or "").strip() for it in stage.get("respec_add", [])]
        self.quick_bar.set_nodes(next_chip_names, rem_chip_names, add_chip_names)
        if self.quick_bar.isVisible():
            self.quick_bar.sync_position(self._last_poe_rect)

        self.update()

    def reset_live_view(self) -> None:
        """'↺ 다시 맞추기' 클릭 시 기본값으로 헛그리지 않고 즉시 현재 정지 화면을 비전 재정렬합니다."""
        self._pan_last_cursor = None
        self._settle_timer.stop()
        self._alloc_rescan_timer.stop()
        self._detected_allocated_ids.clear()
        self._vision_gen += 1
        self._last_vision_tf = None
        self._is_moving = False
        self._needs_vision_relock = True
        self._last_small_gray = None
        self._last_pc_gray = None
        self._locked_thumb = None
        self._reset_velocity_lead()
        self._wheel_listener.drain_drag()
        self.quick_bar.set_vision_locked(False)
        self.update()
        if self.isVisible() and not self.calibration_mode:
            self._trigger_vision_sync()

    def open_overlay(self, poe_rect: Optional[WindowRectInfo], calibrate: bool = False) -> None:
        was_visible = self.isVisible()
        self.sync_to_target_rect(poe_rect)
        if not was_visible:
            self._live_pan_x = 0.0
            self._live_pan_y = 0.0
            self._live_zoom_mul = 1.0
            self._ticks_since_vision = 0.0
            self._raw_ticks_since_vision = 0.0
            self._last_vision_scale = None
            self._last_vision_tf = None
            self._vision_status_text = ""
            self._vision_gen += 1
            self._is_moving = False
            self._needs_vision_relock = True
            self._last_input_motion_ts = 0.0
            self._last_small_gray = None
            self._locked_thumb = None
            self._last_diff_check_ts = 0.0
            self._pan_last_cursor = None
            self._last_sync_ts = time.monotonic()
            self._wheel_listener.drain()
            self._wheel_listener.start()
            self._settle_timer.start(80)
            self._alloc_rescan_timer.start(900)
        self.show()
        self.raise_()
        self.set_calibration_mode(calibrate, save=False)
        set_exclude_from_capture(int(self.winId()), True)
        self.quick_bar.set_vision_locked(False)
        self.quick_bar.show()
        set_exclude_from_capture(int(self.quick_bar.winId()), True)
        self.quick_bar.sync_position(poe_rect)

    def close_overlay(self) -> None:
        self.calibration_mode = False
        self.cal_bar.setVisible(False)
        self._settle_timer.stop()
        self._alloc_rescan_timer.stop()
        self._detected_allocated_ids.clear()
        self._vision_gen += 1
        self._is_moving = False
        self._needs_vision_relock = True
        self._last_vision_tf = None
        self._last_small_gray = None
        self._last_pc_gray = None
        self._locked_thumb = None
        self._reset_velocity_lead()
        self._wheel_listener.drain_drag()
        self._pan_last_cursor = None
        self._wheel_listener.drain()
        self.quick_bar.hide()
        self.hide()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._vision_stop = True
        self._vision_event.set()
        self._wheel_listener.stop()
        self.quick_bar.close()
        super().closeEvent(event)

    def set_calibration_mode(self, enabled: bool, save: bool = False) -> None:
        self.calibration_mode = enabled
        self.cal_bar.setVisible(enabled)
        self._position_cal_bar()
        # 정렬 모드일 때는 클릭 가능, 평소에는 완전 클릭 통과!
        set_window_click_through(int(self.winId()), not enabled)
        if save:
            self.calibration_saved.emit(
                {
                    "dx": round(self.origin_dx, 1),
                    "dy": round(self.origin_dy, 1),
                    "scale": round(self.scale, 3),
                    "zoom_factor": round(self.zoom_factor, 4),
                }
            )
        self.update()

    def _reset_calibration(self) -> None:
        self.origin_dx = 0.0
        self.origin_dy = 0.0
        self.scale = DEFAULT_SCALE
        self._live_pan_x = 0.0
        self._live_pan_y = 0.0
        self._live_zoom_mul = 1.0
        self.update()

    def _toggle_bg_tree(self) -> None:
        self.show_bg_tree = not self.show_bg_tree
        self.update()

    def _tick_pulse(self) -> None:
        if self.isVisible() and (self._last_vision_tf is not None or self.calibration_mode):
            self._pulse_phase = (self._pulse_phase + 0.16) % (2.0 * math.pi)
            self.update()

    def _mark_moving(self, settle_ms: int = 80) -> None:
        """이동 입력 감지 시 기존 잠금 좌표를 유지한 채(무숨김!) 정지 후 미세 스냅 타이머만 리셋합니다."""
        self._is_moving = True
        self._needs_vision_relock = True
        self._vision_gen += 1
        self._settle_timer.start(settle_ms)

    def _reset_drag_state(self) -> None:
        self._drag_down_phys = None
        self._drag_origin_phys = None
        self._drag_active = False
        self._last_drag_pc_gray = None
        self._pan_last_cursor = None
        self._prev_lbtn_down = False
        self._drag_blocked_on_node = False

    def _reset_velocity_lead(self) -> None:
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._lead_x = 0.0
        self._lead_y = 0.0

    def _on_motion_settled(self) -> None:
        """화면 이동이 멈춘 직후(80ms) 선행 보정을 즉시 0으로 리셋하고 백그라운드 비전 미세 스냅을 1회 실행합니다."""
        self._is_moving = False
        self._last_pc_gray = None
        self._last_drag_pc_gray = None
        had_lead = (self._lead_x != 0.0) or (self._lead_y != 0.0)
        self._reset_velocity_lead()
        if had_lead and self.isVisible():
            self.repaint()
        if not self.isVisible() or self.calibration_mode:
            return
        if self._needs_vision_relock:
            self._trigger_vision_sync()

    def _on_mouse_hook_immediate(self) -> None:
        """WH_MOUSE_LL 드래그·휠 이벤트를 0ms 즉시 반영합니다 (앵커 1:1 드래그 · 데드존 5px · 선행 보정 0 고정)."""
        if not IS_WINDOWS or not self.isVisible() or self.calibration_mode:
            self._wheel_listener.drain_drag()
            self._wheel_listener.drain()
            return
        phys = get_window_rect_physical(int(self.winId()))
        if phys is None:
            return
        cl, ct, cr, cb = phys
        phys_w = max(1.0, float(cr - cl))
        phys_h = max(1.0, float(cb - ct))
        scale_x = float(self.width()) / phys_w
        scale_y = float(self.height()) / phys_h
        now = time.monotonic()
        changed = False
        input_moving = False

        # 1) 0ms 좌클릭 드래그: 부동소수점 앵커 + 5px 물리 데드존 + 선행 보정(lead) 0 고정!
        drag_evs = self._wheel_listener.drain_drag()
        for kind, px, py in drag_evs:
            if kind == "down":
                if cl <= px <= cr and ct <= py <= cb:
                    local_cx = (px - cl) * scale_x
                    local_cy = (py - ct) * scale_y
                    eff_s = max(0.05, self.scale * self._live_zoom_mul)
                    hit_r = max(14.0, min(32.0, 48.0 * eff_s * (self.height() / 1080.0)))
                    self._drag_blocked_on_node = is_point_on_passive_node(
                        local_cx, local_cy, self._last_screen_pts, hit_radius_px=hit_r
                    )
                    self._drag_down_phys = (px, py)
                    self._drag_origin_phys = None
                    self._drag_active = False
                    self._last_drag_pc_gray = None
                    self._drag_anchor_pan = (self._live_pan_x, self._live_pan_y)
                    self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)
                    self._pan_last_cursor = (px, py)
                    self._prev_lbtn_down = True
                    self._reset_velocity_lead()
                else:
                    self._reset_drag_state()
            elif kind == "up":
                self._reset_drag_state()
                if self._lead_x != 0.0 or self._lead_y != 0.0:
                    self._reset_velocity_lead()
                    changed = True
            elif kind == "move":
                if cl <= px <= cr and ct <= py <= cb and not self._drag_blocked_on_node:
                    if self._drag_down_phys is None:
                        self._drag_down_phys = (px, py)
                        self._drag_anchor_pan = (self._live_pan_x, self._live_pan_y)
                        self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)
                    if not self._drag_active:
                        dist_phys = math.hypot(px - self._drag_down_phys[0], py - self._drag_down_phys[1])
                        if dist_phys >= self._drag_deadzone_px:
                            self._drag_active = True
                            self._drag_origin_phys = (px, py)
                            self._drag_anchor_pan = (self._live_pan_x, self._live_pan_y)
                            self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)
                            self._last_drag_pc_gray = None
                            self._last_drag_pc_ts = 0.0
                    if self._drag_active and self._drag_origin_phys is not None:
                        input_moving = True
                        self._reset_velocity_lead()
                        if self._last_vision_tf is not None:
                            new_px, new_py = compute_anchor_drag_pan(
                                self._drag_anchor_pan[0],
                                self._drag_anchor_pan[1],
                                self._drag_origin_phys[0],
                                self._drag_origin_phys[1],
                                px,
                                py,
                                phys_w,
                                phys_h,
                                float(self.width()),
                                float(self.height()),
                            )
                            if new_px != self._live_pan_x or new_py != self._live_pan_y:
                                self._live_pan_x = new_px
                                self._live_pan_y = new_py
                                changed = True
                    self._pan_last_cursor = (px, py)

        # 2) 0ms 휠 줌 이벤트 처리
        wheel_events = self._wheel_listener.drain()
        if wheel_events:
            base_ox = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx
            base_oy = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy
            eff_ox = base_ox + self._live_pan_x
            eff_oy = base_oy + self._live_pan_y
            eff_scale = max(0.05, self.scale * self._live_zoom_mul)
            w_changed = False
            for wx, wy, steps in wheel_events:
                if cl <= wx <= cr and ct <= wy <= cb and steps != 0:
                    cx = (wx - cl) * scale_x
                    cy = (wy - ct) * scale_y
                    prev_s_step = eff_scale
                    eff_ox, eff_oy, eff_scale = apply_cursor_zoom(
                        eff_ox,
                        eff_oy,
                        eff_scale,
                        cx,
                        cy,
                        steps,
                        zoom_factor=self.zoom_factor,
                        min_scale=self.min_scale,
                        max_scale=self.max_scale,
                    )
                    self._raw_ticks_since_vision += steps
                    if abs(eff_scale - prev_s_step) > 1e-6:
                        self._ticks_since_vision += steps
                        input_moving = True
                        w_changed = True
            if w_changed:
                self._live_pan_x = eff_ox - base_ox
                self._live_pan_y = eff_oy - base_oy
                self._live_zoom_mul = eff_scale / max(0.01, self.scale)
                self._reset_velocity_lead()
                changed = True

        if input_moving:
            self._last_input_motion_ts = now
            self._mark_moving(settle_ms=80)

        if changed:
            self.repaint()

    @staticmethod
    def _bgr_to_pc_gray(bgr: Any) -> Any:
        """phaseCorrelate 실측 변위용 중앙 패시브 영역(320x180 -> x:20~85%, y:12~78%) float32 그레이스케일."""
        import cv2
        import numpy as np

        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return gray[22:140, 64:272].copy()

    def _capture_pc_gray(self, poe_rect: WindowRectInfo) -> Optional[Any]:
        try:
            bgr = capture_rect_physical_bgr(
                poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height, max_width=320
            )
            if bgr is not None:
                return self._bgr_to_pc_gray(bgr)
        except Exception:
            pass
        return None

    @staticmethod
    def _bgr_to_small_gray(bgr: Any) -> Any:
        """채팅창(좌하단)·생명력/마나 오브(하단 양쪽)·상단 바를 제외한 중앙 패시브 영역(x:20~85%, y:12~78%)만 추출."""
        import cv2

        small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray[11:70, 32:136].copy()

    def _capture_small_gray(self, poe_rect: WindowRectInfo) -> Optional[Any]:
        """프레임 차분(화면 이동 여부) 판별용 초경량 중앙 패시브 영역 그레이스케일 캡처."""
        try:
            # 1차: Win32 GDI 물리 픽셀 StretchBlt (150% DPI 멀티모니터 100% 정확 + 초고속)
            bgr = capture_rect_physical_bgr(
                poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height, max_width=160
            )
            if bgr is not None:
                return self._bgr_to_small_gray(bgr)

            import cv2
            import numpy as np

            screens = QtGui.QGuiApplication.screens()
            if not screens:
                return None
            best_scr = QtGui.QGuiApplication.primaryScreen() or screens[0]
            cx = (poe_rect.left + poe_rect.right) // 2
            cy = (poe_rect.top + poe_rect.bottom) // 2
            for scr in screens:
                dpr = scr.devicePixelRatio()
                g = scr.geometry()
                if g.left() <= cx <= g.left() + int(round(g.width() * dpr)) and g.top() <= cy <= g.top() + int(
                    round(g.height() * dpr)
                ):
                    best_scr = scr
                    break
            dpr = best_scr.devicePixelRatio()
            sg = best_scr.geometry()
            lx = int(round((poe_rect.left - sg.left()) / dpr))
            ly = int(round((poe_rect.top - sg.top()) / dpr))
            lw = max(10, int(round(poe_rect.width / dpr)))
            lh = max(10, int(round(poe_rect.height / dpr)))
            pm = best_scr.grabWindow(0, lx, ly, lw, lh)
            if pm.isNull():
                return None
            qimg = pm.toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
            qw, qh = qimg.width(), qimg.height()
            bpl = qimg.bytesPerLine()
            raw = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((qh, bpl))
            rgba = raw[:, : qw * 4].reshape((qh, qw, 4))
            small = cv2.resize(rgba, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_RGBA2GRAY)
            return gray[11:70, 32:136].copy()
        except Exception:
            return None

    def _evaluate_motion_tick(
        self,
        now: float,
        input_moving: bool,
        curr_gray: Any = None,
        pc_gray: Any = None,
    ) -> bool:
        """입력 게이트 + phaseCorrelate 1:1 실측 변위 + 관성 추적을 종합해 실시간 이동을 갱신합니다."""
        moving_detected = bool(input_moving)
        if input_moving:
            self._last_input_motion_ts = now

        # 관성 구간(0.4초 이내) 또는 이동 중일 때만 phaseCorrelate 실측 변위 반영 (정지 잠금 시 완전 차단!)
        if (
            pc_gray is not None
            and self._last_vision_tf is not None
            and should_check_frame_diff(
                is_locked=True,
                is_moving=self._is_moving,
                seconds_since_input=now - self._last_input_motion_ts,
                inertia_window_sec=0.4,
            )
        ):
            if self._last_pc_gray is not None:
                sx_ratio = float(self.width()) / 320.0
                sy_ratio = float(self.height()) / 180.0
                sdx, sdy, _ = estimate_frame_shift_px(
                    self._last_pc_gray,
                    pc_gray,
                    scale_x=sx_ratio,
                    scale_y=sy_ratio,
                )
                if sdx != 0.0 or sdy != 0.0:
                    self._live_pan_x += sdx
                    self._live_pan_y += sdy
                    self._vel_x, self._vel_y, self._lead_x, self._lead_y = compute_velocity_lead(
                        self._vel_x, self._vel_y, sdx, sdy, is_moving=True
                    )
                    moving_detected = True
                    self.repaint()
                elif self._lead_x != 0.0 or self._lead_y != 0.0:
                    self._reset_velocity_lead()
                    self.repaint()
            self._last_pc_gray = pc_gray
        elif (
            not moving_detected
            and curr_gray is not None
            and should_check_frame_diff(
                is_locked=self._last_vision_tf is not None,
                is_moving=self._is_moving,
                seconds_since_input=now - self._last_input_motion_ts,
                inertia_window_sec=0.4,
            )
        ):
            q_th = 3.0 if self._last_vision_tf is not None else 2.2
            if self._last_small_gray is not None:
                if detect_camera_motion(self._last_small_gray, curr_gray, quad_threshold=q_th, min_changed_quads=3):
                    moving_detected = True
            if not moving_detected and self._locked_thumb is not None:
                if detect_camera_motion(self._locked_thumb, curr_gray, quad_threshold=q_th, min_changed_quads=3):
                    moving_detected = True
            self._last_small_gray = curr_gray

        if moving_detected:
            self._mark_moving(settle_ms=80)
        return moving_detected

    def _poll_motion_and_settle(self) -> None:
        """60fps 실시간 하이브리드 추적(드래그·휠 즉시 반영 + 가장자리/방향키/관성 phaseCorrelate) + 정지 시 미세 스냅."""
        now = time.monotonic()
        self._last_sync_ts = now

        if not self.isVisible() or self.calibration_mode:
            self._pan_last_cursor = None
            self._wheel_listener.drain()
            return

        phys = get_window_rect_physical(int(self.winId())) if IS_WINDOWS else None
        dpr = max(1.0, float(self.devicePixelRatioF()))
        input_moving = False
        need_pc_shift = False
        changed = False
        is_dragging = False

        # 1) 4종 이동 입력 감지 + 잠금 중 60fps 즉시 좌표 반영
        if IS_WINDOWS and phys is not None:
            cl, ct, cr, cb = phys
            try:
                user32 = ctypes.windll.user32
                lbtn_down = bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
                pt = wintypes.POINT()
                has_cursor = bool(user32.GetCursorPos(ctypes.byref(pt)))
                poe_fg = bool(
                    self._last_poe_rect is not None
                    and not self._last_poe_rect.is_minimized
                    and int(user32.GetForegroundWindow()) == int(self._last_poe_rect.hwnd)
                )
                if lbtn_down and has_cursor:
                    px, py = int(pt.x), int(pt.y)
                    phys_w = max(1.0, float(cr - cl))
                    phys_h = max(1.0, float(cb - ct))
                    sx_ratio = float(self.width()) / phys_w
                    sy_ratio = float(self.height()) / phys_h
                    if cl <= px <= cr and ct <= py <= cb:
                        if not self._prev_lbtn_down:
                            local_cx = (px - cl) * sx_ratio
                            local_cy = (py - ct) * sy_ratio
                            eff_s = max(0.05, self.scale * self._live_zoom_mul)
                            hit_r = max(14.0, min(32.0, 48.0 * eff_s * (self.height() / 1080.0)))
                            self._drag_blocked_on_node = is_point_on_passive_node(
                                local_cx, local_cy, self._last_screen_pts, hit_radius_px=hit_r
                            )
                            self._drag_down_phys = (px, py)
                            self._drag_origin_phys = None
                            self._drag_active = False
                            self._last_drag_pc_gray = None
                            self._drag_anchor_pan = (self._live_pan_x, self._live_pan_y)
                            self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)
                        if not self._drag_blocked_on_node and self._drag_down_phys is not None:
                            if not self._drag_active:
                                if math.hypot(px - self._drag_down_phys[0], py - self._drag_down_phys[1]) >= self._drag_deadzone_px:
                                    self._drag_active = True
                                    self._drag_origin_phys = (px, py)
                                    self._drag_anchor_pan = (self._live_pan_x, self._live_pan_y)
                                    self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)
                                    self._last_drag_pc_gray = None
                                    self._last_drag_pc_ts = 0.0
                            if self._drag_active and self._drag_origin_phys is not None:
                                is_dragging = True
                                input_moving = True
                                self._reset_velocity_lead()
                                if self._last_vision_tf is not None:
                                    new_px, new_py = compute_anchor_drag_pan(
                                        self._drag_anchor_pan[0],
                                        self._drag_anchor_pan[1],
                                        self._drag_origin_phys[0],
                                        self._drag_origin_phys[1],
                                        px,
                                        py,
                                        phys_w,
                                        phys_h,
                                        float(self.width()),
                                        float(self.height()),
                                    )
                                    if new_px != self._live_pan_x or new_py != self._live_pan_y:
                                        self._live_pan_x = new_px
                                        self._live_pan_y = new_py
                                        changed = True
                        self._pan_last_cursor = (px, py)
                    else:
                        self._reset_drag_state()
                else:
                    self._reset_drag_state()
                    if has_cursor and poe_fg and self._last_poe_rect is not None:
                        # 타이틀바(45px)·테두리(11px)를 제외한 실제 게임 클라이언트 영역 물리 좌표 기준 48px 마진 검사!
                        c_rect = get_client_rect_physical(int(self._last_poe_rect.hwnd)) or self._last_poe_rect
                        c_pos = get_cursor_pos_physical() or (int(pt.x), int(pt.y))
                        edx, edy = compute_edge_scroll_delta(c_pos[0], c_pos[1], c_rect, 0.016, margin_px=48)
                        if edx != 0.0 or edy != 0.0:
                            input_moving = True
                            need_pc_shift = True
                self._prev_lbtn_down = lbtn_down

                # ④ 방향키 / WASD 카메라 이동 키 -> phaseCorrelate 실측 변위로 1:1 추적
                if not is_dragging and poe_fg:
                    for vk in VK_NAV_KEYS:
                        if user32.GetAsyncKeyState(vk) & 0x8000:
                            input_moving = True
                            need_pc_shift = True
                            break
            except Exception:
                self._pan_last_cursor = None
                self._prev_lbtn_down = False
                self._drag_blocked_on_node = False

            # ② 마우스 휠 줌 -> 60fps 커서 중심 즉시 반영 (최소/최대 경계 엄격 클램핑)
            wheel_events = self._wheel_listener.drain()
            if wheel_events:
                base_ox = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx
                base_oy = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy
                eff_ox = base_ox + self._live_pan_x
                eff_oy = base_oy + self._live_pan_y
                eff_scale = max(0.05, self.scale * self._live_zoom_mul)

                for wx, wy, steps in wheel_events:
                    if cl <= wx <= cr and ct <= wy <= cb and steps != 0:
                        cx = (wx - cl) / dpr
                        cy = (wy - ct) / dpr
                        prev_s_step = eff_scale
                        eff_ox, eff_oy, eff_scale = apply_cursor_zoom(
                            eff_ox,
                            eff_oy,
                            eff_scale,
                            cx,
                            cy,
                            steps,
                            zoom_factor=self.zoom_factor,
                            min_scale=self.min_scale,
                            max_scale=self.max_scale,
                        )
                        self._raw_ticks_since_vision += steps
                        if abs(eff_scale - prev_s_step) > 1e-6:
                            self._ticks_since_vision += steps
                            input_moving = True
                            changed = True
                if changed:
                    self._live_pan_x = eff_ox - base_ox
                    self._live_pan_y = eff_oy - base_oy
                    self._live_zoom_mul = eff_scale / max(0.01, self.scale)
        else:
            self._wheel_listener.drain()

        # 2) 드래그 중 32ms 주기 Closed-Loop phaseCorrelate 실측 오차 보정 (맵 끝 걸림·미세 감도 오차 즉시 교정!)
        if (
            self._drag_active
            and self._last_vision_tf is not None
            and (now - self._last_drag_pc_ts) >= 0.032
        ):
            self._last_drag_pc_ts = now
            poe = self._last_poe_rect
            if poe is not None and not poe.is_minimized:
                curr_dpc = self._capture_pc_gray(poe)
                if curr_dpc is not None:
                    if self._last_drag_pc_gray is not None:
                        pred_dx = self._live_pan_x - self._drag_pred_ref_pan[0]
                        pred_dy = self._live_pan_y - self._drag_pred_ref_pan[1]
                        act_dx, act_dy, resp = estimate_frame_shift_px(
                            self._last_drag_pc_gray,
                            curr_dpc,
                            scale_x=float(self.width()) / 320.0,
                            scale_y=float(self.height()) / 180.0,
                            min_response=0.25,
                        )
                        n_ax, n_ay, n_px, n_py, corrected = apply_drag_closed_loop_correction(
                            self._drag_anchor_pan[0],
                            self._drag_anchor_pan[1],
                            self._live_pan_x,
                            self._live_pan_y,
                            pred_dx,
                            pred_dy,
                            act_dx,
                            act_dy,
                            resp,
                            min_response=0.25,
                        )
                        if corrected:
                            self._drag_anchor_pan = (n_ax, n_ay)
                            self._live_pan_x = n_px
                            self._live_pan_y = n_py
                            changed = True
                    self._last_drag_pc_gray = curr_dpc
                    self._drag_pred_ref_pan = (self._live_pan_x, self._live_pan_y)

        if changed:
            self.repaint()

        # 3) 가장자리 스크롤·방향키·0.4초 관성 구간에서는 60fps(16ms) 주기로 phaseCorrelate 실측 변위 반영!
        pc_gray = None
        if (
            not is_dragging
            and self._last_vision_tf is not None
            and (need_pc_shift or should_check_frame_diff(True, self._is_moving, now - self._last_input_motion_ts, 0.4))
            and (now - self._last_pc_ts) >= 0.014
        ):
            self._last_pc_ts = now
            poe = self._last_poe_rect
            if poe is not None and not poe.is_minimized:
                pc_gray = self._capture_pc_gray(poe)

        self._evaluate_motion_tick(now, input_moving, curr_gray=None, pc_gray=pc_gray)

    # ── 화면 기반 비전 자동 정렬 (1차 중앙 원형 + 2차 별자리 매칭) ──
    def _capture_poe_bgr(self, poe_rect: WindowRectInfo) -> Optional[Tuple[Any, float, float]]:
        try:
            # 1차: Win32 GDI 물리 픽셀 StretchBlt (150% DPI 멀티모니터 100% 정확 + 최대 줌아웃 1152w 폴백 지원)
            bgr_gdi = capture_rect_physical_bgr(
                poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height, max_width=1152
            )
            if bgr_gdi is not None:
                bh, bw = bgr_gdi.shape[:2]
                return bgr_gdi, float(bw), float(bh)

            import cv2
            import numpy as np

            screens = QtGui.QGuiApplication.screens()
            if not screens:
                return None
            best_scr = QtGui.QGuiApplication.primaryScreen() or screens[0]
            cx = (poe_rect.left + poe_rect.right) // 2
            cy = (poe_rect.top + poe_rect.bottom) // 2
            for scr in screens:
                dpr = scr.devicePixelRatio()
                g = scr.geometry()
                if g.left() <= cx <= g.left() + int(round(g.width() * dpr)) and g.top() <= cy <= g.top() + int(
                    round(g.height() * dpr)
                ):
                    best_scr = scr
                    break
            dpr = best_scr.devicePixelRatio()
            sg = best_scr.geometry()
            lx = int(round((poe_rect.left - sg.left()) / dpr))
            ly = int(round((poe_rect.top - sg.top()) / dpr))
            lw = max(10, int(round(poe_rect.width / dpr)))
            lh = max(10, int(round(poe_rect.height / dpr)))
            pm = best_scr.grabWindow(0, lx, ly, lw, lh)
            if pm.isNull():
                return None
            qimg = pm.toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
            qw, qh = qimg.width(), qimg.height()
            bpl = qimg.bytesPerLine()
            ptr = qimg.constBits()
            raw = np.frombuffer(ptr, dtype=np.uint8).reshape((qh, bpl))
            rgba = raw[:, : qw * 4].reshape((qh, qw, 4)).copy()
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            if qw > 768:
                ds = 768.0 / float(qw)
                bgr = cv2.resize(bgr, (768, max(64, int(round(qh * ds)))), interpolation=cv2.INTER_AREA)
            bh, bw = bgr.shape[:2]
            return bgr, float(bw), float(bh)
        except Exception:
            return None

    def _vision_worker_loop(self) -> None:
        """전용 백그라운드 비전 워커: 최신 1개 프레임만 처리하고 이전 요청은 자동 드롭합니다."""
        while not self._vision_stop:
            self._vision_event.wait(timeout=0.5)
            if self._vision_stop:
                break
            with self._vision_lock:
                job = self._pending_vision_job
                self._pending_vision_job = None
                self._vision_event.clear()
            if job is None:
                continue
            gen, bgr, img_w, img_h, thumb_gray = job
            try:
                if self._vision_tracker is None:
                    from passive_vision import PassiveVisionTracker

                    self._vision_tracker = PassiveVisionTracker(self.data_dir)
                # 이동 후 정지 시 항상 전역 재탐색(prior=None)으로 새 위치를 정확히 찾음!
                tf = self._vision_tracker.estimate_transform(bgr, prior=None)
                if tf is not None and bgr is not None:
                    nodes_dict = self.layout_data.get("nodes", {})
                    t_ids = self.taken_ids | self.next_ids | self.remove_ids | self.add_ids
                    bgr_pts: Dict[str, Tuple[float, float]] = {}
                    bh_i, bw_i = bgr.shape[:2]
                    for nid in t_ids:
                        nd = nodes_dict.get(nid)
                        if not nd:
                            continue
                        bx = float(tf.origin_x) + float(nd["rx"]) * float(tf.px_per_tree)
                        by = float(tf.origin_y) + float(nd["ry"]) * float(tf.px_per_tree)
                        if -20.0 <= bx <= bw_i + 20.0 and -20.0 <= by <= bh_i + 20.0:
                            bgr_pts[nid] = (bx, by)
                    newly_detected = detect_allocated_node_ids_from_bgr(
                        bgr,
                        bgr_pts,
                        nodes_dict,
                        float(tf.px_per_tree),
                        edges=self.layout_data.get("edges", []),
                    )
                    # 화면 내 보이는 노드(bgr_pts)만 갱신하고 화면 밖 이미 배운 노드는 세션 동안 유지
                    self._detected_allocated_ids = (
                        self._detected_allocated_ids - set(bgr_pts.keys())
                    ) | newly_detected
                self._vision_ready.emit(gen, tf, img_w, img_h, thumb_gray)
            except Exception:
                self._vision_ready.emit(gen, None, img_w, img_h, thumb_gray)

    def _trigger_vision_sync(self) -> None:
        if not self.isVisible() or self.calibration_mode or self._is_moving:
            return
        poe = self._last_poe_rect
        if poe is None or poe.is_minimized:
            return
        cap = self._capture_poe_bgr(poe)
        if cap is None:
            return
        bgr, img_w, img_h = cap
        try:
            thumb_gray = self._bgr_to_small_gray(bgr)
        except Exception:
            thumb_gray = None
        gen = self._vision_gen
        with self._vision_lock:
            self._pending_vision_job = (gen, bgr, img_w, img_h, thumb_gray)
            self._vision_event.set()

    def _rescan_visible_allocations(self) -> None:
        """패시브 창이 열려 있고 정지 잠금 상태일 때 900ms 주기로 화면 변화 감지 및 포인트 할당 상태를 재스캔합니다."""
        if (
            not self.isVisible()
            or self.calibration_mode
            or self._is_moving
        ):
            return
        poe = self._last_poe_rect
        if poe is None or poe.is_minimized:
            return
        if self._last_vision_tf is None:
            self._trigger_vision_sync()
            return
        cap = self._capture_poe_bgr(poe)
        if cap is None:
            return
        bgr, _img_w, _img_h = cap
        if self._locked_thumb is not None:
            try:
                import numpy as _np

                curr_thumb = self._bgr_to_small_gray(bgr)
                if curr_thumb.shape == self._locked_thumb.shape:
                    mad = float(_np.abs(curr_thumb.astype(_np.float32) - self._locked_thumb.astype(_np.float32)).mean())
                    if mad > 9.0:
                        self._trigger_vision_sync()
                        return
            except Exception:
                pass
        tf = self._last_vision_tf
        nodes_dict = self.layout_data.get("nodes", {})
        t_ids = self.taken_ids | self.next_ids | self.remove_ids | self.add_ids
        bh_i, bw_i = bgr.shape[:2]
        bgr_pts: Dict[str, Tuple[float, float]] = {}
        for nid in t_ids:
            nd = nodes_dict.get(nid)
            if not nd:
                continue
            bx = float(tf.origin_x) + float(nd["rx"]) * float(tf.px_per_tree)
            by = float(tf.origin_y) + float(nd["ry"]) * float(tf.px_per_tree)
            if -20.0 <= bx <= bw_i + 20.0 and -20.0 <= by <= bh_i + 20.0:
                bgr_pts[nid] = (bx, by)
        if not bgr_pts:
            return
        newly_detected = detect_allocated_node_ids_from_bgr(
            bgr,
            bgr_pts,
            nodes_dict,
            float(tf.px_per_tree),
            edges=self.layout_data.get("edges", []),
        )
        updated = (self._detected_allocated_ids - set(bgr_pts.keys())) | newly_detected
        if updated != self._detected_allocated_ids:
            self._detected_allocated_ids = updated
            self.update()

    def _on_vision_ready(self, gen: int, tf: Any, img_w: float, img_h: float, thumb_gray: Any = None) -> None:
        # 이동이 발생해 세대(gen)가 바뀐 낡은 결과는 즉시 버림!
        if gen != self._vision_gen or not self.isVisible() or self.calibration_mode or self._is_moving:
            return
        if tf is None:
            # 이미 실시간 추적 중인 잠금 좌표가 있으면 지우지 않고 유지(무깜빡임)! 최초 잠금 전만 재시도
            if self._last_vision_tf is None:
                self._locked_thumb = None
                self.quick_bar.set_vision_locked(False)
                self.update()
                if self._needs_vision_relock and not self._settle_timer.isActive():
                    self._settle_timer.start(450)
            else:
                self._needs_vision_relock = False
                self._last_input_motion_ts = 0.0
            return

        self._needs_vision_relock = False
        self._last_vision_tf = tf
        # 새 위치 잠금 완료 즉시 입력 게이트 닫기 + 선행 보정 0 리셋!
        self._last_input_motion_ts = 0.0
        self._reset_velocity_lead()
        if thumb_gray is not None:
            self._locked_thumb = thumb_gray
            self._last_small_gray = thumb_gray
        canvas_ox, canvas_oy, new_eff_scale = vision_to_canvas_transform(
            tf.origin_x,
            tf.origin_y,
            tf.px_per_tree,
            img_w,
            img_h,
            float(self.width()),
            float(self.height()),
        )

        # 1) 비전 기반 최소/최대 줌 경계 자동 학습 (휠을 더 돌렸는데 실제 스케일이 안 변하면 한계로 기록)
        if self._last_vision_scale is not None and abs(self._raw_ticks_since_vision) >= 1.0:
            if self._raw_ticks_since_vision <= -1.0 and new_eff_scale >= self._last_vision_scale * 0.985:
                if 0.06 <= new_eff_scale <= 0.30:
                    self.min_scale = round(new_eff_scale, 4)
            elif self._raw_ticks_since_vision >= 1.0 and new_eff_scale <= self._last_vision_scale * 1.015:
                if 0.40 <= new_eff_scale <= 1.20:
                    self.max_scale = round(new_eff_scale, 4)

        # 2) 휠 1틱당 배율 자동 학습 (최소/최대 경계 안쪽에서 실제 스케일이 변했을 때만)
        if self._last_vision_scale is not None and abs(self._ticks_since_vision) >= 0.5:
            if (self.min_scale * 1.02) < self._last_vision_scale < (self.max_scale * 0.98) and (
                self.min_scale * 1.02
            ) < new_eff_scale < (self.max_scale * 0.98):
                updated_zf = learn_zoom_factor(
                    self.zoom_factor,
                    self._last_vision_scale,
                    new_eff_scale,
                    self._ticks_since_vision,
                )
                if abs(updated_zf - self.zoom_factor) > 1e-4:
                    self.zoom_factor = round(updated_zf, 4)
                    self.zoom_factor_learned.emit(self.zoom_factor)

        self._last_vision_scale = new_eff_scale
        self._ticks_since_vision = 0.0
        self._raw_ticks_since_vision = 0.0

        base_ox = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx
        base_oy = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy
        self._live_pan_x = canvas_ox - base_ox
        self._live_pan_y = canvas_oy - base_oy
        self._live_zoom_mul = new_eff_scale / max(0.01, self.scale)

        m_label = "중앙원" if getattr(tf, "method", "") == "central_circle" else "별자리"
        err_px = float(getattr(tf, "mean_error_px", 0.0))
        self._vision_status_text = f"🎯 비전 잠금({m_label} · 오차 {err_px:.1f}px · 휠 {self.zoom_factor:.2f}x)"
        self.quick_bar.set_vision_locked(True, f"{m_label} {err_px:.1f}px")
        self.update()

    # ── 마우스 정렬 제어 (calibration_mode ON일 때만 수신) ────────
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.calibration_mode and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_last = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.calibration_mode and self._drag_last is not None:
            delta = event.position() - self._drag_last
            self._drag_last = event.position()
            self.origin_dx += delta.x()
            self.origin_dy += delta.y()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_last is not None:
            self._drag_last = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self.calibration_mode:
            step = 0.025 if event.angleDelta().y() > 0 else -0.025
            self.scale = max(0.05, min(3.0, self.scale + step))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    # ── 투명 캔버스 렌더링 (경로 선 없음 · 찍을 노드 아이콘 정교한 테두리 링만 표시) ──
    @staticmethod
    def _node_icon_radius(kind: str, px_per_tree: float) -> float:
        """POE2 실제 인게임 노드 아이콘 외곽선 반지름(px)을 노드 종류·현재 스케일에 맞춰 계산합니다."""
        k = (kind or "small").lower()
        if k in ("keystone", "start", "origin"):
            return max(7.0, 96.0 * px_per_tree)
        if k in ("notable", "jewel"):
            return max(5.5, 76.0 * px_per_tree)
        return max(3.6, 50.0 * px_per_tree)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        if self.calibration_mode:
            painter.fillRect(self.rect(), QtGui.QColor(8, 16, 28, 55))
            pen_border = QtGui.QPen(QtGui.QColor(95, 211, 255, 200), 2, QtCore.Qt.PenStyle.DashLine)
            painter.setPen(pen_border)
            painter.drawRect(self.rect().adjusted(2, 2, -2, -2))
        elif self._last_vision_tf is None:
            # 최초 비전 정합이 아직 잠금되지 않았을 때만 숨김 (잠금 후에는 이동 중에도 무숨김 실시간 추적!)
            self._last_screen_pts = {}
            return

        origin_x = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx + self._live_pan_x + self._lead_x
        origin_y = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy + self._live_pan_y + self._lead_y
        eff_scale = max(0.05, self.scale * self._live_zoom_mul)
        poe_h = max(200.0, float(self.height()))
        px_per_tree = eff_scale * (poe_h / 1080.0)

        nodes: Dict[str, Dict[str, Any]] = self.layout_data.get("nodes", {})

        # 화면 좌표 계산 (드래그 노드 히트 테스트용 + 빌드 대상 노드 선별)
        vw, vh = float(self.width()), float(self.height())
        margin = 48.0
        target_ids = self.taken_ids | self.next_ids | self.remove_ids | self.add_ids
        screen_pts: Dict[str, Tuple[float, float]] = {}
        target_in_view: List[str] = []

        for nid, nd in nodes.items():
            sx, sy = tree_to_screen(nd["rx"], nd["ry"], origin_x, origin_y, eff_scale, poe_h)
            if -margin <= sx <= vw + margin and -margin <= sy <= vh + margin:
                screen_pts[nid] = (sx, sy)
                if nid in target_ids:
                    target_in_view.append(nid)
        self._last_screen_pts = screen_pts

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        font_lbl = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        painter.setFont(font_lbl)
        placed_label_rects: List[QtCore.QRectF] = []

        def _draw_non_overlapping_label(cx: float, cy: float, text: str, fg: QtGui.QColor) -> None:
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text)
            th = fm.height()
            rect = QtCore.QRectF(cx - tw / 2.0 - 7, cy - th / 2.0 - 2, tw + 14, th + 4)
            if any(rect.intersects(r) for r in placed_label_rects):
                return
            placed_label_rects.append(rect)
            painter.setBrush(QtGui.QColor(9, 14, 24, 215))
            painter.setPen(QtGui.QPen(fg, 1.1))
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(fg)
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)

        origin_id = str(self.layout_data.get("origin_node_id", "") or "")
        allocated_ids: Set[str] = set(self._detected_allocated_ids)
        if origin_id and origin_id in target_ids:
            allocated_ids.add(origin_id)
        for nid in target_ids:
            nd_chk = nodes.get(nid, {})
            if str(nd_chk.get("kind", "")).lower() in ("start", "origin", "class_start"):
                allocated_ids.add(nid)
        order_map = compute_unallocated_node_order(
            target_ids=target_ids,
            allocated_ids=allocated_ids,
            nodes_dict=nodes,
            edges=self.layout_data.get("edges", []),
            next_ids=self.next_ids,
            add_ids=self.add_ids,
            remove_ids=self.remove_ids,
            start_node_id=origin_id or None,
        )

        pending_badges: List[Tuple[float, float, float, int]] = []
        pending_labels: List[Tuple[float, float, str, QtGui.QColor]] = []
        pen_scale = max(0.65, min(1.25, px_per_tree / 0.14))
        w_glow = 3.8 * pen_scale
        w_ring = 1.9 * pen_scale
        r_pad = 1.6 * pen_scale

        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        for nid in target_in_view:
            nd = nodes[nid]
            sx, sy = screen_pts[nid]
            pt = QtCore.QPointF(sx, sy)
            kind = str(nd.get("kind", "small")).lower()
            is_big = kind in ("notable", "keystone", "jewel")
            r = self._node_icon_radius(kind, px_per_tree)
            name_ko = nd.get("name_ko", nid)
            is_allocated = (nid in allocated_ids) and (nid not in self.remove_ids)

            if is_allocated:
                if kind in ("start", "origin", "class_start") or (origin_id and nid == origin_id):
                    if self.calibration_mode:
                        painter.setPen(QtGui.QPen(QtGui.QColor("#E0B05C"), w_ring))
                        painter.drawEllipse(pt, r, r)
                        pending_labels.append((sx, sy + r + 14, f"★ {name_ko}", QtGui.QColor("#E0B05C")))
                    continue
                # 이미 배운 노드: 시선을 뺏지 않도록 은은한 반투명 링만 표시 (숫자 배지 제외)
                painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 45), w_glow * 0.7))
                painter.drawEllipse(pt, r + r_pad * 0.6, r + r_pad * 0.6)
                painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 90), w_ring * 0.8))
                painter.drawEllipse(pt, r, r)
                continue

            if nid in self.remove_ids:
                # 리스펙 빼야 할 노드: 붉은색(#EF4444) 이중 점선 테두리 링
                painter.setPen(QtGui.QPen(QtGui.QColor(239, 68, 68, 95), w_glow))
                painter.drawEllipse(pt, r + r_pad, r + r_pad)
                painter.setPen(QtGui.QPen(QtGui.QColor(239, 68, 68, 245), w_ring, QtCore.Qt.PenStyle.DashLine))
                painter.drawEllipse(pt, r, r)
                if is_big:
                    pending_labels.append((sx, sy - r - 13, f"✕ {name_ko}", QtGui.QColor("#FCA5A5")))

            elif nid in self.add_ids:
                # 리스펙 새로 찍을 노드: 민트(#34D399) 이중 글로우 테두리 링
                painter.setPen(QtGui.QPen(QtGui.QColor(52, 211, 153, int(90 + 70 * pulse)), w_glow))
                painter.drawEllipse(pt, r + r_pad, r + r_pad)
                painter.setPen(QtGui.QPen(QtGui.QColor(52, 211, 153, 245), w_ring))
                painter.drawEllipse(pt, r, r)
                if is_big:
                    pending_labels.append((sx, sy - r - 13, f"+ {name_ko}", QtGui.QColor("#6EE7B7")))

            elif nid in self.next_ids or is_big:
                # 핵심 노터블/키스톤 또는 다음 찍을 노드: 골드+시안 이중 글로우 테두리 링
                outer_c = QtGui.QColor(224, 176, 92, int(95 + 85 * pulse)) if is_big else QtGui.QColor(56, 189, 248, int(95 + 85 * pulse))
                inner_c = QtGui.QColor("#F2D27A") if is_big else QtGui.QColor("#5FD3FF")
                painter.setPen(QtGui.QPen(outer_c, w_glow * 1.08))
                painter.drawEllipse(pt, r + r_pad * 1.1, r + r_pad * 1.1)
                painter.setPen(QtGui.QPen(inner_c, w_ring))
                painter.drawEllipse(pt, r, r)
                if nid in self.next_ids:
                    pending_labels.append((sx, sy - r - 13, f"★ {name_ko}", inner_c))

            elif nid in self.taken_ids:
                # 빌드 소노드(small): 실제 아이콘 외곽선에 딱 맞는 얇고 선명한 시안(#38BDF8) 이중 링
                painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 80), w_glow * 0.85))
                painter.drawEllipse(pt, r + r_pad * 0.8, r + r_pad * 0.8)
                painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 235), w_ring * 0.9))
                painter.drawEllipse(pt, r, r)

            order_num = order_map.get(nid)
            if order_num is not None:
                pending_badges.append((sx + r * 0.72, sy - r * 0.72, r, order_num))

        # 미학습 대상 노드 원형 숫자 배지 렌더링 (1번=금색 강조, 2번+=네이비+시안)
        font_badge = QtGui.QFont("Malgun Gothic", 8, QtGui.QFont.Weight.Bold)
        painter.setFont(font_badge)
        for bx, by, node_r, num in sorted(pending_badges, key=lambda item: item[3]):
            br = max(9.5, min(13.0, node_r * 0.55)) if num == 1 else max(8.5, min(11.5, node_r * 0.48))
            badge_rect = QtCore.QRectF(bx - br, by - br, br * 2.0, br * 2.0)
            placed_label_rects.append(badge_rect)
            if num == 1:
                painter.setBrush(QtGui.QColor("#F59E0B"))
                painter.setPen(QtGui.QPen(QtGui.QColor("#FEF3C7"), 1.4))
                painter.drawEllipse(badge_rect)
                painter.setPen(QtGui.QColor("#0B1120"))
            else:
                painter.setBrush(QtGui.QColor(15, 23, 42, 235))
                painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 1.2))
                painter.drawEllipse(badge_rect)
                painter.setPen(QtGui.QColor("#F8FAFC"))
            painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, str(num))

        painter.setFont(font_lbl)
        for lx, ly, ltxt, lfg in pending_labels:
            _draw_non_overlapping_label(lx, ly, ltxt, lfg)

    def _draw_label_pill(
        self,
        painter: QtGui.QPainter,
        cx: float,
        cy: float,
        text: str,
        fg: QtGui.QColor,
    ) -> None:
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        rect = QtCore.QRectF(cx - tw / 2.0 - 8, cy - th / 2.0 - 3, tw + 16, th + 6)
        painter.setBrush(QtGui.QColor(10, 16, 26, 215))
        painter.setPen(QtGui.QPen(fg, 1.2))
        painter.drawRoundedRect(rect, 5, 5)
        painter.setPen(fg)
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
