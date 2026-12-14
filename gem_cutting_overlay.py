"""POE2 「젬 가공 - 스킬 젬 - 활」 창 자동 감지 및 추천 스킬젬 카드 하이라이트 오버레이."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from win_utils import (
    WindowRectInfo,
    get_window_rect_physical,
    set_exclude_from_capture,
    set_window_click_through,
    set_window_no_activate,
    set_window_rect_physical,
)

# 실제 POE2 「젬 가공 - 스킬 젬 - 활」 스크린샷 실측 상수
GRID_ASPECT_RATIO = 711.0 / 832.0  # ≈ 0.8546 (황금 테두리 우측 그리드 패널 종횡비)
ROW_TOP_START = 0.0155
ROW_PITCH = 0.1382
CARD_HEIGHT_RATIO = 0.1235
CARD_WIDTH_RATIO = 0.2260
CARD_COL_PITCH = 0.2330

# 활(Bow) 탭 7개 행(I, III, V, VII, IX, XI, XIII) 전체 스킬젬 카드 배치
BOW_GEM_GRID: List[Dict[str, Any]] = [
    {"tier": "I", "row": 0, "gems": ["독 폭발 화살", "탈출 사격", "번개 화살", "피뢰침"]},
    {"tier": "III", "row": 1, "gems": ["덩굴 화살", "얼어붙는 포화", "저격", "폭풍 소환사 화살"]},
    {"tier": "V", "row": 2, "gems": ["맹독성 종양", "얼음 화살", "연발 사격", "전기 처형의 화살"]},
    {"tier": "VII", "row": 3, "gems": ["가스 화살", "동결의 징표", "저격수의 징표", "전도성 징표"]},
    {"tier": "IX", "row": 4, "gems": ["얼음촉 화살", "화살비", "폭발 화살"]},
    {"tier": "XI", "row": 5, "gems": ["회오리 사격", "감전연쇄 화살"]},
    {"tier": "XIII", "row": 6, "gems": ["맹독성 영역", "나선 사격 공세", "자성 포화"]},
]

# 빠른 이름 -> (row_idx, col_idx, row_count) 역인덱스
BOW_GEM_POSITIONS: Dict[str, Tuple[int, int, int]] = {}
for _row_cfg in BOW_GEM_GRID:
    _r = int(_row_cfg["row"])
    _gems = list(_row_cfg["gems"])
    _cnt = len(_gems)
    for _c, _gname in enumerate(_gems):
        BOW_GEM_POSITIONS[_gname] = (_r, _c, _cnt)


def get_gem_card_rel_rect(gem_name: str) -> Optional[Tuple[float, float, float, float]]:
    """젬 이름으로 그리드 패널 내부 정규화 좌표 (rx, ry, rw, rh)를 반환합니다."""
    pos = BOW_GEM_POSITIONS.get(gem_name)
    if pos is None:
        return None
    row_idx, col_idx, row_count = pos
    # 모든 행은 중앙(0.50) 기준으로 균일한 피치(0.233)로 정렬됨
    cx = 0.50 + (float(col_idx) - (float(row_count) - 1.0) * 0.5) * CARD_COL_PITCH
    rx = cx - CARD_WIDTH_RATIO * 0.5
    ry = ROW_TOP_START + float(row_idx) * ROW_PITCH + 0.004
    return (rx, ry, CARD_WIDTH_RATIO, CARD_HEIGHT_RATIO)


def get_recommended_bow_gems(level: int = 1) -> List[Dict[str, Any]]:
    """현재 캐릭터 레벨에 맞춰 「젬 가공 - 활」 창에서 하이라이트할 추천 스킬젬 목록을 반환합니다."""
    lv = max(1, int(level or 1))
    if lv <= 30:
        specs = [
            ("번개 화살", "★ 1순위 · 메인", "#38BDF8", "#A6ECFF"),
            ("피뢰침", "★ 2순위 · 보스", "#38BDF8", "#A6ECFF"),
            ("저격수의 징표", "★ 3순위 · 징표", "#E0B05C", "#FFE28A"),
            ("얼음 화살", "⏳ Lv.31 전환용", "#C8A96A", "#F3DC9B"),
        ]
    else:
        specs = [
            ("얼음 화살", "★ 1순위 · 메인", "#38BDF8", "#A6ECFF"),
            ("저격수의 징표", "★ 2순위 · 보스", "#E0B05C", "#FFE28A"),
            ("회오리 사격", "★ 3순위 · 보조", "#34D399", "#75FFD6"),
        ]

    out: List[Dict[str, Any]] = []
    for name, badge, border_color, text_color in specs:
        rect = get_gem_card_rel_rect(name)
        if rect is None:
            continue
        out.append(
            {
                "name": name,
                "badge": badge,
                "border_color": border_color,
                "text_color": text_color,
                "rel_rect": rect,
            }
        )
    return out


def detect_gem_cutting_panel(bgr: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
    """POE2 화면에서 「젬 가공」 창이 열려 있는지 ~5ms 만에 감지하고 우측 그리드 사각형 (x, y, w, h)을 반환합니다.

    패시브 트리 · 일반 사냥 · 빈 화면에서는 100% None을 반환합니다.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    orig_h, orig_w = bgr.shape[:2]
    if orig_w < 300 or orig_h < 250:
        return None

    ds = 1.0
    work = bgr
    if orig_w > 768:
        ds = 768.0 / float(orig_w)
        work = cv2.resize(bgr, (768, max(64, int(round(orig_h * ds)))), interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    # 1) 황금색 세로 테두리 검출 (그리드 좌·우 프레임)
    gold = cv2.inRange(
        hsv,
        np.array([13, 60, 75], dtype=np.uint8),
        np.array([36, 255, 255], dtype=np.uint8),
    )
    col_sum = (gold > 0).sum(axis=0)
    v_cols = np.where(col_sum >= int(h * 0.42))[0]
    if len(v_cols) < 2:
        return None

    # 좌측 경계와 우측 경계 후보 분리 (최소 폭 0.25*w, 최대 폭 0.82*w)
    gx0 = int(v_cols[0])
    gx1 = int(v_cols[-1])
    gw = gx1 - gx0
    if gw < int(w * 0.25) or gw > int(w * 0.82):
        return None

    # 2) 상단 황금 가로 테두리 검출 (gx0..gx1 범위 내 y < 0.22*h)
    top_band = (gold[: int(h * 0.22), gx0:gx1] > 0).sum(axis=1)
    top_rows = np.where(top_band >= int(gw * 0.42))[0]
    if len(top_rows) == 0:
        return None
    # 최하단 상단 테두리(배너 아래 실제 그리드 상단선) 선택
    gy0 = int(top_rows[-1])

    # 하단 경계는 실측 종횡비(0.8546)로 정밀 산출 후 화면 내 클램핑
    est_gh = int(round(float(gw) / GRID_ASPECT_RATIO))
    if est_gh < int(h * 0.45) or (gy0 + est_gh) > int(h * 1.04):
        return None
    gy1 = min(h - 1, gy0 + est_gh)
    gh = gy1 - gy0
    if gh < 120:
        return None

    # 3) 오탐 방지 3중 시그니처 검증:
    # (A) 좌측 로마숫자 배지(I, III, V, VII, IX, XI, XIII) 7개 중 최소 5개 존재
    badge_x0 = gx0 + max(4, int(gw * 0.015))
    badge_x1 = gx0 + max(12, int(gw * 0.080))
    gold_soft = cv2.inRange(
        hsv[gy0:gy1, badge_x0:badge_x1],
        np.array([12, 48, 50], dtype=np.uint8),
        np.array([38, 255, 255], dtype=np.uint8),
    )
    badge_hits = 0
    for row_idx in range(7):
        ry0 = int(gh * (ROW_TOP_START + row_idx * ROW_PITCH))
        ry1 = min(gh, int(gh * (ROW_TOP_START + row_idx * ROW_PITCH + 0.055)))
        if ry1 > ry0 and int((gold_soft[ry0:ry1, :] > 0).sum()) >= max(8, int(gw * gh * 0.00004)):
            badge_hits += 1
    if badge_hits < 5:
        return None

    # (B) 우측 외곽 보라색 수정 장식 또는 우상단 붉은 닫기(X) 버튼 확인
    rx0 = gx1
    rx1 = min(w, gx1 + max(12, int(gw * 0.12)))
    purple_ok = False
    if rx1 > rx0:
        purple = cv2.inRange(
            hsv[gy0:gy1, rx0:rx1],
            np.array([115, 45, 55], dtype=np.uint8),
            np.array([162, 255, 255], dtype=np.uint8),
        )
        purple_ok = int((purple > 0).sum()) >= max(25, int(gw * gh * 0.0005))

    cx0 = max(0, gx1 - int(gw * 0.06))
    cx1 = min(w, gx1 + int(gw * 0.03))
    cy0 = max(0, gy0 - int(gh * 0.05))
    cy1 = min(h, gy0 + int(gh * 0.04))
    red_ok = False
    if cx1 > cx0 and cy1 > cy0:
        sub_hsv = hsv[cy0:cy1, cx0:cx1]
        red1 = cv2.inRange(sub_hsv, np.array([0, 90, 70], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
        red2 = cv2.inRange(sub_hsv, np.array([168, 90, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        red_ok = int(((red1 | red2) > 0).sum()) >= 8

    if not (purple_ok or red_ok):
        return None

    # (C) 패널 내부는 어두운 다크 UI 배경 (평균 밝기 12~95)
    interior_gray = cv2.cvtColor(work[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2GRAY)
    mean_v = float(np.mean(interior_gray))
    if not (12.0 <= mean_v <= 95.0):
        return None

    inv_ds = 1.0 / ds
    return (
        int(round(gx0 * inv_ds)),
        int(round(gy0 * inv_ds)),
        int(round(gw * inv_ds)),
        int(round(gh * inv_ds)),
    )


class GemCuttingOverlay(QtWidgets.QWidget):
    """POE2 「젬 가공 - 활」 창 위에 추천 스킬젬 카드 테두리·배지를 1:1 밀착 표시하는 클릭 통과 오버레이."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2 젬 가공 추천 오버레이")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._level: int = 1
        self._items: List[Dict[str, Any]] = get_recommended_bow_gems(1)
        self._pulse_phase: float = 0.0

        self._pulse_timer = QtCore.QTimer(self)
        self._pulse_timer.timeout.connect(self._tick_pulse)
        self._pulse_timer.start(60)

    def _tick_pulse(self) -> None:
        if self.isVisible():
            self._pulse_phase = (self._pulse_phase + 0.16) % (2.0 * math.pi)
            self.update()

    def set_level(self, level: int) -> None:
        lv = max(1, int(level or 1))
        if lv != self._level or not self._items:
            self._level = lv
            self._items = get_recommended_bow_gems(lv)
            self.update()

    def sync_to_panel_rect(
        self,
        panel_x: int,
        panel_y: int,
        panel_w: int,
        panel_h: int,
        poe_rect: Optional[WindowRectInfo] = None,
    ) -> None:
        """감지된 젬 그리드 패널 사각형(물리 픽셀)에 오버레이를 1:1 배치합니다."""
        if panel_w < 120 or panel_h < 120:
            return
        abs_x = (poe_rect.left + panel_x) if poe_rect is not None else panel_x
        abs_y = (poe_rect.top + panel_y) if poe_rect is not None else panel_y

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)
        set_window_no_activate(hwnd)
        set_exclude_from_capture(hwnd, True)

        cur = get_window_rect_physical(hwnd)
        target = (int(abs_x), int(abs_y), int(abs_x + panel_w), int(abs_y + panel_h))
        if cur != target:
            if not set_window_rect_physical(hwnd, int(abs_x), int(abs_y), int(panel_w), int(panel_h)):
                self.setGeometry(int(abs_x), int(abs_y), int(panel_w), int(panel_h))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w < 50 or h < 50:
            return

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        font_badge = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        painter.setFont(font_badge)
        fm = painter.fontMetrics()

        for item in self._items:
            rx, ry, rw, rh = item["rel_rect"]
            rect = QtCore.QRectF(rx * w, ry * h, rw * w, rh * h)
            border_c = QtGui.QColor(item["border_color"])
            text_c = QtGui.QColor(item["text_color"])

            # 1) 외곽 은은한 글로우 테두리
            glow = QtGui.QColor(border_c)
            glow.setAlpha(int(65 + 75 * pulse))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(glow, 5.0))
            painter.drawRoundedRect(rect.adjusted(-2.0, -2.0, 2.0, 2.0), 6.0, 6.0)

            # 2) 선명한 메인 카드 테두리 프레임
            main_pen = QtGui.QColor(border_c)
            main_pen.setAlpha(245)
            painter.setPen(QtGui.QPen(main_pen, 2.2))
            painter.drawRoundedRect(rect, 5.0, 5.0)

            # 3) 카드 상단 중앙 작은 추천 배지 ('★ 1순위 · 메인' 등)
            badge = str(item["badge"])
            tw = fm.horizontalAdvance(badge)
            th = fm.height()
            bw = tw + 14.0
            bh = th + 4.0
            bx = rect.center().x() - bw * 0.5
            by = max(2.0, rect.top() - bh * 0.52)
            badge_rect = QtCore.QRectF(bx, by, bw, bh)

            painter.setBrush(QtGui.QColor(9, 14, 24, 228))
            painter.setPen(QtGui.QPen(border_c, 1.3))
            painter.drawRoundedRect(badge_rect, 4.0, 4.0)
            painter.setPen(text_c)
            painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge)
