"""캐릭터 발밑 하이브리드 퀘스트 방향 화살표 (미니맵 마커 비전 감지 + 구역 기본 방향 폴백)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from win_utils import (
    get_window_rect_physical,
    move_window_physical,
    set_exclude_from_capture,
    set_window_click_through,
)


def angle_to_compass_ko(angle_deg: float) -> str:
    """표준 화면 각도(atan2(dy, dx), 0=동, 90=남, -90=북)를 8방위 한글로 변환."""
    norm = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    # 0°=동, 45°=남동, 90°=남, 135°=남서, ±180°=서, -135°=북서, -90°=북, -45°=북동
    if -22.5 <= norm < 22.5:
        return "동쪽"
    if 22.5 <= norm < 67.5:
        return "남동쪽"
    if 67.5 <= norm < 112.5:
        return "남쪽"
    if 112.5 <= norm < 157.5:
        return "남서쪽"
    if norm >= 157.5 or norm < -157.5:
        return "서쪽"
    if -157.5 <= norm < -112.5:
        return "북서쪽"
    if -112.5 <= norm < -67.5:
        return "북쪽"
    return "북동쪽"


def smooth_angle_deg(curr_deg: float, target_deg: float, alpha: float = 0.35) -> float:
    """-180° <-> +180° 경계에서 튀지 않도록 최단 각도 차이로 부드럽게 보간."""
    a = max(0.0, min(1.0, float(alpha)))
    diff = ((float(target_deg) - float(curr_deg) + 180.0) % 360.0) - 180.0
    out = float(curr_deg) + diff * a
    return ((out + 180.0) % 360.0) - 180.0


def detect_minimap_quest_angle(bgr: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """우측 상단 미니맵 ROI(x:78~99%, y:2~26%)에서 퀘스트 노랑/주황 마커 방향을 ~2ms 내 검출.

    반환: (angle_deg, dist_ratio) 또는 마커 미검출 시 None.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if w < 120 or h < 80:
        return None

    x0 = int(round(w * 0.78))
    x1 = int(round(w * 0.99))
    y0 = int(round(h * 0.02))
    y1 = int(round(h * 0.26))
    roi = bgr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rw < 24 or rh < 24:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # POE2 퀘스트 느낌표 / 주황·노랑 마커 대역: H in [14, 34], S >= 140, V >= 170
    mask = cv2.inRange(
        hsv,
        np.array([14, 140, 170], dtype=np.uint8),
        np.array([34, 255, 255], dtype=np.uint8),
    )

    # 작은 노이즈 제거
    nz_count = int(cv2.countNonZero(mask))
    if nz_count < 4:
        return None

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None

    center_x = rw * 0.5
    center_y = rh * 0.5
    min_dim = float(min(rw, rh))
    min_dist = min_dim * 0.06  # 중앙 플레이어 아이콘 자체는 제외
    max_area = int(rw * rh * 0.20)

    best_score = -1.0
    best_result: Optional[Tuple[float, float]] = None

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 6 or area > max_area or bw < 2 or bh < 2:
            continue
        aspect = float(bw) / float(bh)
        fill_ratio = float(area) / float(max(1, bw * bh))
        # 가느다란 노란 UI 테두리·텍스트 오탐 차단 (밀집된 마커 형태만 통과)
        if not (0.30 <= aspect <= 3.2) or fill_ratio < 0.22:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        dx = cx - center_x
        dy = cy - center_y
        dist = math.hypot(dx, dy)
        if dist < min_dist:
            continue

        # 마커 뚜렷함 점수: 면적과 적절한 거리(미니맵 외곽 방향일수록 신뢰도↑)
        score = float(area) * (0.6 + 0.4 * min(1.0, dist / max(1.0, min_dim * 0.45)))
        if score > best_score:
            best_score = score
            angle_deg = math.degrees(math.atan2(dy, dx))
            dist_ratio = min(1.0, dist / max(1.0, min_dim * 0.5))
            best_result = (angle_deg, round(dist_ratio, 3))

    return best_result


class QuestFootArrowOverlay(QtWidgets.QWidget):
    """POE2 캐릭터 발밑 주변에 퀘스트/진행 방향 화살표를 그리는 클릭 통과 투명 오버레이."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2 퀘스트 방향 화살표")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.setFixedSize(280, 230)

        self._zone_angle_deg: float = -45.0
        self._zone_name: str = ""
        self._zone_hint: str = ""
        self._is_town: bool = False
        self._live_minimap_locked: bool = False
        self._last_marker_ts: float = 0.0
        self._marker_grace_sec: float = 1.5
        self._target_angle_deg: float = -45.0
        self._current_angle_deg: float = -45.0
        self._pulse_phase: float = 0.0

        self._anim_timer = QtCore.QTimer(self)
        self._anim_timer.timeout.connect(self._tick_anim)
        self._anim_timer.start(50)

    def _tick_anim(self) -> None:
        if not self.isVisible():
            return
        if not self.has_active_quest_marker():
            self.hide()
            return
        self._pulse_phase = (self._pulse_phase + 0.16) % (2.0 * math.pi)
        self._current_angle_deg = smooth_angle_deg(
            self._current_angle_deg,
            self._target_angle_deg,
            alpha=0.35,
        )
        self.update()

    @staticmethod
    def _is_town_name(name: str) -> bool:
        low = (name or "").lower()
        return any(k in low for k in ("야영지", "마을", "은신처", "캠프", "town", "encampment", "hideout"))

    def has_active_quest_marker(self, now: Optional[float] = None) -> bool:
        """마을이 아니고, 실제 미니맵 퀘스트 마커가 감지 중(또는 1.5초 유예 이내)일 때만 True."""
        if self._is_town:
            return False
        if self._live_minimap_locked:
            return True
        if self._last_marker_ts <= 0.0:
            return False
        cur = time.monotonic() if now is None else float(now)
        return (cur - self._last_marker_ts) <= self._marker_grace_sec

    def set_zone_guide(
        self,
        zone_info: Optional[Dict[str, Any]],
        zone_name: str = "",
    ) -> None:
        """현재 구역명과 마을 여부를 갱신하고, 구역 이동 시 이전 마커 잠금을 초기화합니다."""
        raw_name = (zone_name or "").strip()
        if isinstance(zone_info, dict):
            self._zone_angle_deg = float(zone_info.get("nav_angle_deg", -45.0))
            self._zone_name = str(zone_info.get("name_ko") or raw_name or "").strip()
            self._is_town = bool(zone_info.get("is_town", False)) or self._is_town_name(self._zone_name)
            self._zone_hint = str(zone_info.get("nav_hint") or "").strip()
        else:
            self._zone_name = raw_name
            self._is_town = self._is_town_name(raw_name)
            self._zone_hint = ""

        # 구역이 바뀌거나 마을 진입 시 기존 마커 상태 초기화 및 숨김
        self._live_minimap_locked = False
        self._last_marker_ts = 0.0
        if self.isVisible():
            self.hide()

    def update_minimap_frame(
        self,
        bgr: Optional[np.ndarray],
        now: Optional[float] = None,
    ) -> bool:
        """POE2 우측 상단 미니맵에서 실제 노란 퀘스트/보스 마커가 감지될 때만 방향을 갱신합니다."""
        if self._is_town:
            self._live_minimap_locked = False
            self._last_marker_ts = 0.0
            if self.isVisible():
                self.hide()
            return False

        cur = time.monotonic() if now is None else float(now)
        detected = detect_minimap_quest_angle(bgr)
        if detected is not None:
            angle_deg, _dist_ratio = detected
            first_lock = not self._live_minimap_locked and (cur - self._last_marker_ts) > self._marker_grace_sec
            self._live_minimap_locked = True
            self._last_marker_ts = cur
            self._target_angle_deg = angle_deg
            if first_lock:
                self._current_angle_deg = angle_deg
            else:
                self._current_angle_deg = smooth_angle_deg(self._current_angle_deg, angle_deg, alpha=0.35)
            self.update()
            return True

        # 마커 미감지: 1.5초 유예가 지나면 자동 숨김 (엉뚱한 고정 방향 표시 금지!)
        self._live_minimap_locked = False
        if not self.has_active_quest_marker(now=cur) and self.isVisible():
            self.hide()
        return False

    def sync_to_poe_client_rect(self, left: int, top: int, right: int, bottom: int) -> None:
        """POE2 클라이언트 물리 사각형의 정중앙(캐릭터 발밑)에 오버레이를 배치합니다."""
        cw = right - left
        ch = bottom - top
        if cw < 200 or ch < 150:
            return

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)
        set_exclude_from_capture(hwnd, True)

        phys = get_window_rect_physical(hwnd)
        phys_w = (phys[2] - phys[0]) if phys else self.width()
        phys_h = (phys[3] - phys[1]) if phys else self.height()

        # POE2 캐릭터는 화면 중앙에서 약간 아래(+2% H)에 발이 위치함
        center_x = left + cw // 2
        center_y = top + int(ch * 0.515)
        tx = center_x - phys_w // 2
        ty = center_y - int(phys_h * 0.44)

        if not move_window_physical(hwnd, tx, ty):
            self.move(int(tx), int(ty))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        cx = self.width() * 0.5
        cy = self.height() * 0.44
        orbit_r = 72.0
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)

        main_color = QtGui.QColor(255, 214, 92, 235)
        glow_color = QtGui.QColor(242, 188, 66, int(65 + 45 * pulse))
        ring_color = QtGui.QColor(242, 210, 122, 48)
        compass = angle_to_compass_ko(self._current_angle_deg)
        zone_lbl = self._zone_name[:12] if self._zone_name else compass
        label_text = f"🎯 퀘스트 방향 · {zone_lbl}"
        label_fg = QtGui.QColor(255, 230, 150)
        label_border = QtGui.QColor(224, 176, 92, 160)

        # 1) 캐릭터 발밑 은은한 궤도 링
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(ring_color, 1.5, QtCore.Qt.PenStyle.DashLine))
        painter.drawEllipse(QtCore.QPointF(cx, cy), orbit_r - 6.0, orbit_r - 6.0)

        # 2) 궤도 위 회전하는 세련된 셰브론 화살표
        rad = math.radians(self._current_angle_deg)
        ax = cx + math.cos(rad) * orbit_r
        ay = cy + math.sin(rad) * orbit_r

        painter.save()
        painter.translate(ax, ay)
        painter.rotate(self._current_angle_deg)

        # 외곽 글로우 셰브론
        chevron = QtGui.QPolygonF(
            [
                QtCore.QPointF(15.0, 0.0),
                QtCore.QPointF(-9.0, -10.0),
                QtCore.QPointF(-3.0, 0.0),
                QtCore.QPointF(-9.0, 10.0),
            ]
        )
        painter.setPen(QtGui.QPen(glow_color, 6.0, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPolygon(chevron)

        # 메인 선명한 셰브론
        painter.setPen(QtGui.QPen(QtGui.QColor(11, 16, 24, 210), 1.6))
        painter.setBrush(main_color)
        painter.drawPolygon(chevron)
        painter.restore()

        # 3) 발밑 링 아래 깔끔한 1줄 반투명 힌트 배지
        font = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(label_text)
        th = fm.height()
        pill_w = min(self.width() - 12, tw + 18)
        pill_h = th + 8
        pill_rect = QtCore.QRectF(cx - pill_w * 0.5, cy + orbit_r + 14.0, pill_w, pill_h)

        painter.setBrush(QtGui.QColor(11, 16, 24, 192))
        painter.setPen(QtGui.QPen(label_border, 1.2))
        painter.drawRoundedRect(pill_rect, 7.0, 7.0)

        painter.setPen(label_fg)
        painter.drawText(pill_rect, QtCore.Qt.AlignmentFlag.AlignCenter, label_text)
