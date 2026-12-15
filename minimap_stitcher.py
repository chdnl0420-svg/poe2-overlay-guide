"""POE2 실시간 미니맵 자동 이어붙이기(2D SLAM 전체 지도 스티칭) 모듈.

- 외부 AI/메모리 접근 없이 순수 cv2 + numpy로 ~2~3ms 만에 하늘색 지도 윤곽선을 추출하고
  cv2.phaseCorrelate()로 캐릭터 이동 변위를 추적해 1024x1024 도화지에 전체 지도를 누적 합성합니다.
- 누적된 전체 지도(하늘색 벽 + 초록 탐색 발자취 + 빨강/노랑 현재 위치 + N/E/S/W 방위)를
  512x512 선명한 이미지로 렌더링해 Jev/Gemini 방향 판단의 정확도를 극대화합니다.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

CANVAS_SIZE = 1024
TAB_MASK_SIZE = (256, 160)  # (w, h)
CORNER_MASK_SIZE = (192, 192)  # (w, h)

# 실제 POE2 하늘색 지도 윤곽선 HSV 실측 범위 (H p5~p95: 96~106, S: 77~155, V: 99~129)
_MAP_OUTLINE_HSV_LOW = np.array([88, 55, 85], dtype=np.uint8)
_MAP_OUTLINE_HSV_HIGH = np.array([128, 255, 255], dtype=np.uint8)


def extract_map_outline_mask(bgr: Optional[np.ndarray]) -> Tuple[np.ndarray, bool]:
    """POE2 화면에서 하늘색 지도 윤곽선 이진 마스크와 Tab 전체 지도 여부를 반환합니다.

    1) 중앙 영역(x: 15~85%, y: 12~82%)에 하늘색 윤곽선 픽셀이 충분하면 Tab 전체 지도(is_tab_map=True)
    2) 아니면 우측 상단 작은 미니맵(x: 74~99%, y: 2~30%)에서 추출(is_tab_map=False)
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return np.zeros((CORNER_MASK_SIZE[1], CORNER_MASK_SIZE[0]), dtype=np.uint8), False

    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return np.zeros((CORNER_MASK_SIZE[1], CORNER_MASK_SIZE[0]), dtype=np.uint8), False

    # 1) 중앙 Tab 전체 오버레이 지도 확인 (우측 상단 작은 미니맵 영역 x>=72%, y<=32%를 제외한 순수 중앙부로 판별)
    cx0, cx1 = int(w * 0.15), int(w * 0.85)
    cy0, cy1 = int(h * 0.12), int(h * 0.82)
    center_crop = bgr[cy0:cy1, cx0:cx1]
    center_hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)
    center_mask = cv2.inRange(center_hsv, _MAP_OUTLINE_HSV_LOW, _MAP_OUTLINE_HSV_HIGH)

    # 우상단 미니맵과 겹치는 우상 귀퉁이를 제외한 영역에서 Tab 지도 픽셀 수를 계산
    excl_x = max(0, int(w * 0.72) - cx0)
    excl_y = max(0, int(h * 0.32) - cy0)
    tab_check = center_mask.copy()
    if excl_x < tab_check.shape[1] and excl_y > 0:
        tab_check[:excl_y, excl_x:] = 0
    center_px = int((tab_check > 0).sum())
    min_tab_px = max(120, int(center_mask.size * 0.0020))

    if center_px >= min_tab_px:
        resized = cv2.resize(center_mask, TAB_MASK_SIZE, interpolation=cv2.INTER_AREA)
        _, clean = cv2.threshold(resized, 32, 255, cv2.THRESH_BINARY)
        return clean, True

    # 2) 우측 상단 작은 미니맵 추출
    mx0, mx1 = int(w * 0.74), int(w * 0.99)
    my0, my1 = int(h * 0.02), max(int(h * 0.02) + 32, int(h * 0.30))
    corner_crop = bgr[my0:my1, mx0:mx1]
    corner_hsv = cv2.cvtColor(corner_crop, cv2.COLOR_BGR2HSV)
    corner_mask = cv2.inRange(corner_hsv, _MAP_OUTLINE_HSV_LOW, _MAP_OUTLINE_HSV_HIGH)
    resized_c = cv2.resize(corner_mask, CORNER_MASK_SIZE, interpolation=cv2.INTER_AREA)
    _, clean_c = cv2.threshold(resized_c, 32, 255, cv2.THRESH_BINARY)
    return clean_c, False


class MinimapStitcher:
    """연속 프레임의 미니맵/Tab 지도 윤곽선을 phaseCorrelate로 이어붙여 전체 지도를 구축합니다."""

    def __init__(self, canvas_size: int = CANVAS_SIZE) -> None:
        self.canvas_size = int(canvas_size)
        self.canvas: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.pos_x: float = self.canvas_size * 0.5
        self.pos_y: float = self.canvas_size * 0.5
        self.trail: List[Tuple[float, float]] = []
        self.zone_name: str = ""
        self._prev_f32: Optional[np.ndarray] = None
        self._prev_is_tab: Optional[bool] = None
        self._hann_cache: dict[Tuple[int, int], np.ndarray] = {}

    def reset(self, zone_name: str = "") -> None:
        """새 구역 입장 시 도화지·발자취·기준 프레임을 초기화합니다."""
        self.canvas.fill(0)
        self.pos_x = self.canvas_size * 0.5
        self.pos_y = self.canvas_size * 0.5
        self.trail.clear()
        self.zone_name = (zone_name or "").strip()
        self._prev_f32 = None
        self._prev_is_tab = None

    def _get_hann(self, shape: Tuple[int, int]) -> np.ndarray:
        win = self._hann_cache.get(shape)
        if win is None:
            # cv2.createHanningWindow expects (width, height)
            win = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
            self._hann_cache[shape] = win
        return win

    def _paste_mask_at(self, mask: np.ndarray, cx: float, cy: float) -> None:
        """윤곽선 마스크를 도화지의 (cx, cy) 중심 위치에 np.maximum으로 누적 합성합니다."""
        mh, mw = mask.shape[:2]
        x0 = int(round(cx - mw * 0.5))
        y0 = int(round(cy - mh * 0.5))
        x1 = x0 + mw
        y1 = y0 + mh

        # 도화지 경계 클램핑
        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        dst_x1 = min(self.canvas_size, x1)
        dst_y1 = min(self.canvas_size, y1)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return

        src_x0 = dst_x0 - x0
        src_y0 = dst_y0 - y0
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        roi = self.canvas[dst_y0:dst_y1, dst_x0:dst_x1]
        np.maximum(roi, mask[src_y0:src_y1, src_x0:src_x1], out=roi)

    def update(self, bgr: Optional[np.ndarray], zone_name: str = "") -> Tuple[float, float]:
        """새 프레임을 받아 이동량을 추적하고 전체 지도에 누적합니다. 반환값: (moved_dx, moved_dy)."""
        clean_zone = (zone_name or "").strip()
        if clean_zone and self.zone_name and clean_zone != self.zone_name:
            self.reset(clean_zone)
        elif clean_zone and not self.zone_name:
            self.zone_name = clean_zone

        mask, is_tab = extract_map_outline_mask(bgr)
        if int((mask > 0).sum()) < 15:
            return (0.0, 0.0)

        # 부드러운 가우시안 블러로 1px 윤곽선의 FFT 위상 상관 피크를 안정화합니다.
        curr_f32 = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.8)

        # 최초 프레임 또는 Tab↔미니맵 모드 전환 시 기준 프레임만 설정
        if self._prev_f32 is None or self._prev_is_tab != is_tab or self._prev_f32.shape != curr_f32.shape:
            self._prev_f32 = curr_f32
            self._prev_is_tab = is_tab
            self._paste_mask_at(mask, self.pos_x, self.pos_y)
            if not self.trail:
                self.trail.append((self.pos_x, self.pos_y))
            return (0.0, 0.0)

        hann = self._get_hann(curr_f32.shape)
        (dx, dy), response = cv2.phaseCorrelate(self._prev_f32, curr_f32, hann)
        dist = math.hypot(dx, dy)

        # 정지 상태(dist < 0.5) 또는 노이즈/화면전환 점프(response < 0.15, dist > 60)는 무시
        if response < 0.15 or dist < 0.5 or dist > 60.0:
            return (0.0, 0.0)

        # phaseCorrelate(prev, curr)의 (dx, dy)는 지도가 화면에서 밀린 방향이므로
        # 캐릭터의 월드 이동 방향은 정반대(-dx, -dy)입니다.
        moved_dx = -float(dx)
        moved_dy = -float(dy)
        margin = 64.0
        self.pos_x = max(margin, min(self.canvas_size - margin, self.pos_x + moved_dx))
        self.pos_y = max(margin, min(self.canvas_size - margin, self.pos_y + moved_dy))

        self._paste_mask_at(mask, self.pos_x, self.pos_y)
        self.trail.append((self.pos_x, self.pos_y))
        if len(self.trail) > 2000:
            self.trail = self.trail[-2000:]
        self._prev_f32 = curr_f32
        return (moved_dx, moved_dy)

    def render_stitched_map_bgr(self, size: int = 512) -> Optional[np.ndarray]:
        """누적된 전체 지도(하늘색 벽 + 초록 발자취 + 빨강/노랑 캐릭터 위치 + 방위)를 정사각형 컬러 이미지로 렌더링합니다."""
        ys, xs = np.where(self.canvas > 0)
        if len(xs) < 10:
            return None

        min_x = int(xs.min())
        max_x = int(xs.max())
        min_y = int(ys.min())
        max_y = int(ys.max())
        if self.trail:
            txs = [p[0] for p in self.trail]
            tys = [p[1] for p in self.trail]
            min_x = min(min_x, int(math.floor(min(txs))))
            max_x = max(max_x, int(math.ceil(max(txs))))
            min_y = min(min_y, int(math.floor(min(tys))))
            max_y = max(max_y, int(math.ceil(max(tys))))

        pad = 28
        span = max(64, max(max_x - min_x, max_y - min_y) + pad * 2)
        cx_box = (min_x + max_x) * 0.5
        cy_box = (min_y + max_y) * 0.5
        half = span * 0.5

        x0 = int(round(cx_box - half))
        y0 = int(round(cy_box - half))
        x1 = x0 + span
        y1 = y0 + span

        # 도화지 경계 밖 패딩을 포함한 정사각형 크롭
        square = np.zeros((span, span), dtype=np.uint8)
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(self.canvas_size, x1)
        sy1 = min(self.canvas_size, y1)
        if sx1 > sx0 and sy1 > sy0:
            square[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1]

        out_size = max(128, int(size))
        scaled_mask = cv2.resize(square, (out_size, out_size), interpolation=cv2.INTER_AREA)

        # 검은 배경 + 밝은 하늘색(#38BDF8 -> BGR 248, 189, 56) 누적 지도 벽 윤곽선
        img = np.zeros((out_size, out_size, 3), dtype=np.uint8)
        wall_alpha = np.clip(scaled_mask.astype(np.float32) / 140.0, 0.0, 1.0)
        img[:, :, 0] = np.clip(wall_alpha * 248.0, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(wall_alpha * 189.0, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(wall_alpha * 56.0, 0, 255).astype(np.uint8)

        scale_pt = float(out_size) / float(span)

        def _to_px(px: float, py: float) -> Tuple[int, int]:
            return (
                int(round((px - x0) * scale_pt)),
                int(round((py - y0) * scale_pt)),
            )

        # 지나온 발자취 (초록색 선 #22C55E -> BGR 94, 197, 34)
        if len(self.trail) >= 2:
            pts = np.array([_to_px(px, py) for px, py in self.trail], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=False, color=(94, 197, 34), thickness=2, lineType=cv2.LINE_AA)

        # 현재 캐릭터 위치 (빨강 외곽 + 노랑 중심 십자/원)
        p_cur = _to_px(self.pos_x, self.pos_y)
        cv2.circle(img, p_cur, 7, (40, 40, 245), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, p_cur, 3, (40, 235, 255), -1, lineType=cv2.LINE_AA)
        cv2.line(img, (p_cur[0] - 11, p_cur[1]), (p_cur[0] + 11, p_cur[1]), (40, 235, 255), 1, lineType=cv2.LINE_AA)
        cv2.line(img, (p_cur[0], p_cur[1] - 11), (p_cur[0], p_cur[1] + 11), (40, 235, 255), 1, lineType=cv2.LINE_AA)

        # 4방위 표기 (N / E / S / W)
        font = cv2.FONT_HERSHEY_SIMPLEX
        col_txt = (210, 225, 240)
        cv2.putText(img, "N", (out_size // 2 - 7, 20), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "S", (out_size // 2 - 7, out_size - 10), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "W", (10, out_size // 2 + 6), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "E", (out_size - 24, out_size // 2 + 6), font, 0.6, col_txt, 2, cv2.LINE_AA)

        return img
