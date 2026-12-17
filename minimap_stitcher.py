"""POE2 실시간 미니맵 자동 이어붙이기(2D SLAM 전체 지도 스티칭) 모듈.

- 외부 AI/메모리 접근 없이 순수 cv2 + numpy로 ~2~3ms 만에 하늘색 지도 윤곽선을 추출하고
  cv2.phaseCorrelate()로 캐릭터 이동 변위를 추적해 1024x1024 도화지에 전체 지도를 누적 합성합니다.
- 누적된 전체 지도(하늘색 벽 + 초록 탐색 발자취 + 빨강/노랑 현재 위치 + N/E/S/W 방위)를
  512x512 선명한 이미지로 렌더링해 Jev/Gemini 방향 판단의 정확도를 극대화합니다.
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CANVAS_SIZE = 2048
TAB_MASK_SIZE = (896, 560)  # (w, h)
CORNER_MASK_SIZE = (384, 384)  # (w, h)
MIN_TARGET_CONFIDENCE = 0.10
_STATE_VERSION = 1


def default_stitched_map_path() -> Path:
    """앱 설치 폴더(패치 시 덮어쓰기 대상) 바깥의 사용자 영구 데이터 경로를 반환합니다."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Poe2Guide" / "stitched_map_state.npz"
    return Path.home() / ".poe2_guide" / "stitched_map_state.npz"


def default_stitched_map_dir() -> Path:
    """인스턴스 시드별 누적 전체 지도(.npz) 영구 캐시 디렉토리를 반환합니다."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Poe2Guide" / "stitched_maps"
    return Path.home() / ".poe2_guide" / "stitched_maps"


def _sanitize_instance_key(key: str) -> str:
    """인스턴스 키(예: 'G1_4__2927898530')를 안전한 파일명 스템으로 정규화합니다."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (key or "").strip())
    return cleaned.strip("._")[:80]

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_DIR_VECTORS: Dict[str, Tuple[float, float]] = {
    "N": (0.0, -1.0),
    "NE": (_INV_SQRT2, -_INV_SQRT2),
    "E": (1.0, 0.0),
    "SE": (_INV_SQRT2, _INV_SQRT2),
    "S": (0.0, 1.0),
    "SW": (-_INV_SQRT2, _INV_SQRT2),
    "W": (-1.0, 0.0),
    "NW": (-_INV_SQRT2, -_INV_SQRT2),
}

# 3D 파란 오브젝트(거점 포털·체크포인트 기둥)의 짙은 파랑(H 107~115, B-G > 40)을 차단하고
# 실제 POE2 지도 외곽 하늘색(H 92~106, B-G <= 38) + 얇은 연보라/청회 선(H 116~135)을 분리 추출하기 위한 커널
_BLOB_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_DENSE_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_GUARD_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_TIGHT_GUARD_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_HALO_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
_LINE_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_SMALL_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _filter_thin_map_lines(raw_mask: np.ndarray) -> np.ndarray:
    """형태·밀도 기반 필터로 구멍 뚫린 3D 파란 덩어리(거점·체크포인트)를 제거하고 얇은 지도선만 남깁니다."""
    # 1) 9x9 타원 오프닝(Top-Hat)으로 굵은 단색 내부 제거
    blobs = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, _BLOB_OPEN_KERNEL)
    thin = cv2.bitwise_and(raw_mask, cv2.bitwise_not(blobs))

    # 2) 로컬 17x17 밀도 > 0.36인 밀집 덩어리(룬 구멍이 있는 거점 포털·체크포인트 기둥) 차단
    density = cv2.boxFilter((raw_mask > 0).astype(np.float32), -1, (17, 17), normalize=True)
    dense_mask = cv2.dilate((density > 0.36).astype(np.uint8) * 255, _DENSE_DILATE_KERNEL)
    thin = cv2.bitwise_and(thin, cv2.bitwise_not(dense_mask))

    # 3) 연결 요소 단위 파편 노이즈(area < 16 또는 max(w,h) < 10 또는 둘레 < 20) 및 굵은 덩어리(area/perim > 2.8) 제거
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    if num_labels <= 1:
        return thin
    out = np.zeros_like(thin)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if area < 16 or max(bw, bh) < 10:
            continue
        x0 = int(stats[idx, cv2.CC_STAT_LEFT])
        y0 = int(stats[idx, cv2.CC_STAT_TOP])
        comp = labels[y0 : y0 + bh, x0 : x0 + bw] == idx
        if bw > 5 and bh > 5:
            cnts, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim = sum(cv2.arcLength(c, True) for c in cnts)
            if perim < 20.0 or (area / max(perim, 1.0)) > 2.8:
                continue
        out[y0 : y0 + bh, x0 : x0 + bw][comp] = 255
    return out


def _extract_wall_and_fog_raw(crop_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """POE2 지도의 연보라 벽선(wall_mask)과 밝은 하늘색 미탐색 안개 경계선(fog_mask)을 분리 추출합니다.

    - 동굴 폭포(H 90~94) 및 어두운 푸른 뿌리 반사광(B<130, V<125, G>R+8)은 정밀 차단합니다.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(crop_bgr.astype(np.int16))

    # 3D 파란 광원 후광(거점 포털 원형 룬·체크포인트 기둥·동굴 파란 조명/폭포) 차단:
    # 3D 광원은 주변 35x35 평균 (B-R)이 25~130으로 높지만, 2~3px 얇은 2D 지도선은 < 20!
    b_minus_r = np.clip((b - r).astype(np.float32), 0.0, 255.0)
    blue_glow_halo = cv2.blur(b_minus_r, (35, 35)) > 24.0

    # 1) 밝은 하늘색/청록색 미탐색 안개 경계선 (FOG OF WAR EDGE: 실측 H 95~107, 3D 파란 광원 후광 제외)
    fog_raw = np.where(
        (h >= 95)
        & (h <= 107)
        & (s >= 60)
        & (s <= 235)
        & (v >= 115)
        & (b >= 120)
        & (g >= 105)
        & ((b - r) >= 40)
        & ((b - g) <= 50)
        & (~blue_glow_halo),
        np.uint8(255),
        np.uint8(0),
    )

    gray = v.astype(np.float32)
    gh, gw = gray.shape[:2]
    if max(gh, gw) > 400:
        small_g = cv2.resize(gray, (max(16, gw // 2), max(16, gh // 2)), interpolation=cv2.INTER_AREA)
        bg_blur = cv2.resize(cv2.GaussianBlur(small_g, (9, 9), 0), (gw, gh), interpolation=cv2.INTER_LINEAR)
    else:
        bg_blur = cv2.GaussianBlur(gray, (15, 15), 0)
    ridge = (gray - bg_blur) > 10.0

    # 2) 얇은 연보라/청회색 진짜 벽·장애물 링 (SOLID WALL: H 114~135, 3D 파란 광원 후광 및 푸른 뿌리 반사광 차단)
    wall_raw = np.where(
        (h >= 114)
        & (h <= 135)
        & (s >= 24)
        & (s <= 110)
        & (v >= 85)
        & ((b - r) >= 10)
        & ((b - g) >= 12)
        & ((r - g) >= -8)
        & ridge
        & (~blue_glow_halo)
        & (fog_raw == 0),
        np.uint8(255),
        np.uint8(0),
    )

    # 2-b) 액트2 붉은/분홍 사막 위 반투명 연보라 전체맵 벽선(H 130~172, B<R) 지역 파랑 대비 융기 추출 (uint8 3채널 단일 SIMD 패스)
    if max(gh, gw) > 400:
        sw_s, sh_s = max(16, gw // 2), max(16, gh // 2)
        bg_bgr = cv2.resize(
            cv2.GaussianBlur(cv2.resize(crop_bgr, (sw_s, sh_s), interpolation=cv2.INTER_AREA), (9, 9), 0),
            (gw, gh),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        bg_bgr = cv2.GaussianBlur(crop_bgr, (15, 15), 0)
    db, dg, dr = cv2.split(cv2.subtract(crop_bgr, bg_bgr, dtype=cv2.CV_16S))
    sand_wall = np.where(
        (h >= 130)
        & (h <= 172)
        & (s >= 20)
        & (s <= 155)
        & (v >= 95)
        & ((b - g) >= 8)
        & (db >= 11)
        & ((db - dr) >= 10)
        & ((db - dg) >= 5)
        & (~blue_glow_halo)
        & (fog_raw == 0),
        np.uint8(255),
        np.uint8(0),
    )
    wall_raw = cv2.bitwise_or(wall_raw, sand_wall)

    combined_raw = cv2.bitwise_or(wall_raw, fog_raw)
    thin = _filter_thin_map_lines(combined_raw)
    fog_thin = cv2.morphologyEx(cv2.bitwise_and(thin, fog_raw), cv2.MORPH_CLOSE, _SMALL_CLOSE_KERNEL)
    wall_thin = cv2.morphologyEx(cv2.bitwise_and(thin, wall_raw), cv2.MORPH_CLOSE, _SMALL_CLOSE_KERNEL)
    # 두 채널이 겹치지 않도록 안개선 우선 분리
    wall_thin = cv2.bitwise_and(wall_thin, cv2.bitwise_not(fog_thin))
    return wall_thin, fog_thin


def _extract_thin_cyan_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """하위 호환 헬퍼: 연보라 벽선과 하늘색 안개선의 합집합 마스크를 반환합니다."""
    wall_m, fog_m = _extract_wall_and_fog_raw(crop_bgr)
    return cv2.bitwise_or(wall_m, fog_m)


def _resize_and_denoise_mask(raw_mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """윤곽선 마스크를 정규화 크기로 축소하고 얇은 연보라선까지 보존하면서 1~2px 고립 점 노이즈를 제거합니다."""
    resized = cv2.resize(raw_mask, target_size, interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(resized, 45, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    # 면적 3px 미만 고립 점 노이즈만 제거 (1px 얇은 대각선 벽은 100% 보존)
    keep = stats[:, cv2.CC_STAT_AREA] >= 3
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _filter_long_fog_arcs(
    fog_mask: np.ndarray,
    min_span: int = 22,
    min_arc: float = 36.0,
) -> np.ndarray:
    """체크포인트·거점 같은 작은 파란 아이콘을 제외하고 길게 이어진 하늘색 안개 호만 남깁니다."""
    if fog_mask is None or fog_mask.size == 0 or int((fog_mask > 0).sum()) == 0:
        return fog_mask
    # 나무·아이콘으로 2~3px 끊긴 긴 안개 호가 파편으로 오인되지 않도록 측정용 클로징 후 원본 마스크와 교집합
    bridged = cv2.morphologyEx(fog_mask, cv2.MORPH_CLOSE, _LINE_CLOSE_KERNEL)
    contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros_like(fog_mask)
    out = np.zeros_like(fog_mask)
    for cnt in contours:
        _, _, bw, bh = cv2.boundingRect(cnt)
        span = max(bw, bh)
        if span >= min_span:
            cv2.drawContours(out, [cnt], -1, 255, thickness=cv2.FILLED)
            continue
        # 얇은 호(fill_ratio < 0.45)이면서 둘레/길이가 충분한 경우만 보존 (작고 꽉 찬 체크포인트 아이콘 차단)
        arc_len = float(cv2.arcLength(cnt, False))
        area = float(cv2.contourArea(cnt))
        fill_ratio = area / float(max(1, bw * bh))
        if arc_len >= min_arc and fill_ratio < 0.45:
            cv2.drawContours(out, [cnt], -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(fog_mask, out)


def _has_tab_zone_text(bgr: Optional[np.ndarray]) -> bool:
    """Tab 전체 지도 전용 우측 상단 노란/황금색 구역 정보 텍스트(구역명·몬스터 레벨·리그·서버) 존재 여부를 판정합니다."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return False
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return False
    tr_y0, tr_y1 = int(h * 0.03), int(h * 0.19)
    tr_x0, tr_x1 = int(w * 0.82), int(w * 0.99)
    if tr_y1 <= tr_y0 + 8 or tr_x1 <= tr_x0 + 8:
        return False
    tr_hsv = cv2.cvtColor(bgr[tr_y0:tr_y1, tr_x0:tr_x1], cv2.COLOR_BGR2HSV)
    tr_yellow = (
        (tr_hsv[:, :, 0] >= 12)
        & (tr_hsv[:, :, 0] <= 34)
        & (tr_hsv[:, :, 1] >= 85)
        & (tr_hsv[:, :, 2] >= 115)
    )
    tr_yellow_px = int(tr_yellow.sum())
    tr_row_hits = int((tr_yellow.sum(axis=1) >= 4).sum())
    return (tr_yellow_px >= 60) and (tr_row_hits >= 6)


def extract_map_wall_and_fog_masks(bgr: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, bool]:
    """POE2 화면에서 (연보라 벽선 wall_mask, 하늘색 안개선 fog_mask, is_tab_map)을 분리 추출합니다."""
    empty_corner = np.zeros((CORNER_MASK_SIZE[1], CORNER_MASK_SIZE[0]), dtype=np.uint8)
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return empty_corner, empty_corner.copy(), False

    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return empty_corner, empty_corner.copy(), False

    # 0) Tab 전체 지도 전용 우측 상단 노란/황금색 구역 정보 텍스트 감지
    has_tab_zone_text = _has_tab_zone_text(bgr)

    # 1) 우측 상단 코너 미니맵 최우선 추출 (단, Tab 구역 정보 텍스트가 감지되면 코너 오탐 0% 차단!)
    mx0, my0, mx1, my1 = _corner_minimap_rect(w, h)
    corner_crop = bgr[my0:my1, mx0:mx1]
    cw_raw, cf_raw = _extract_wall_and_fog_raw(corner_crop)
    w_corner = _resize_and_denoise_mask(cw_raw, CORNER_MASK_SIZE)
    f_corner = _filter_long_fog_arcs(_resize_and_denoise_mask(cf_raw, CORNER_MASK_SIZE))
    w_corner = cv2.bitwise_and(w_corner, cv2.bitwise_not(f_corner))
    corner_outline_px = int((w_corner > 0).sum()) + int((f_corner > 0).sum())
    if (not has_tab_zone_text) and corner_outline_px >= 120:
        corner_hsv = cv2.cvtColor(corner_crop, cv2.COLOR_BGR2HSV)
        corner_v = corner_hsv[:, :, 2]
        if float(np.median(corner_v)) < 85.0:
            return w_corner, f_corner, False

    # 2) 우측 상단 코너 미니맵이 없거나 벽선이 부족할 때(Tab 켜짐)만 넓은 Tab 전체 오버레이 지도 확인
    cx0, cx1 = int(w * 0.04), int(w * 0.96)
    cy0, cy1 = int(h * 0.02), int(h * 0.86)
    center_crop = bgr[cy0:cy1, cx0:cx1]
    wall_raw, fog_raw = _extract_wall_and_fog_raw(center_crop)

    # Tab 전체 지도 우측 상단·중단 구역명·퀘스트 목록 영역(x>=78%, y<52%) 및 좌하단/우하단 오브(y>76%) 완전 마스킹
    ch, cw = wall_raw.shape[:2]
    right_cut = max(0, int(w * 0.78) - cx0)
    right_cut_y = max(0, int(h * 0.52) - cy0)
    if right_cut < cw and right_cut_y > 0:
        wall_raw[:right_cut_y, right_cut:] = 0
        fog_raw[:right_cut_y, right_cut:] = 0

    globe_y = max(0, int(h * 0.76) - cy0)
    globe_lx = max(0, int(w * 0.15) - cx0)
    globe_rx = max(0, int(w * 0.85) - cx0)
    if globe_y < ch:
        if globe_lx > 0:
            wall_raw[globe_y:, :globe_lx] = 0
            fog_raw[globe_y:, :globe_lx] = 0
        if globe_rx < cw:
            wall_raw[globe_y:, globe_rx:] = 0
            fog_raw[globe_y:, globe_rx:] = 0

    center_combined = cv2.bitwise_or(wall_raw, fog_raw)
    excl_x = max(0, int(w * 0.72) - cx0)
    excl_y = max(0, int(h * 0.32) - cy0)
    tab_check = center_combined.copy()
    if excl_x < tab_check.shape[1] and excl_y > 0:
        tab_check[:excl_y, excl_x:] = 0
    center_px = int((tab_check > 0).sum())
    min_tab_px = max(120, int(center_combined.size * 0.0008))

    if center_px >= min_tab_px or (has_tab_zone_text and center_px >= 40):
        w_res = _resize_and_denoise_mask(wall_raw, TAB_MASK_SIZE)
        f_res = _filter_long_fog_arcs(_resize_and_denoise_mask(fog_raw, TAB_MASK_SIZE))
        res_right_cut = int(w_res.shape[1] * 0.78)
        res_right_y = int(w_res.shape[0] * 0.52)
        w_res[:res_right_y, res_right_cut:] = 0
        f_res[:res_right_y, res_right_cut:] = 0
        w_res = cv2.bitwise_and(w_res, cv2.bitwise_not(f_res))
        return w_res, f_res, True

    # Tab 구역 정보 텍스트가 감지되었으면 절대 코너 미니맵(is_tab=False)으로 폴백하지 않음!
    if has_tab_zone_text:
        empty_tab = np.zeros((TAB_MASK_SIZE[1], TAB_MASK_SIZE[0]), dtype=np.uint8)
        return empty_tab, empty_tab.copy(), True

    return w_corner, f_corner, False


def _corner_minimap_rect(w: int, h: int) -> Tuple[int, int, int, int]:
    """POE2 우상단 코너 미니맵의 세로 높이(h) 기준 정사각형 영역 (mx0, my0, mx1, my1)을 반환합니다.

    와이드 화면(16:9 / 2048x1080)에서도 왼쪽 3D 숲과 하단 퀘스트 텍스트를 잘라내지 않도록
    가로 폭 비율 대신 세로 높이 비율(box = h * 0.232)로 정교하게 크롭합니다.
    """
    box = min(w, max(64, int(round(h * 0.232))))
    mx1 = w - max(4, int(round(h * 0.008)))
    mx0 = max(0, mx1 - box)
    my0 = max(4, int(round(h * 0.014)))
    my1 = min(h, my0 + box)
    return mx0, my0, mx1, my1


def extract_map_outline_mask(bgr: Optional[np.ndarray]) -> Tuple[np.ndarray, bool]:
    """하위 호환 헬퍼: (벽선 | 안개선 합집합 마스크, is_tab_map)을 반환합니다."""
    wall_m, fog_m, is_tab = extract_map_wall_and_fog_masks(bgr)
    return cv2.bitwise_or(wall_m, fog_m), is_tab


def detect_player_cross_offset(corner_bgr: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """코너 미니맵 BGR 이미지에서 주황/금색 플레이어 × 아이콘의 중심 대비 오프셋 (dx, dy)를 검출합니다."""
    if corner_bgr is None or not isinstance(corner_bgr, np.ndarray) or corner_bgr.ndim != 3:
        return None
    mh, mw = corner_bgr.shape[:2]
    border = 20
    if mw <= border * 2 + 10 or mh <= border * 2 + 10:
        return None

    inner = corner_bgr[border : mh - border, border : mw - border]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 6)
        & (hsv[:, :, 0] <= 26)
        & (hsv[:, :, 1] >= 135)
        & (hsv[:, :, 2] >= 150)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    center_x = mw * 0.5
    center_y = mh * 0.5
    best_offset: Optional[Tuple[float, float]] = None
    best_d2 = 1e18

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 6 or area > 140:
            continue
        if bw < 4 or bw > 22 or bh < 4 or bh > 22:
            continue
        aspect = float(bw) / float(max(1, bh))
        if aspect < 0.5 or aspect > 2.0:
            continue
        cx = float(border) + float(centroids[i][0])
        cy = float(border) + float(centroids[i][1])
        ox = cx - center_x
        oy = cy - center_y
        d2 = ox * ox + oy * oy
        if d2 < best_d2:
            best_d2 = d2
            best_offset = (ox, oy)

    return best_offset


def extract_corner_minimap_patch(bgr: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """우상단 코너 미니맵(x: 74~99%, y: 2~30%)의 원본 컬러 BGR 패치(384x384)와 내용 마스크를 추출합니다.

    - 바깥 6px UI 테두리 제외
    - 탐색된 회색 바닥(V>=18)·연보라 벽·하늘색 안개 호·체크포인트/거점 아이콘만 content_mask로 포함
    - 중앙 캐릭터 주황 X 마커는 주변 바닥색으로 인페인팅해 이동 시 잔상을 남기지 않음
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None, None
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return None, None
    # 이중 안전가드: Tab 전체 지도 우상단 구역 정보 텍스트가 감지되면 코너 미니맵 패치 추출 즉시 차단
    if _has_tab_zone_text(bgr):
        return None, None

    mx0, my0, mx1, my1 = _corner_minimap_rect(w, h)
    crop = bgr[my0:my1, mx0:mx1]
    if crop.size == 0:
        return None, None

    interp = cv2.INTER_AREA if max(crop.shape[:2]) > max(CORNER_MASK_SIZE) else cv2.INTER_LINEAR
    patch = cv2.resize(crop, CORNER_MASK_SIZE, interpolation=interp)

    # 1) 중앙 캐릭터 주황 X 마커(±44px 영역 내 주황/노랑 픽셀) 제거 -> 이동 시 잔상 원천 차단
    ph, pw = patch.shape[:2]
    cx, cy = pw // 2, ph // 2
    r_box = 44
    sub = patch[max(0, cy - r_box) : min(ph, cy + r_box), max(0, cx - r_box) : min(pw, cx + r_box)]
    sub_hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    x_marker = (
        (sub_hsv[:, :, 0] >= 5)
        & (sub_hsv[:, :, 0] <= 32)
        & (sub_hsv[:, :, 1] >= 110)
        & (sub_hsv[:, :, 2] >= 110)
    )
    if int(x_marker.sum()) > 0:
        x_u8 = cv2.dilate(x_marker.astype(np.uint8) * 255, _TIGHT_GUARD_KERNEL)
        sub_clean = cv2.inpaint(sub, x_u8, 3, cv2.INPAINT_TELEA)
        patch[max(0, cy - r_box) : min(ph, cy + r_box), max(0, cx - r_box) : min(pw, cx + r_box)] = sub_clean

    # 2) 탐색된 미니맵 내용 마스크 (회색 통로 V>=18 + 벽 + 안개 호 + 아이콘; 순수 검정 미탐색 외곽 제외)
    max_ch = patch.max(axis=2)
    content = (max_ch >= 18).astype(np.uint8) * 255
    content = cv2.morphologyEx(content, cv2.MORPH_OPEN, _TIGHT_GUARD_KERNEL)
    # UI 테두리 직선 및 미니맵 경계에 핀 고정된 퀘스트/주황 문 아이콘 잔상 차단 (사방 24px / 8.5% 여백 제외)
    border = max(24, int(round(min(ph, pw) * 0.085)))
    content[:border, :] = 0
    content[-border:, :] = 0
    content[:, :border] = 0
    content[:, -border:] = 0
    return patch, content


def extract_map_portals(
    bgr: Optional[np.ndarray],
    is_tab_map: bool = True,
    wall_mask: Optional[np.ndarray] = None,
) -> List[Tuple[float, float]]:
    """지도 위 주황색 구역 입구(포털 문) 아이콘 중심 좌표를 정규화 마스크 좌표계로 추출합니다.

    - 화면 중앙(캐릭터 황금 날개·이펙트·주황 X 마커) 가로 ±8% · 세로 ±10% 영역 제외
    - wall_mask가 주어지면 반경 18px 이내에 실제 지도 벽선이 있는 후보만 인정(허공 횃불·스킬 불꽃 차단)
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return []
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return []

    if is_tab_map:
        cx0, cx1 = int(w * 0.04), int(w * 0.96)
        cy0, cy1 = int(h * 0.02), int(h * 0.86)
        crop = bgr[cy0:cy1, cx0:cx1]
        mw, mh = TAB_MASK_SIZE
        # 넓은 Tab 크롭(x 4~96%, y 2~86%) 기준 캐릭터 위치는 (0.50, 0.58) 부근
        player_rel_x, player_rel_y = 0.50, 0.58
        excl_rx, excl_ry, player_excl_r = 0.065, 0.085, 0.085
    else:
        mx0, mx1 = int(w * 0.74), int(w * 0.99)
        my0, my1 = int(h * 0.02), max(int(h * 0.02) + 32, int(h * 0.30))
        crop = bgr[my0:my1, mx0:mx1]
        mw, mh = CORNER_MASK_SIZE
        player_rel_x, player_rel_y = 0.50, 0.50
        excl_rx, excl_ry, player_excl_r = 0.08, 0.10, 0.09

    ch, cw = crop.shape[:2]
    if ch < 20 or cw < 20:
        return []

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    orange_hsv = cv2.inRange(
        hsv,
        np.array([5, 150, 170], dtype=np.uint8),
        np.array([20, 255, 255], dtype=np.uint8),
    )
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    orange_bgr = (r >= 175) & ((r - b) >= 95) & (g >= 55) & (g <= 180)
    mask = np.where((orange_hsv > 0) & orange_bgr, np.uint8(255), np.uint8(0))

    has_wall_check = (
        wall_mask is not None
        and isinstance(wall_mask, np.ndarray)
        and wall_mask.ndim == 2
        and int((wall_mask > 0).sum()) >= 15
    )

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    portals: List[Tuple[float, float]] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 10 or area > 550 or bw <= 0 or bh <= 0:
            continue
        # 문 아이콘의 세로 직사각형 형태(0.68 <= h/w <= 2.2)만 허용해 가로 불꽃·이펙트 차단
        h_over_w = float(bh) / float(bw)
        if not (0.68 <= h_over_w <= 2.2):
            continue
        fill_ratio = float(area) / float(bw * bh)
        if fill_ratio < 0.50:
            continue

        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        rel_x = cx / float(cw)
        rel_y = cy / float(ch)
        # 화면 중앙(캐릭터 날개·불꽃·주황 X 마커) 제외
        if (abs(rel_x - player_rel_x) <= excl_rx and abs(rel_y - player_rel_y) <= excl_ry) or (
            math.hypot(rel_x - player_rel_x, rel_y - player_rel_y) <= player_excl_r
        ):
            continue

        px_m = rel_x * float(mw)
        py_m = rel_y * float(mh)

        # 지도 벽선(wall_mask)과 반경 24px 이내로 인접한 주황 문 아이콘만 후보 인정
        if has_wall_check and wall_mask is not None:
            wm_h, wm_w = wall_mask.shape[:2]
            wx_i = int(round(rel_x * float(wm_w)))
            wy_i = int(round(rel_y * float(wm_h)))
            # 896x560 HD 마스크 기준 ~62px(기존 256x160 기준 ~18px 환산) 이내에 벽선이 있는 후보만 인정
            rad = max(24, int(round(min(wm_w, wm_h) * 0.11)))
            x_lo, x_hi = max(0, wx_i - rad), min(wm_w, wx_i + rad + 1)
            y_lo, y_hi = max(0, wy_i - rad), min(wm_h, wy_i + rad + 1)
            if int((wall_mask[y_lo:y_hi, x_lo:x_hi] > 0).sum()) == 0:
                continue

        portals.append((px_m, py_m))

    return portals


def _vector_to_8dir(dx: float, dy: float) -> str:
    """도화지 벡터 (dx, dy)를 8방위 문자열(N, NE, E, SE, S, SW, W, NW)로 변환합니다."""
    angle_deg = math.degrees(math.atan2(dy, dx))
    # 0=E, 45=SE, 90=S, 135=SW, ±180=W, -135=NW, -90=N, -45=NE
    dirs = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    idx = int(round(angle_deg / 45.0)) % 8
    return dirs[idx]


class MinimapStitcher:
    """연속 프레임의 미니맵/Tab 지도 윤곽선을 phaseCorrelate로 이어붙여 전체 지도를 구축합니다."""

    def __init__(
        self,
        canvas_size: int = CANVAS_SIZE,
        persist_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        max_cached_instances: int = 12,
        allow_tab_assist: bool = True,
    ) -> None:
        self.canvas_size = int(canvas_size)
        self.persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        self.max_cached_instances: int = max(1, int(max_cached_instances))
        self.allow_tab_assist: bool = bool(allow_tab_assist)
        self._save_interval_sec: float = 3.0
        self._last_save_ts: float = 0.0
        self._conf: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self.wall_canvas: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self._fog_conf: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self.fog_canvas: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.canvas: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        # 원본 컬러 모자이크 도화지: priority 0=미탐색 빈 곳, 1=Tab 어시스트, 2=코너 미니맵 원본(최우선)
        self.mosaic_bgr: np.ndarray = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        self.mosaic_priority: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.pos_x: float = self.canvas_size * 0.5
        self.pos_y: float = self.canvas_size * 0.5
        self.player_offset_x: float = 0.0
        self.player_offset_y: float = 0.0
        self.start_x: float = self.canvas_size * 0.5
        self.start_y: float = self.canvas_size * 0.5
        self._start_recorded: bool = False
        # 내부 전용 방문 히트맵 (사용자 화면에는 그리지 않고 BFS 보행 가능 영역·컨텍스트 계산에만 사용)
        self.visited_mask: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.trail: List[Tuple[float, float]] = []
        self.portals: List[Tuple[float, float]] = []
        self._portal_candidates: List[Tuple[float, float, int]] = []
        self.landmarks: List[Tuple[float, float]] = []
        self._subfloors: Dict[int, Dict[str, Any]] = {}
        self.subfloor_index: int = 0
        self._vel_x: float = 0.0
        self._vel_y: float = 0.0
        self.zone_name: str = ""
        self.instance_key: str = ""
        self._prev_f32: Optional[np.ndarray] = None
        self._prev_is_tab: Optional[bool] = None
        self._lost_streak: int = 0
        self.needs_tab_recalibration: bool = False
        self.last_tab_recalibrated_ts: float = 0.0
        self._hann_cache: dict[Tuple[int, int], np.ndarray] = {}
        self._mode_scale: Dict[bool, float] = {True: 1.0, False: 1.0}
        self._tab_scale_learned: bool = False
        self._target_dir: str = "NONE"
        self._target_conf: float = 0.0
        self._target_world_pos: Optional[Tuple[float, float]] = None

        self._load_persisted_tab_scale()
        # 시작 시 마지막 활성 인스턴스 지도 자동 복원 (cache_dir 우선, 없으면 persist_path)
        restored = False
        if self.cache_dir is not None:
            restored = self._restore_last_active_instance()
        if not restored and self.persist_path is not None and self.persist_path.is_file():
            self.load_state()

    def _tab_scale_meta_path(self) -> Optional[Path]:
        if self.cache_dir is not None:
            return self.cache_dir / "_tab_scale.json"
        if self.persist_path is not None:
            return self.persist_path.parent / "_tab_scale.json"
        return None

    def _load_persisted_tab_scale(self) -> None:
        fp = self._tab_scale_meta_path()
        if fp is None or not fp.is_file():
            return
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            sc = float(data.get("tab_scale", 1.0))
            if 0.5 <= sc <= 2.0:
                self._mode_scale[True] = sc
                self._tab_scale_learned = bool(data.get("learned", True))
        except Exception:
            pass

    def _save_persisted_tab_scale(self) -> None:
        fp = self._tab_scale_meta_path()
        if fp is None:
            return
        try:
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(
                json.dumps({"tab_scale": float(self._mode_scale.get(True, 1.0)), "learned": True}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _instance_file(self, instance_key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_key = _sanitize_instance_key(instance_key)
        if not safe_key:
            return None
        return self.cache_dir / f"{safe_key}.npz"

    def _last_active_meta_path(self) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "_last_active.json"

    def _write_last_active_meta(self) -> None:
        meta_path = self._last_active_meta_path()
        if meta_path is None:
            return
        try:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = meta_path.with_suffix(".json.tmp")
            payload = {
                "instance_key": self.instance_key,
                "zone_name": self.zone_name,
                "updated_at": time.time(),
            }
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, meta_path)
        except Exception:
            pass

    def _restore_last_active_instance(self) -> bool:
        meta_path = self._last_active_meta_path()
        if meta_path is None or not meta_path.is_file():
            return False
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            last_key = _sanitize_instance_key(str(data.get("instance_key") or ""))
            if not last_key:
                return False
            inst_file = self._instance_file(last_key)
            if inst_file is not None and inst_file.is_file() and self.load_state(inst_file):
                self.instance_key = last_key
                return True
        except Exception:
            return False
        return False

    def _prune_old_instance_caches(self) -> None:
        """인스턴스 캐시 디렉토리에 최근 max_cached_instances개만 남기고 오래된 .npz를 정리합니다."""
        if self.cache_dir is None or not self.cache_dir.is_dir():
            return
        try:
            active_name = f"{_sanitize_instance_key(self.instance_key)}.npz" if self.instance_key else ""
            files = sorted(
                (p for p in self.cache_dir.glob("*.npz") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in files[self.max_cached_instances :]:
                if active_name and old.name == active_name:
                    continue
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def _save_to_file(self, target: Path) -> bool:
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            trail_arr = (
                np.asarray(self.trail, dtype=np.float64).reshape(-1, 2)
                if self.trail
                else np.zeros((0, 2), dtype=np.float64)
            )
            portals_arr = (
                np.asarray(self.portals, dtype=np.float64).reshape(-1, 2)
                if self.portals
                else np.zeros((0, 2), dtype=np.float64)
            )
            with tmp_path.open("wb") as f:
                np.savez_compressed(
                    f,
                    version=np.int32(_STATE_VERSION),
                    conf=self._conf.astype(np.float32, copy=False),
                    fog_conf=self._fog_conf.astype(np.float32, copy=False),
                    mosaic_bgr=self.mosaic_bgr,
                    mosaic_priority=self.mosaic_priority,
                    pos=np.array([self.pos_x, self.pos_y], dtype=np.float64),
                    start_pos=np.array([self.start_x, self.start_y], dtype=np.float64),
                    visited_mask=self.visited_mask,
                    trail=trail_arr,
                    portals=portals_arr,
                    zone_name=np.array(self.zone_name),
                    instance_key=np.array(self.instance_key),
                    mode_scale=np.array(
                        [self._mode_scale.get(True, 1.0), self._mode_scale.get(False, 1.0)],
                        dtype=np.float64,
                    ),
                    target_dir=np.array(self._target_dir),
                    target_conf=np.float64(self._target_conf),
                    target_world_pos=(
                        np.array([self._target_world_pos[0], self._target_world_pos[1]], dtype=np.float64)
                        if self._target_world_pos is not None
                        else np.zeros((0,), dtype=np.float64)
                    ),
                )
            os.replace(tmp_path, target)
            return True
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    def save_state(self, path: Optional[Path] = None) -> bool:
        """누적 전체 지도·신뢰도·위치·발자취·구역·예측 목적지를 원자적으로 디스크에 저장합니다."""
        if path is not None:
            ok = self._save_to_file(Path(path))
            if ok:
                self._last_save_ts = time.monotonic()
            return ok

        saved_any = False
        if self.cache_dir is not None and self.instance_key:
            inst_file = self._instance_file(self.instance_key)
            if inst_file is not None and self._save_to_file(inst_file):
                saved_any = True
                self._write_last_active_meta()
                self._prune_old_instance_caches()

        if self.persist_path is not None:
            if self._save_to_file(self.persist_path):
                saved_any = True

        if saved_any:
            self._last_save_ts = time.monotonic()
        return saved_any

    def load_state(self, path: Optional[Path] = None) -> bool:
        """디스크에 저장된 누적 전체 지도 상태를 복원합니다(손상·버전 불일치 시 안전 무시)."""
        target = Path(path) if path is not None else self.persist_path
        if target is None or not target.is_file():
            return False
        try:
            with np.load(target, allow_pickle=False) as data:
                ver = int(data["version"])
                if ver != _STATE_VERSION:
                    return False
                conf = np.asarray(data["conf"], dtype=np.float32)
                if conf.shape != (self.canvas_size, self.canvas_size):
                    return False
                if "fog_conf" in data.files:
                    fog_conf = np.asarray(data["fog_conf"], dtype=np.float32)
                    if fog_conf.shape != (self.canvas_size, self.canvas_size):
                        fog_conf = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
                else:
                    fog_conf = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
                if "mosaic_bgr" in data.files and "mosaic_priority" in data.files:
                    m_bgr = np.asarray(data["mosaic_bgr"], dtype=np.uint8)
                    m_prio = np.asarray(data["mosaic_priority"], dtype=np.uint8)
                    if (
                        m_bgr.shape != (self.canvas_size, self.canvas_size, 3)
                        or m_prio.shape != (self.canvas_size, self.canvas_size)
                    ):
                        m_bgr = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
                        m_prio = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
                else:
                    m_bgr = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
                    m_prio = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
                pos = np.asarray(data["pos"], dtype=np.float64).reshape(-1)
                if pos.size < 2:
                    return False
                trail_arr = np.asarray(data["trail"], dtype=np.float64).reshape(-1, 2)
                portals_arr = (
                    np.asarray(data["portals"], dtype=np.float64).reshape(-1, 2)
                    if "portals" in data.files
                    else np.zeros((0, 2), dtype=np.float64)
                )
                zone_name = str(data["zone_name"].item())
                inst_key = str(data["instance_key"].item()) if "instance_key" in data.files else ""
                ms_arr = np.asarray(data["mode_scale"], dtype=np.float64).reshape(-1)
                target_dir = str(data["target_dir"].item())
                target_conf = float(data["target_conf"])
                twp_arr = (
                    np.asarray(data["target_world_pos"], dtype=np.float64).reshape(-1)
                    if "target_world_pos" in data.files
                    else np.zeros((0,), dtype=np.float64)
                )
                start_pos_arr = (
                    np.asarray(data["start_pos"], dtype=np.float64).reshape(-1)
                    if "start_pos" in data.files
                    else np.zeros((0,), dtype=np.float64)
                )
                if "visited_mask" in data.files:
                    v_mask = np.asarray(data["visited_mask"], dtype=np.uint8)
                    if v_mask.shape != (self.canvas_size, self.canvas_size):
                        v_mask = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
                else:
                    v_mask = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)

            self._conf = np.clip(conf, 0.0, 1.0).astype(np.float32)
            self.wall_canvas = (self._conf >= 0.45).astype(np.uint8) * 255
            self._fog_conf = np.clip(fog_conf, 0.0, 1.0).astype(np.float32)
            self.fog_canvas = (self._fog_conf >= 0.45).astype(np.uint8) * 255
            self.canvas = cv2.bitwise_or(self.wall_canvas, self.fog_canvas)
            self.mosaic_bgr = m_bgr
            self.mosaic_priority = m_prio
            self.pos_x = float(max(0.0, min(self.canvas_size - 1.0, pos[0])))
            self.pos_y = float(max(0.0, min(self.canvas_size - 1.0, pos[1])))
            self.trail = [(float(x), float(y)) for x, y in trail_arr]
            if start_pos_arr.size >= 2:
                self.start_x = float(max(0.0, min(self.canvas_size - 1.0, start_pos_arr[0])))
                self.start_y = float(max(0.0, min(self.canvas_size - 1.0, start_pos_arr[1])))
                self._start_recorded = True
            elif self.trail:
                self.start_x, self.start_y = self.trail[0]
                self._start_recorded = True
            else:
                self.start_x, self.start_y = self.pos_x, self.pos_y
                self._start_recorded = False
            self.visited_mask = v_mask
            if int((self.visited_mask > 0).sum()) == 0 and self.trail:
                for tx_v, ty_v in self.trail:
                    cv2.circle(self.visited_mask, (int(round(tx_v)), int(round(ty_v))), 36, 255, -1)
            self.portals = [(float(x), float(y)) for x, y in portals_arr][:20]
            self.zone_name = zone_name.strip()
            if inst_key.strip():
                self.instance_key = _sanitize_instance_key(inst_key)
            self._mode_scale = {
                True: float(ms_arr[0]) if ms_arr.size >= 1 else 1.0,
                False: float(ms_arr[1]) if ms_arr.size >= 2 else 1.0,
            }
            self.set_predicted_direction(target_dir, target_conf)
            if twp_arr.size >= 2 and self._target_dir in _DIR_VECTORS and self._target_conf >= MIN_TARGET_CONFIDENCE:
                self._target_world_pos = (
                    float(max(0.0, min(self.canvas_size - 1.0, twp_arr[0]))),
                    float(max(0.0, min(self.canvas_size - 1.0, twp_arr[1]))),
                )
            self._prev_f32 = None
            self._prev_is_tab = None
            self._lost_streak = 0
            self.needs_tab_recalibration = False
            return True
        except Exception:
            return False

    def _maybe_auto_save(self, force: bool = False) -> None:
        if self.persist_path is None and self.cache_dir is None:
            return
        now = time.monotonic()
        if force or (now - self._last_save_ts) >= self._save_interval_sec:
            self.save_state()

    def _clear_canvas_in_memory(self, zone_name: str = "") -> None:
        self._conf.fill(0.0)
        self.wall_canvas.fill(0)
        self._fog_conf.fill(0.0)
        self.fog_canvas.fill(0)
        self.canvas.fill(0)
        self.mosaic_bgr.fill(0)
        self.mosaic_priority.fill(0)
        self.pos_x = self.canvas_size * 0.5
        self.pos_y = self.canvas_size * 0.5
        self.player_offset_x = 0.0
        self.player_offset_y = 0.0
        self.start_x = self.canvas_size * 0.5
        self.start_y = self.canvas_size * 0.5
        self._start_recorded = False
        self.visited_mask.fill(0)
        self.trail.clear()
        self.portals.clear()
        self._portal_candidates.clear()
        self.landmarks.clear()
        self._subfloors.clear()
        self.subfloor_index = 0
        self._vel_x = 0.0
        self._vel_y = 0.0
        self.zone_name = (zone_name or "").strip()
        self._prev_f32 = None
        self._prev_is_tab = None
        self._lost_streak = 0
        self.needs_tab_recalibration = False
        saved_tab_sc = float(self._mode_scale.get(True, 1.0)) if self._tab_scale_learned else 1.0
        self._mode_scale = {True: saved_tab_sc, False: 1.0}
        self._target_dir = "NONE"
        self._target_conf = 0.0
        self._target_world_pos = None

    def _snapshot_current_floor(self) -> Dict[str, Any]:
        """현재 층의 도화지·모자이크·위치·발자취·포털·랜드마크 스냅샷을 복사해 반환합니다."""
        return {
            "wall_canvas": self.wall_canvas.copy(),
            "fog_canvas": self.fog_canvas.copy(),
            "canvas": self.canvas.copy(),
            "_conf": self._conf.copy(),
            "_fog_conf": self._fog_conf.copy(),
            "mosaic_bgr": self.mosaic_bgr.copy(),
            "mosaic_priority": self.mosaic_priority.copy(),
            "visited_mask": self.visited_mask.copy(),
            "pos_x": float(self.pos_x),
            "pos_y": float(self.pos_y),
            "start_x": float(self.start_x),
            "start_y": float(self.start_y),
            "_start_recorded": bool(self._start_recorded),
            "player_offset_x": float(self.player_offset_x),
            "player_offset_y": float(self.player_offset_y),
            "trail": list(self.trail),
            "portals": list(self.portals),
            "landmarks": list(self.landmarks),
            "_target_dir": str(self._target_dir),
            "_target_conf": float(self._target_conf),
            "_target_world_pos": self._target_world_pos,
        }

    def _restore_floor_snapshot(self, snap: Dict[str, Any]) -> None:
        """백업된 층 스냅샷을 현재 활성 도화지로 복원합니다."""
        self.wall_canvas = snap["wall_canvas"].copy()
        self.fog_canvas = snap["fog_canvas"].copy()
        self.canvas = snap["canvas"].copy()
        self._conf = snap["_conf"].copy()
        self._fog_conf = snap["_fog_conf"].copy()
        self.mosaic_bgr = snap["mosaic_bgr"].copy()
        self.mosaic_priority = snap["mosaic_priority"].copy()
        self.visited_mask = snap["visited_mask"].copy()
        self.pos_x = float(snap["pos_x"])
        self.pos_y = float(snap["pos_y"])
        self.start_x = float(snap["start_x"])
        self.start_y = float(snap["start_y"])
        self._start_recorded = bool(snap["_start_recorded"])
        self.player_offset_x = float(snap["player_offset_x"])
        self.player_offset_y = float(snap["player_offset_y"])
        self.trail = list(snap["trail"])
        self.portals = list(snap["portals"])
        self.landmarks = list(snap.get("landmarks", []))
        self._target_dir = str(snap.get("_target_dir", "NONE"))
        self._target_conf = float(snap.get("_target_conf", 0.0))
        self._target_world_pos = snap.get("_target_world_pos")
        self._vel_x = 0.0
        self._vel_y = 0.0

    def _clear_current_floor_canvas(self) -> None:
        """_subfloors 백업은 보존한 채 현재 층의 도화지만 새 층용으로 깨끗하게 초기화합니다."""
        self.wall_canvas.fill(0)
        self.fog_canvas.fill(0)
        self.canvas.fill(0)
        self._conf.fill(0.0)
        self._fog_conf.fill(0.0)
        self.mosaic_bgr.fill(0)
        self.mosaic_priority.fill(0)
        self.visited_mask.fill(0)
        self.pos_x = self.canvas_size * 0.5
        self.pos_y = self.canvas_size * 0.5
        self.start_x = self.canvas_size * 0.5
        self.start_y = self.canvas_size * 0.5
        self._start_recorded = False
        self.player_offset_x = 0.0
        self.player_offset_y = 0.0
        self.trail.clear()
        self.portals.clear()
        self._portal_candidates.clear()
        self.landmarks.clear()
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._target_dir = "NONE"
        self._target_conf = 0.0
        self._target_world_pos = None

    def _relocalize_on_subfloor(
        self,
        mask: np.ndarray,
        min_score: float = 0.42,
    ) -> Optional[Tuple[int, float, float]]:
        """백업된 다른 층(_subfloors) 도화지들 중 현재 미니맵과 일치하는 기존 층을 탐색합니다."""
        if not self._subfloors or int((mask > 0).sum()) < 40:
            return None
        mh, mw = mask.shape[:2]
        ds = 4
        mask_blur = cv2.GaussianBlur(mask, (5, 5), 0)
        mask_ds = cv2.resize(
            mask_blur,
            (max(8, mw // ds), max(8, mh // ds)),
            interpolation=cv2.INTER_AREA,
        )
        if float(mask_ds.std()) < 1e-3:
            return None

        best_val = float(min_score)
        best_hit: Optional[Tuple[int, float, float]] = None
        margin = 64.0
        for fidx, snap in self._subfloors.items():
            if fidx == self.subfloor_index:
                continue
            f_canvas = snap.get("canvas")
            if f_canvas is None:
                continue
            ys, xs = np.where(f_canvas > 0)
            if len(xs) < 150:
                continue
            pad = max(mh, mw) // 2 + 16
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(self.canvas_size, int(xs.max()) + pad)
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(self.canvas_size, int(ys.max()) + pad)
            roi = f_canvas[y0:y1, x0:x1]
            if roi.shape[0] < mh or roi.shape[1] < mw:
                continue
            roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
            roi_ds = cv2.resize(
                roi_blur,
                (max(16, roi.shape[1] // ds), max(16, roi.shape[0] // ds)),
                interpolation=cv2.INTER_AREA,
            )
            if roi_ds.shape[0] < mask_ds.shape[0] or roi_ds.shape[1] < mask_ds.shape[1]:
                continue
            if float(roi_ds.std()) < 1e-3:
                continue
            res = cv2.matchTemplate(roi_ds, mask_ds, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) >= best_val:
                best_val = float(max_val)
                ex = max(margin, min(self.canvas_size - margin, float(x0 + max_loc[0] * ds + mw * 0.5)))
                ey = max(margin, min(self.canvas_size - margin, float(y0 + max_loc[1] * ds + mh * 0.5)))
                best_hit = (int(fidx), ex, ey)
        return best_hit

    def switch_instance(self, zone_name: str, instance_key: str) -> bool:
        """인스턴스(area + seed) 전환 시 이전 지도를 저장하고, 재입장이면 복원·새 시드면 초기화합니다.

        Returns:
            True: 기존 캐시에서 이전 지도를 복원한 경우
            False: 동일 인스턴스 유지 또는 새 빈 지도로 초기화한 경우
        """
        new_key = _sanitize_instance_key(instance_key)
        clean_zone = (zone_name or "").strip()

        if not new_key:
            if clean_zone and clean_zone != self.zone_name:
                self.reset(clean_zone)
            return False

        # 같은 인스턴스(area + seed 일치)면 기존 도화지를 그대로 유지
        if new_key == self.instance_key:
            if clean_zone:
                self.zone_name = clean_zone
            return False

        # 다른 인스턴스로 떠나기 전에 현재 그려진 벽이 있으면 디스크에 저장
        if self.instance_key and int((self.canvas > 0).sum()) > 0:
            self.save_state()

        # 새 인스턴스 키의 캐시가 있으면 복원, 없으면(새 맵 또는 인스턴스 리셋으로 시드 변경) 빈 맵 시작
        inst_file = self._instance_file(new_key)
        if inst_file is not None and inst_file.is_file() and self.load_state(inst_file):
            self.instance_key = new_key
            if clean_zone:
                self.zone_name = clean_zone
            self._write_last_active_meta()
            if self.persist_path is not None:
                self._save_to_file(self.persist_path)
            return True

        self._clear_canvas_in_memory(clean_zone)
        self.instance_key = new_key
        self._write_last_active_meta()
        if self.persist_path is not None:
            self._save_to_file(self.persist_path)
        return False

    def reset(self, zone_name: str = "", clear_instance_cache: bool = False) -> None:
        """새 구역 입장 또는 수동 초기화 시 도화지·신뢰도 맵·발자취·기준 프레임·예측 목적지를 초기화합니다."""
        self._clear_canvas_in_memory(zone_name)
        if clear_instance_cache and self.cache_dir is not None and self.instance_key:
            inst_file = self._instance_file(self.instance_key)
            if inst_file is not None and inst_file.is_file():
                try:
                    inst_file.unlink()
                except OSError:
                    pass
            if self.persist_path is not None:
                self._save_to_file(self.persist_path)
            return
        self._maybe_auto_save(force=True)

    def set_predicted_direction(self, direction: str, confidence: float) -> None:
        """Jev/Gemini가 판단한 8방향과 신뢰도를 저장하고, 맵 위 예상 목적지 월드 좌표를 고정(anchor)합니다."""
        d = str(direction or "NONE").strip().upper()
        c = max(0.0, min(1.0, float(confidence or 0.0)))
        self._target_world_pos = None
        if d in _DIR_VECTORS and c >= MIN_TARGET_CONFIDENCE:
            self._target_dir = d
            self._target_conf = c
            self._target_world_pos = self._compute_frontier_target()
        else:
            self._target_dir = "NONE"
            self._target_conf = 0.0

    def _project_beyond_fog(self, start_x: float, start_y: float, vx: float, vy: float) -> Tuple[float, float]:
        """시작점(하늘색 안개 경계 또는 현재 위치)에서 (vx, vy) 방향으로 미탐색 빈 영역(mosaic_priority==0)으로 +90~150px 투사합니다."""
        has_mosaic = int((self.mosaic_priority > 0).sum()) >= 50
        if not has_mosaic:
            tx = max(24.0, min(self.canvas_size - 24.0, start_x))
            ty = max(24.0, min(self.canvas_size - 24.0, start_y))
            return (tx, ty)

        # 이미 밝혀진 영역(mosaic_priority > 0)을 벗어나 미탐색 경계 바로 바깥 근처(+25~45px, 플레이어 기준 48~240px)에 안착
        unexplored_run = 0.0
        best_x, best_y = start_x, start_y
        for step_d in range(6, 220, 6):
            cx_t = start_x + vx * float(step_d)
            cy_t = start_y + vy * float(step_d)
            if not (24.0 <= cx_t <= self.canvas_size - 24.0 and 24.0 <= cy_t <= self.canvas_size - 24.0):
                break
            ix, iy = int(round(cx_t)), int(round(cy_t))
            dist_from_player = math.hypot(cx_t - self.pos_x, cy_t - self.pos_y)
            if dist_from_player > 240.0:
                break
            if int(self.mosaic_priority[iy, ix]) == 0:
                unexplored_run += 6.0
                best_x, best_y = cx_t, cy_t
                if unexplored_run >= 30.0 and dist_from_player >= 48.0:
                    break
            else:
                unexplored_run = 0.0
        # 플레이어 기준 최대 240px · 최소 48px 합리적 범위로 클램프해 벽 너머 먼 공백 튕김 방지
        ddx, ddy = best_x - self.pos_x, best_y - self.pos_y
        dd = math.hypot(ddx, ddy)
        if dd > 240.0:
            scale_d = 240.0 / dd
            best_x = self.pos_x + ddx * scale_d
            best_y = self.pos_y + ddy * scale_d
        elif dd < 48.0:
            best_x = self.pos_x + vx * 60.0
            best_y = self.pos_y + vy * 60.0
        tx = max(24.0, min(self.canvas_size - 24.0, best_x))
        ty = max(24.0, min(self.canvas_size - 24.0, best_y))
        return (tx, ty)

    def _compute_frontier_target(self) -> Optional[Tuple[float, float]]:
        """현재 캐릭터 도화지 위치에서 예측 8방향의 미탐색 안개 너머 목적지 좌표 (tx, ty)를 계산합니다."""
        vec = _DIR_VECTORS.get(self._target_dir)
        if vec is None or self._target_conf < MIN_TARGET_CONFIDENCE:
            return None
        vx, vy = vec

        # 1) 열린 하늘색 안개선(frontier_points)이 있으면 벽 너머 먼 검은 공백으로 튕기지 않고
        #    실제 열린 안개 경계 fp 자체(또는 안개 바깥 최대 +12px 이내)에 정확히 고정!
        open_info = self.analyze_open_directions()
        fp = open_info["frontier_points"].get(self._target_dir)
        if fp is not None:
            fx, fy = float(fp[0]), float(fp[1])
            best_x, best_y = fx, fy
            if int((self.mosaic_priority > 0).sum()) >= 50:
                for step_d in (4.0, 8.0, 10.0, 12.0):
                    cand_x = max(24.0, min(self.canvas_size - 24.0, fx + vx * step_d))
                    cand_y = max(24.0, min(self.canvas_size - 24.0, fy + vy * step_d))
                    ix, iy = int(round(cand_x)), int(round(cand_y))
                    if int(self.mosaic_priority[iy, ix]) == 0:
                        best_x, best_y = cand_x, cand_y
                        break
            tx = max(24.0, min(self.canvas_size - 24.0, best_x))
            ty = max(24.0, min(self.canvas_size - 24.0, best_y))
            return (tx, ty)

        # 2) 모자이크 도화지가 있으면 현재 위치에서 예측 방향으로 미탐색 영역(priority==0)까지 +90~150px 투사
        if int((self.mosaic_priority > 0).sum()) >= 50:
            return self._project_beyond_fog(self.pos_x, self.pos_y, vx, vy)

        # 3) 폴백(합성 테스트 등): 누적 윤곽선 경계에서 발자취와 겹치지 않는 열린 지점을 48~180px 범위에서 탐색
        ys, xs = np.where(self.canvas > 0)
        if len(xs) >= 10:
            min_x, max_x = float(xs.min()), float(xs.max())
            min_y, max_y = float(ys.min()), float(ys.max())
        else:
            min_x, max_x = self.pos_x - 80.0, self.pos_x + 80.0
            min_y, max_y = self.pos_y - 80.0, self.pos_y + 80.0

        best_dist = 105.0
        best_score = -1e9
        recent_trail = self.trail[-80:] if self.trail else []

        for d in range(48, 181, 6):
            cand_x = self.pos_x + vx * float(d)
            cand_y = self.pos_y + vy * float(d)
            if not (24.0 <= cand_x <= self.canvas_size - 24.0 and 24.0 <= cand_y <= self.canvas_size - 24.0):
                continue
            min_trail_d = 999.0
            for tx_p, ty_p in recent_trail:
                td = math.hypot(cand_x - tx_p, cand_y - ty_p)
                if td < min_trail_d:
                    min_trail_d = td
            near_frontier = (
                (min_x - 36.0 <= cand_x <= max_x + 36.0) and (min_y - 36.0 <= cand_y <= max_y + 36.0)
            )
            frontier_bonus = 25.0 if near_frontier else -0.35 * abs(float(d) - 110.0)
            ix, iy = int(round(cand_x)), int(round(cand_y))
            wall_pen = -18.0 if self.canvas[iy, ix] > 0 else 0.0
            score = min(min_trail_d, 110.0) * 0.6 + frontier_bonus + wall_pen - abs(float(d) - 110.0) * 0.15
            if score > best_score:
                best_score = score
                best_dist = float(d)

        tx = max(24.0, min(self.canvas_size - 24.0, self.pos_x + vx * best_dist))
        ty = max(24.0, min(self.canvas_size - 24.0, self.pos_y + vy * best_dist))
        return (tx, ty)

    def _compute_semantic_grid(
        self,
        rx0: int,
        ry0: int,
        rx1: int,
        ry1: int,
        grid_size: int = 256,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
        """Convex Hull 없이 실제 탐험 반경(발자취+현재 위치+벽선 인접 로컬 영역) 기반 2D Flood-Fill로 3영역을 계산합니다."""
        roi = self.canvas[ry0:ry1, rx0:rx1]
        if roi.size == 0 or int((roi > 0).sum()) < 80:
            return None

        G = int(grid_size)
        grid = cv2.resize(roi, (G, G), interpolation=cv2.INTER_AREA)
        wall = (grid > 15).astype(np.uint8) * 255
        wall_closed = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, _LINE_CLOSE_KERNEL)
        wall_thick = cv2.dilate(wall_closed, _TIGHT_GUARD_KERNEL)

        rw = max(1, rx1 - rx0)
        rh = max(1, ry1 - ry0)
        gx = max(1, min(G - 2, int(round((self.pos_x - rx0) * G / rw))))
        gy = max(1, min(G - 2, int(round((self.pos_y - ry0) * G / rh))))

        # 1) 실제 탐험 브러시 마스크 (Convex Hull 완전 제거 -> 멀리 튄 노이즈로 거대한 검은 6각형 생성 원천 차단!)
        explored_mask = np.zeros((G, G), dtype=np.uint8)
        brush_r = max(12, min(G // 4, int(round(90.0 * G / rw))))
        cv2.circle(explored_mask, (gx, gy), brush_r, 255, -1)
        if self.trail:
            step = max(1, len(self.trail) // 120)
            for tx_p, ty_p in self.trail[::step]:
                tx_g = int(round((tx_p - rx0) * G / rw))
                ty_g = int(round((ty_p - ry0) * G / rh))
                if 0 <= tx_g < G and 0 <= ty_g < G:
                    cv2.circle(explored_mask, (tx_g, ty_g), brush_r, 255, -1)

        # 넓은 Tab 지도가 이미 잘 그려진 경우 실제 벽선·안개선 주변 로컬 통로(반경 ~11셀)도 자연스럽게 연결
        if int((wall_thick > 0).sum()) >= 450:
            local_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
            local_env = cv2.dilate(wall_thick, local_k)
            explored_mask = cv2.bitwise_or(explored_mask, local_env)

        # 2) 벽만 막고 Flood-Fill한 순수 도달 가능 영역(reachable_free) + 탐험 브러시 교집합(reachable)
        if wall_thick[gy, gx] != 0:
            found = False
            for r in range(1, 13):
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < G and 0 <= ny < G and wall_thick[ny, nx] == 0:
                            gx, gy = nx, ny
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                return None

        ff_free = wall_thick.copy()
        cv2.floodFill(ff_free, None, (gx, gy), 128)
        reachable_free = ff_free == 128
        reachable = reachable_free & (explored_mask > 0)

        # 3) 닫힌 장애물 링 안쪽(blocked_interior): 외부(0,0)에서도 못 들어가고 플레이어도 못 들어가는 순수 폐곡선 내부만!
        pad_w = np.zeros((G + 2, G + 2), dtype=np.uint8)
        pad_w[1 : G + 1, 1 : G + 1] = wall_thick
        cv2.floodFill(pad_w, None, (0, 0), 128)
        exterior = pad_w[1 : G + 1, 1 : G + 1] == 128
        blocked_interior = (~exterior) & (~reachable_free) & (wall_thick == 0)

        # 4) 열린 출구 경계(frontier): reachable이 미탐색 외곽(explored_mask == 0)과 직접 맞닿고 벽 너머가 아닌 경계
        exp_inner = cv2.erode(explored_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        exp_border = (explored_mask > 0) & (exp_inner == 0)
        frontier = reachable & exp_border & exterior
        return (reachable, blocked_interior, frontier, gx, gy)

    def analyze_open_directions(self) -> Dict[str, Any]:
        """하늘색 안개선(fog_canvas) 우선 + 2D Flood-Fill 폴백으로 8방향 열린 길 / 막힌 길 / 프론티어 좌표를 판별합니다."""
        empty_res: Dict[str, Any] = {
            "open_directions": [],
            "blocked_directions": [],
            "frontier_points": {},
            "summary_ko": "",
        }
        all_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

        # 1순위: POE2 실제 하늘색 미탐색 안개선(fog_canvas)에서 체크포인트 등 작은 아이콘을 걸러낸 뒤 긴 안개 호 기준 판별
        fy_raw, fx_raw = np.where(self.fog_canvas > 0)
        if len(fx_raw) >= 15:
            x0_f, x1_f = int(fx_raw.min()), int(fx_raw.max()) + 1
            y0_f, y1_f = int(fy_raw.min()), int(fy_raw.max()) + 1
            fog_roi = _filter_long_fog_arcs(self.fog_canvas[y0_f:y1_f, x0_f:x1_f])
            fy_clean, fx_clean = np.where(fog_roi > 0)
            if len(fx_clean) >= 15:
                sector_fog: Dict[str, List[Tuple[float, float]]] = {d: [] for d in all_8}
                for px_f, py_f in zip(fx_clean + x0_f, fy_clean + y0_f):
                    d8 = _vector_to_8dir(float(px_f - self.pos_x), float(py_f - self.pos_y))
                    sector_fog[d8].append((float(px_f), float(py_f)))

                max_sector_px = max((len(v) for v in sector_fog.values()), default=0)
                min_sector_px = max(25, int(round(max_sector_px * 0.12)))

                open_dirs: List[str] = []
                blocked_dirs: List[str] = []
                frontier_points: Dict[str, Tuple[float, float]] = {}
                for d in all_8:
                    pts = sector_fog[d]
                    if len(pts) >= min_sector_px:
                        open_dirs.append(d)
                        arr = np.asarray(pts, dtype=np.float64)
                        dists = np.hypot(arr[:, 0] - self.pos_x, arr[:, 1] - self.pos_y)
                        # 400px 먼 벽 너머 안개보다 가장 가깝고 유효한 하늘색 안개 호(40~240px 우선) 선택
                        near_mask = (dists >= 40.0) & (dists <= 240.0)
                        if int(near_mask.sum()) >= 5:
                            near_arr = arr[near_mask]
                            near_d = dists[near_mask]
                            closest_mask = near_d <= (float(near_d.min()) + 45.0)
                            chosen = near_arr[closest_mask] if int(closest_mask.sum()) >= 3 else near_arr
                        else:
                            closest_mask = dists <= (float(dists.min()) + 45.0)
                            chosen = arr[closest_mask] if int(closest_mask.sum()) >= 3 else arr
                        wx = max(24.0, min(self.canvas_size - 24.0, float(np.median(chosen[:, 0]))))
                        wy = max(24.0, min(self.canvas_size - 24.0, float(np.median(chosen[:, 1]))))
                        frontier_points[d] = (wx, wy)
                    else:
                        blocked_dirs.append(d)

                if open_dirs:
                    parts: List[str] = []
                    parts.append(f"열린 길: {'·'.join(open_dirs)}")
                    if blocked_dirs:
                        parts.append(f"막힌 길: {'·'.join(blocked_dirs)}")
                    return {
                        "open_directions": open_dirs,
                        "blocked_directions": blocked_dirs,
                        "frontier_points": frontier_points,
                        "summary_ko": " | ".join(parts),
                    }

        # 2순위(폴백): 안개선 없는 벽 전용 지도 -> 2D Flood-Fill로 열린 프론티어 계산
        ys, xs = np.where(self.canvas > 0)
        if len(xs) < 80:
            return empty_res

        pad = 40
        x0 = max(0, min(int(xs.min()), int(self.pos_x)) - pad)
        y0 = max(0, min(int(ys.min()), int(self.pos_y)) - pad)
        x1 = min(self.canvas_size, max(int(xs.max()), int(self.pos_x)) + pad)
        y1 = min(self.canvas_size, max(int(ys.max()), int(self.pos_y)) + pad)
        span = max(64, max(x1 - x0, y1 - y0))
        cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx0 = max(0, int(round(cx_b - span * 0.5)))
        ry0 = max(0, int(round(cy_b - span * 0.5)))
        rx1 = min(self.canvas_size, rx0 + span)
        ry1 = min(self.canvas_size, ry0 + span)

        G = 256
        sem = self._compute_semantic_grid(rx0, ry0, rx1, ry1, grid_size=G)
        if sem is None:
            return empty_res
        _reachable, _blocked, frontier, gx, gy = sem

        # 벽 전용 지도에서는 8방향 섹터별 레이캐스트로 벽 막힘 여부를 교차 검증해 C자 벽 뒤 감싸기 오탐 방지
        roi_w = cv2.resize(self.canvas[ry0:ry1, rx0:rx1], (G, G), interpolation=cv2.INTER_AREA)
        wall_g = cv2.dilate(
            cv2.morphologyEx((roi_w > 15).astype(np.uint8) * 255, cv2.MORPH_CLOSE, _LINE_CLOSE_KERNEL),
            _TIGHT_GUARD_KERNEL,
        )

        fy, fx = np.where(frontier)
        sector_pts: Dict[str, List[Tuple[int, int]]] = {d: [] for d in all_8}
        for px_f, py_f in zip(fx, fy):
            d8 = _vector_to_8dir(float(px_f - gx), float(py_f - gy))
            sector_pts[d8].append((int(px_f), int(py_f)))

        rw = max(1, rx1 - rx0)
        rh = max(1, ry1 - ry0)
        open_dirs = []
        blocked_dirs = []
        frontier_points = {}

        for d in all_8:
            vx, vy = _DIR_VECTORS[d]
            base_ang = math.atan2(vy, vx)
            sector_escaped = False
            for off_deg in (-12.0, 0.0, 12.0):
                ang = base_ang + math.radians(off_deg)
                ca, sa = math.cos(ang), math.sin(ang)
                hit_wall = False
                for step_r in range(6, G):
                    rx_i = int(round(gx + ca * step_r))
                    ry_i = int(round(gy + sa * step_r))
                    if rx_i < 0 or rx_i >= G or ry_i < 0 or ry_i >= G:
                        break
                    if wall_g[ry_i, rx_i] > 0:
                        hit_wall = True
                        break
                if not hit_wall:
                    sector_escaped = True
                    break

            pts = sector_pts[d]
            if sector_escaped and len(pts) >= 5:
                open_dirs.append(d)
                arr = np.asarray(pts, dtype=np.float64)
                mx = float(np.median(arr[:, 0]))
                my = float(np.median(arr[:, 1]))
                wx = max(24.0, min(self.canvas_size - 24.0, rx0 + mx * rw / G))
                wy = max(24.0, min(self.canvas_size - 24.0, ry0 + my * rh / G))
                frontier_points[d] = (wx, wy)
            else:
                blocked_dirs.append(d)

        parts = []
        if open_dirs:
            parts.append(f"열린 길: {'·'.join(open_dirs)}")
        if blocked_dirs:
            parts.append(f"막힌 길: {'·'.join(blocked_dirs)}")
        return {
            "open_directions": open_dirs,
            "blocked_directions": blocked_dirs,
            "frontier_points": frontier_points,
            "summary_ko": " | ".join(parts),
        }

    def compute_predicted_target(self) -> Optional[Tuple[float, float]]:
        """고정된 예상 목적지 월드 좌표(tx, ty)를 반환합니다(하늘색 안개 경계 너머 미탐색 영역에 투사)."""
        if self._target_dir not in _DIR_VECTORS or self._target_conf < MIN_TARGET_CONFIDENCE:
            return None
        if self._target_world_pos is not None:
            return self._target_world_pos
        return self._compute_frontier_target()

    def get_player_world_pos(self) -> Tuple[float, float]:
        """미니맵 중심(pos_x, pos_y)에 실제 주황색 플레이어 × 오프셋을 합산한 현재 캐릭터 월드 좌표를 반환합니다."""
        px = max(0.0, min(self.canvas_size - 1.0, float(self.pos_x + self.player_offset_x)))
        py = max(0.0, min(self.canvas_size - 1.0, float(self.pos_y + self.player_offset_y)))
        return (px, py)

    def _update_player_cross_offset(self, bgr: Optional[np.ndarray], mode_scale: float = 1.0) -> None:
        """코너 미니맵 원본(인페인팅 전)에서 주황색 플레이어 × 오프셋을 검출해 player_offset_x/y를 갱신합니다."""
        if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
            return
        h, w = bgr.shape[:2]
        if w < 100 or h < 100:
            return
        mx0, my0, mx1, my1 = _corner_minimap_rect(w, h)
        crop = bgr[my0:my1, mx0:mx1]
        if crop.size == 0:
            return
        interp = cv2.INTER_AREA if max(crop.shape[:2]) > max(CORNER_MASK_SIZE) else cv2.INTER_LINEAR
        resized = cv2.resize(crop, CORNER_MASK_SIZE, interpolation=interp)
        off = detect_player_cross_offset(resized)
        if off is not None:
            sc = float(mode_scale or 1.0)
            self.player_offset_x = float(off[0]) * sc
            self.player_offset_y = float(off[1]) * sc

    def get_target_distance_px(self) -> Optional[float]:
        """현재 캐릭터 위치에서 고정된 예상 목적지(◎ TARGET)까지의 거리(px)를 반환합니다."""
        tgt = self.compute_predicted_target()
        if tgt is None:
            return None
        px, py = self.get_player_world_pos()
        return float(math.hypot(float(tgt[0]) - px, float(tgt[1]) - py))

    def is_near_target(self, radius_px: float = 70.0) -> bool:
        """현재 캐릭터가 예상 목적지(◎ TARGET) 반경(기본 70px) 이내에 도달했는지 반환합니다."""
        dist = self.get_target_distance_px()
        return dist is not None and dist <= float(radius_px)

    def _mark_visited(self, x: float, y: float) -> None:
        """내부 전용 방문 히트맵(반경 36px)을 갱신하고 최초 스티칭 위치를 START로 기록합니다."""
        ix = max(0, min(self.canvas_size - 1, int(round(x))))
        iy = max(0, min(self.canvas_size - 1, int(round(y))))
        cv2.circle(self.visited_mask, (ix, iy), 36, 255, -1)
        if not self._start_recorded:
            self.start_x = float(x)
            self.start_y = float(y)
            self._start_recorded = True

    def detect_orange_doors_on_mosaic(self) -> List[Tuple[float, float, str, float, bool]]:
        """누적 모자이크(self.mosaic_bgr)에서 주황색 구역 문 아이콘을 검출해 (cx, cy, dir8, dist_px, is_near_start) 목록을 반환합니다."""
        ys, xs = np.where(self.mosaic_priority > 0)
        if len(xs) < 20:
            return []
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        roi_bgr = self.mosaic_bgr[y0:y1, x0:x1]
        roi_prio = self.mosaic_priority[y0:y1, x0:x1] > 0

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 8)
            & (hsv[:, :, 0] <= 24)
            & (hsv[:, :, 1] >= 140)
            & (hsv[:, :, 2] >= 150)
            & roi_prio
        ).astype(np.uint8) * 255

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(orange, connectivity=8)
        doors: List[Tuple[float, float, str, float, bool]] = []
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 18 or area > 450:
                continue
            cx = float(x0) + float(centroids[i][0])
            cy = float(y0) + float(centroids[i][1])
            dx = cx - self.pos_x
            dy = cy - self.pos_y
            dist_px = math.hypot(dx, dy)
            bearing = _vector_to_8dir(dx, dy) if dist_px >= 1.0 else "N"
            is_near_start = math.hypot(cx - self.start_x, cy - self.start_y) <= 110.0
            doors.append((cx, cy, bearing, dist_px, is_near_start))

        doors.sort(key=lambda item: (item[4], item[3]))
        return doors

    def get_exploration_context_text(self) -> str:
        """시작 입구(START), 주황색 구역 입구(새 출구 vs 시작 입구), 8방향 미탐색 안개량 상위를 1~2줄 한국어로 요약합니다."""
        parts: List[str] = []
        sdx = self.start_x - self.pos_x
        sdy = self.start_y - self.pos_y
        sdist = math.hypot(sdx, sdy)
        if sdist >= 25.0:
            parts.append(f"시작 입구(START): {_vector_to_8dir(sdx, sdy)}({int(round(sdist))}px)")
        else:
            parts.append("시작 입구(START): 현재 위치 근처")

        doors = self.detect_orange_doors_on_mosaic()
        new_doors = [d for d in doors if not d[4]]
        start_doors = [d for d in doors if d[4]]
        if new_doors:
            parts.append(
                "새 구역 입구(주황 문): "
                + ", ".join(f"{b}({int(round(dist))}px)" for _, _, b, dist, _ in new_doors[:3])
            )
        if start_doors:
            parts.append(
                "시작 입구 문(되돌아가기 금지): "
                + ", ".join(f"{b}({int(round(dist))}px)" for _, _, b, dist, _ in start_doors[:2])
            )

        fy, fx = np.where(self.fog_canvas > 0)
        if len(fx) >= 15:
            counts: Dict[str, int] = {}
            for px_f, py_f in zip(fx, fy):
                d8 = _vector_to_8dir(float(px_f - self.pos_x), float(py_f - self.pos_y))
                counts[d8] = counts.get(d8, 0) + 1
            total_fog = float(len(fx))
            ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            top_fog = [
                f"{d} {int(round(cnt * 100.0 / total_fog))}%"
                for d, cnt in ranked[:3]
                if (cnt * 100.0 / total_fog) >= 5.0
            ]
            if top_fog:
                parts.append("미탐색 안개량 상위: " + ", ".join(top_fog))

        return " | ".join(parts)

    def _is_straight_line_blocked(self, target_x: float, target_y: float) -> bool:
        """현재 위치에서 목표까지 직선 경로에 wall_canvas 벽 픽셀이 가로막고 있는지 확인합니다."""
        dx = target_x - self.pos_x
        dy = target_y - self.pos_y
        dist = math.hypot(dx, dy)
        if dist < 16.0:
            return False
        steps = max(4, int(dist // 4.0))
        for i in range(2, steps):
            t = float(i) / float(steps)
            ix = int(round(self.pos_x + dx * t))
            iy = int(round(self.pos_y + dy * t))
            if 0 <= ix < self.canvas_size and 0 <= iy < self.canvas_size:
                if self.wall_canvas[iy, ix] > 0:
                    return True
        return False

    def compute_walkable_path_bearing(self, target_x: float, target_y: float) -> Optional[float]:
        """1/4 축소 그리드(512x512)에서 벽 장애물을 피해 목표까지 고속 BFS 길찾기를 수행하고 다음 코너 각도(0~360°)를 반환합니다."""
        walk_full = (self.mosaic_priority > 0) | (self.visited_mask > 0)
        ys, xs = np.where(walk_full)
        if len(xs) < 40:
            return None

        ds = 4
        gw = max(16, self.canvas_size // ds)
        gh = max(16, self.canvas_size // ds)
        sx = max(0, min(gw - 1, int(round(self.pos_x / ds))))
        sy = max(0, min(gh - 1, int(round(self.pos_y / ds))))
        tx = max(0, min(gw - 1, int(round(target_x / ds))))
        ty = max(0, min(gh - 1, int(round(target_y / ds))))
        if sx == tx and sy == ty:
            return None

        # 탐색된 영역 + 시작/목표를 포함하는 최소 ROI로 축소해 <3ms 보장
        rx0 = max(0, min(int(xs.min()) // ds, sx, tx) - 12)
        rx1 = min(gw, max(int(xs.max()) // ds, sx, tx) + 13)
        ry0 = max(0, min(int(ys.min()) // ds, sy, ty) - 12)
        ry1 = min(gh, max(int(ys.max()) // ds, sy, ty) + 13)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 3 or rh < 3:
            return None

        # ROI 단위로 1/4 축소 (MAX 풀링으로 얇은 벽선 보존)
        wy0, wy1 = ry0 * ds, min(self.canvas_size, ry1 * ds)
        wx0, wx1 = rx0 * ds, min(self.canvas_size, rx1 * ds)
        wall_roi = self.wall_canvas[wy0:wy1, wx0:wx1]
        walk_roi = walk_full[wy0:wy1, wx0:wx1].astype(np.uint8) * 255
        wall_ds = cv2.resize(wall_roi, (rw, rh), interpolation=cv2.INTER_AREA)
        wall_bin = (wall_ds > 12).astype(np.uint8) * 255
        blocked = cv2.dilate(wall_bin, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        walk_ds = cv2.resize(walk_roi, (rw, rh), interpolation=cv2.INTER_AREA) > 10

        lsx, lsy = sx - rx0, sy - ry0
        ltx, lty = tx - rx0, ty - ry0
        # 시작 위치 주변 2셀은 탈출 가능하도록 벽 차단 해제
        blocked[max(0, lsy - 2) : min(rh, lsy + 3), max(0, lsx - 2) : min(rw, lsx + 3)] = False
        passable = walk_ds & (~blocked)
        passable[lsy, lsx] = True

        parent = np.full((rh, rw, 2), -1, dtype=np.int16)
        visited = np.zeros((rh, rw), dtype=np.bool_)
        visited[lsy, lsx] = True
        q: deque[Tuple[int, int]] = deque([(lsx, lsy)])

        best_x, best_y = lsx, lsy
        best_d2 = (lsx - ltx) ** 2 + (lsy - lty) ** 2
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        expanded = 0
        max_expand = 14000

        while q and expanded < max_expand:
            cx_g, cy_g = q.popleft()
            expanded += 1
            if cx_g == ltx and cy_g == lty:
                best_x, best_y = cx_g, cy_g
                break
            d2 = (cx_g - ltx) ** 2 + (cy_g - lty) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_x, best_y = cx_g, cy_g
            for ndx, ndy in neighbors:
                nx, ny = cx_g + ndx, cy_g + ndy
                if 0 <= nx < rw and 0 <= ny < rh and not visited[ny, nx] and passable[ny, nx]:
                    visited[ny, nx] = True
                    parent[ny, nx, 0] = cx_g
                    parent[ny, nx, 1] = cy_g
                    q.append((nx, ny))

        if best_x == lsx and best_y == lsy:
            return None

        # 경로 역추적 (시작점 -> 목표 최근접 도달 셀)
        path_rev: List[Tuple[int, int]] = []
        cur_x, cur_y = best_x, best_y
        guard = rw * rh + 1
        while not (cur_x == lsx and cur_y == lsy) and guard > 0:
            path_rev.append((cur_x, cur_y))
            px_g = int(parent[cur_y, cur_x, 0])
            py_g = int(parent[cur_y, cur_x, 1])
            if px_g < 0 or py_g < 0:
                break
            cur_x, cur_y = px_g, py_g
            guard -= 1
        if not path_rev:
            return None
        path = list(reversed(path_rev))

        # 현재 위치에서 36~84px 앞의 다음 코너 웨이포인트 선택
        chosen_wx, chosen_wy = None, None
        for gx, gy in path:
            wx = (rx0 + gx + 0.5) * ds
            wy = (ry0 + gy + 0.5) * ds
            d_w = math.hypot(wx - self.pos_x, wy - self.pos_y)
            if 36.0 <= d_w <= 84.0:
                chosen_wx, chosen_wy = wx, wy
                break
            if d_w > 84.0:
                chosen_wx, chosen_wy = wx, wy
                break
        if chosen_wx is None:
            gx, gy = path[-1]
            chosen_wx = (rx0 + gx + 0.5) * ds
            chosen_wy = (ry0 + gy + 0.5) * ds
            if math.hypot(chosen_wx - self.pos_x, chosen_wy - self.pos_y) < 12.0:
                return None

        ang = math.degrees(math.atan2(chosen_wy - self.pos_y, chosen_wx - self.pos_x)) % 360.0
        return ang

    def get_live_target_bearing(self) -> Optional[Tuple[float, str, float]]:
        """현재 캐릭터 위치 -> 고정된 예상 목적지(◎ TARGET)의 실시간 (angle_deg, dir8, dist_px)를 반환합니다."""
        tgt = self.compute_predicted_target()
        if tgt is None:
            return None
        px, py = self.get_player_world_pos()
        dx = float(tgt[0] - px)
        dy = float(tgt[1] - py)
        dist_px = math.hypot(dx, dy)
        if dist_px < 1.0:
            vec = _DIR_VECTORS[self._target_dir]
            return (math.degrees(math.atan2(vec[1], vec[0])), self._target_dir, dist_px)
        # 직선 경로가 벽에 가로막힌 경우 고속 BFS 우회 각도를 우선 사용
        if self._is_straight_line_blocked(tgt[0], tgt[1]):
            bfs_ang = self.compute_walkable_path_bearing(tgt[0], tgt[1])
            if bfs_ang is not None:
                rad = math.radians(bfs_ang)
                return (bfs_ang, _vector_to_8dir(math.cos(rad), math.sin(rad)), dist_px)
        return (math.degrees(math.atan2(dy, dx)), _vector_to_8dir(dx, dy), dist_px)

    def get_stats(self) -> Dict[str, Any]:
        """대시보드 미리보기 상태 바에 표시할 누적 지도 통계 딕셔너리를 반환합니다."""
        if self._prev_is_tab is True:
            mode_label = "Tab 전체 지도"
        elif self._prev_is_tab is False:
            mode_label = "코너 미니맵"
        else:
            mode_label = "대기 중"
        return {
            "zone_name": self.zone_name or "미감지",
            "instance_key": self.instance_key,
            "mode_label": mode_label,
            "outline_pixels": int((self.canvas > 0).sum()),
            "trail_points": len(self.trail),
            "portal_count": len(self.portals),
            "target_dir": self._target_dir,
            "target_conf": self._target_conf,
            "needs_tab_recalibration": bool(self.needs_tab_recalibration),
            "subfloor_index": int(self.subfloor_index),
            "subfloor_count": max(1, len(self._subfloors) + (0 if self.subfloor_index in self._subfloors else 1)),
        }

    def _record_portals_from_frame(
        self,
        bgr: Optional[np.ndarray],
        is_tab: bool,
        mode_scale: float = 1.0,
        wall_mask: Optional[np.ndarray] = None,
    ) -> None:
        """벽선 인접 세로 주황 문 아이콘 후보를 수집해, 4프레임 이상 <=6px 고정(발자취 22px 외곽) 시에만 확정합니다."""
        raw_portals = extract_map_portals(bgr, is_tab_map=is_tab, wall_mask=wall_mask)
        if not raw_portals:
            return
        mw, mh = TAB_MASK_SIZE if is_tab else CORNER_MASK_SIZE
        sc = float(mode_scale or 1.0)
        recent_trail = self.trail[-120:] if self.trail else []

        for mx, my in raw_portals:
            wx = max(8.0, min(self.canvas_size - 8.0, self.pos_x + (mx - mw * 0.5) * sc))
            wy = max(8.0, min(self.canvas_size - 8.0, self.pos_y + (my - mh * 0.5) * sc))

            # 캐릭터 발자취(trail) 반경 22px 이내에 겹치는 이동 이펙트/캐릭터 X 오탐 차단
            if any(math.hypot(wx - tx_p, wy - ty_p) <= 22.0 for tx_p, ty_p in recent_trail):
                continue

            # 1) 이미 확정된 포털과 22px 이내면 위치 EMA 보정
            merged = False
            for idx, (ox, oy) in enumerate(self.portals):
                if math.hypot(wx - ox, wy - oy) < 22.0:
                    self.portals[idx] = (ox * 0.7 + wx * 0.3, oy * 0.7 + wy * 0.3)
                    merged = True
                    break
            if merged:
                continue

            # 2) 후보 목록에서 6px 이내 4프레임 연속 고정 확인 시에만 확정 승격
            cand_matched = False
            for c_idx, (cx_p, cy_p, hits) in enumerate(self._portal_candidates):
                if math.hypot(wx - cx_p, wy - cy_p) <= 6.0:
                    nx = cx_p * 0.5 + wx * 0.5
                    ny = cy_p * 0.5 + wy * 0.5
                    new_hits = hits + 1
                    if new_hits >= 4:
                        if len(self.portals) < 20:
                            self.portals.append((nx, ny))
                        self._portal_candidates.pop(c_idx)
                    else:
                        self._portal_candidates[c_idx] = (nx, ny, new_hits)
                    cand_matched = True
                    break
            if not cand_matched:
                self._portal_candidates.append((wx, wy, 1))
                if len(self._portal_candidates) > 40:
                    self._portal_candidates = self._portal_candidates[-40:]

    def get_portal_directions_summary(self) -> str:
        """현재 캐릭터 위치 기준으로 기록된 맵 입구들의 8방향·거리를 요약 문자열로 반환합니다."""
        if not self.portals:
            return ""
        items: List[Tuple[float, str]] = []
        for px, py in self.portals:
            dx = px - self.pos_x
            dy = py - self.pos_y
            dist = math.hypot(dx, dy)
            d_str = _vector_to_8dir(dx, dy)
            items.append((dist, f"{d_str}(약 {int(round(dist))}px)"))
        items.sort(key=lambda t: t[0])
        return ", ".join(text for _, text in items[:6])

    @staticmethod
    def _scale_mask_centered(mask: np.ndarray, scale: float) -> np.ndarray:
        """마스크를 중심 기준으로 scale배 확대/축소해 원래 크기 캔버스에 배치합니다."""
        if abs(scale - 1.0) < 0.02:
            return mask
        mh, mw = mask.shape[:2]
        nw = max(16, int(round(mw * scale)))
        nh = max(16, int(round(mh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(mask, (nw, nh), interpolation=interp)
        _, scaled = cv2.threshold(scaled, 32, 255, cv2.THRESH_BINARY)
        out = np.zeros((mh, mw), dtype=np.uint8)
        ox = (mw - nw) // 2
        oy = (mh - nh) // 2
        dx0, dy0 = max(0, ox), max(0, oy)
        dx1, dy1 = min(mw, ox + nw), min(mh, oy + nh)
        if dx1 > dx0 and dy1 > dy0:
            out[dy0:dy1, dx0:dx1] = scaled[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]
        return out

    def _align_mode_switch_mask(self, mask: np.ndarray, is_tab: bool) -> Tuple[np.ndarray, float, float]:
        """Tab↔코너 미니맵 전환 시 현재 도화지 패치와 5단계 다중 스케일(0.75~1.35x) 상관 정합을 수행합니다."""
        mh, mw = mask.shape[:2]
        cx, cy = int(round(self.pos_x)), int(round(self.pos_y))
        x0, y0 = cx - mw // 2, cy - mh // 2
        x1, y1 = x0 + mw, y0 + mh

        canvas_patch = np.zeros((mh, mw), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if sx1 > sx0 and sy1 > sy0:
            canvas_patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1]

        if int((canvas_patch > 0).sum()) < 25:
            return mask, 0.0, 0.0

        ref_f32 = cv2.GaussianBlur(canvas_patch.astype(np.float32), (3, 3), 0.8)
        hann = self._get_hann(ref_f32.shape)
        best_resp = -1.0
        best_scale = 1.0
        best_mask = mask
        best_dx = 0.0
        best_dy = 0.0

        scale_candidates: List[float] = [0.75, 0.90, 1.0, 1.15, 1.35]
        if is_tab and self._tab_scale_learned:
            learned_sc = float(self._mode_scale.get(True, 1.0))
            scale_candidates = [learned_sc] + [s for s in scale_candidates if abs(s - learned_sc) >= 0.03]

        for sc in scale_candidates:
            cand = self._scale_mask_centered(mask, sc)
            if int((cand > 0).sum()) < 15:
                continue
            cand_f32 = cv2.GaussianBlur(cand.astype(np.float32), (3, 3), 0.8)
            (dx, dy), resp = cv2.phaseCorrelate(ref_f32, cand_f32, hann)
            if resp > best_resp and math.hypot(dx, dy) <= 32.0:
                best_resp = float(resp)
                best_scale = sc
                best_mask = cand
                best_dx = -float(dx)
                best_dy = -float(dy)

        if best_resp >= 0.14:
            self._mode_scale[is_tab] = best_scale
            if is_tab:
                self._tab_scale_learned = True
                self._save_persisted_tab_scale()
            return best_mask, best_dx, best_dy
        return mask, 0.0, 0.0

    def _get_hann(self, shape: Tuple[int, int]) -> np.ndarray:
        win = self._hann_cache.get(shape)
        if win is None:
            # cv2.createHanningWindow expects (width, height)
            win = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
            self._hann_cache[shape] = win
        return win

    def _make_corr_f32(self, mask_u8: np.ndarray) -> Tuple[np.ndarray, float]:
        """phaseCorrelate용 float32 입력을 생성합니다. 고해상도(>400px)는 1/2 축소 후 블러해 4배 고속화합니다."""
        h, w = mask_u8.shape[:2]
        if max(h, w) > 400:
            small = cv2.resize(mask_u8, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0.8), 2.0
        return cv2.GaussianBlur(mask_u8.astype(np.float32), (3, 3), 0.8), 1.0

    def _align_to_canvas(
        self,
        mask: np.ndarray,
        est_x: float,
        est_y: float,
        cur_corr_f32: Optional[np.ndarray] = None,
        corr_scale: float = 1.0,
        search_r: int = 14,
    ) -> Tuple[float, float, float]:
        """예상 위치(est_x, est_y) 주변 (2*search_r+1) 정수 격자에서 cv2.matchTemplate(TM_CCORR)로 기존 벽 1:1 겹침을 최대화해 0px 정수 잠금 보정합니다."""
        mh, mw = mask.shape[:2]
        cx, cy = int(round(est_x)), int(round(est_y))
        sr = max(1, int(search_r))
        x0, y0 = cx - mw // 2 - sr, cy - mh // 2 - sr
        ref_h, ref_w = mh + 2 * sr, mw + 2 * sr

        ref_search = np.zeros((ref_h, ref_w), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x0 + ref_w), min(self.canvas_size, y0 + ref_h)
        if sx1 > sx0 and sy1 > sy0:
            ref_search[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = (
                self.canvas[sy0:sy1, sx0:sx1] > 0
            )

        ref_px = cv2.countNonZero(ref_search)
        tpl_px = cv2.countNonZero(mask)
        if ref_px < 25 or tpl_px < 15:
            return 0.0, 0.0, 0.0

        side = 2*sr+1
        if tpl_px*side*side <= 2_000_000:
            points = cv2.findNonZero(mask)[:, 0]
            windows = np.lib.stride_tricks.sliding_window_view(ref_search, (side, side))
            res = windows[points[:, 1], points[:, 0]].sum(axis=0, dtype=np.int32)
        else:
            res = cv2.matchTemplate(ref_search, (mask > 0).astype(np.uint8), cv2.TM_CCORR)
        max_overlap = float(res.max())
        if max_overlap < 25.0:
            return 0.0, 0.0, 0.0

        # 동점 피크 발생 시 추정 위치(0, 0)에 가장 가까운 정수 오프셋 우선
        ys_max, xs_max = np.where(res >= max_overlap - 0.5)
        best_dx, best_dy = 0, 0
        best_d2 = 10**9
        for ry_i, rx_i in zip(ys_max, xs_max):
            ddx = int(rx_i) - sr
            ddy = int(ry_i) - sr
            d2 = ddx * ddx + ddy * ddy
            if d2 < best_d2:
                best_d2 = d2
                best_dx, best_dy = ddx, ddy

        overlap_score = max_overlap / float(max(1, min(ref_px, tpl_px)))
        locked_x = float(cx + best_dx)
        locked_y = float(cy + best_dy)
        return locked_x - float(est_x), locked_y - float(est_y), float(overlap_score)

    def _localize_near_pos(
        self,
        wall_mask: np.ndarray,
        est_x: float,
        est_y: float,
        search_r: int = 64,
    ) -> Optional[Tuple[float, float, float]]:
        """직전 프레임에 의존하지 않고 누적 도화지(self.canvas>0) 위 (est_x, est_y) 주변 ±search_r에서 2단계로 0px 정수 잠금합니다.

        - 1단계 (1/2 축소 빠른 탐색, ~0.3ms): TM_CCORR로 대략적인 정수 오프셋 산출
        - 2단계 (원본 1:1 정수 잠금, ~0.3ms): _align_to_canvas(..., search_r=6)로 0.0px 정밀 잠금
        """
        mh, mw = wall_mask.shape[:2]
        cur_wall_px = int((wall_mask > 0).sum())
        if cur_wall_px < 25 or mh < 16 or mw < 16:
            return None

        sr = max(8, int(search_r))
        cx, cy = int(round(est_x)), int(round(est_y))
        x0, y0 = cx - mw // 2 - sr, cy - mh // 2 - sr
        ref_h, ref_w = mh + 2 * sr, mw + 2 * sr

        ref_search = np.zeros((ref_h, ref_w), dtype=np.float32)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x0 + ref_w), min(self.canvas_size, y0 + ref_h)
        if sx1 > sx0 and sy1 > sy0:
            ref_search[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = (
                self.canvas[sy0:sy1, sx0:sx1] > 0
            ).astype(np.float32)

        roi_wall_px = int((ref_search > 0.0).sum())
        if roi_wall_px < 25:
            return None

        # 1단계: 1/2 축소 빠른 탐색 (INTER_AREA 후 >0.1 이진화로 얇은 벽선 보존)
        ref_ds = (
            cv2.resize(ref_search, (max(8, ref_w // 2), max(8, ref_h // 2)), interpolation=cv2.INTER_AREA) > 0.1
        ).astype(np.float32)
        tpl_ds = (
            cv2.resize((wall_mask > 0).astype(np.float32), (max(4, mw // 2), max(4, mh // 2)), interpolation=cv2.INTER_AREA)
            > 0.1
        ).astype(np.float32)
        if ref_ds.shape[0] < tpl_ds.shape[0] or ref_ds.shape[1] < tpl_ds.shape[1]:
            return None
        if float(tpl_ds.std()) < 1e-3 or float(ref_ds.std()) < 1e-3:
            return None

        res_ds = cv2.matchTemplate(ref_ds, tpl_ds, cv2.TM_CCOEFF_NORMED)
        max_ds = float(res_ds.max())
        if max_ds < 0.20:
            return None

        sr_ds = sr // 2
        ys_m, xs_m = np.where(res_ds >= max_ds - 0.01)
        best_cdx, best_cdy = 0, 0
        best_d2 = 10**9
        for ry_i, rx_i in zip(ys_m, xs_m):
            ddx = int(rx_i) - sr_ds
            ddy = int(ry_i) - sr_ds
            d2 = ddx * ddx + ddy * ddy
            if d2 < best_d2:
                best_d2 = d2
                best_cdx, best_cdy = ddx, ddy

        coarse_x = float(cx + best_cdx * 2)
        coarse_y = float(cy + best_cdy * 2)

        # 2단계: 원본 1:1 정수 픽셀 잠금 (±6px 미세 보정)
        corr_dx, corr_dy, score = self._align_to_canvas(wall_mask, coarse_x, coarse_y, search_r=6)
        if score < 0.25:
            return None

        margin = 64.0
        new_x = float(round(max(margin, min(self.canvas_size - margin, coarse_x + corr_dx))))
        new_y = float(round(max(margin, min(self.canvas_size - margin, coarse_y + corr_dy))))
        return (new_x, new_y, float(score))

    def _is_velocity_jump_rejected(self, cand_dx: float, cand_dy: float, score: float) -> bool:
        """직전 이동 속도가 뚜렷한데(|v|>=4) 정반대 방향으로 18px 이상 크게 점프하는 저신뢰 매칭(score<0.55)을 튐으로 기각합니다."""
        speed = math.hypot(self._vel_x, self._vel_y)
        if speed < 4.0 or float(score) >= 0.55:
            return False
        step = math.hypot(cand_dx, cand_dy)
        if step < 18.0:
            return False
        dot = float(cand_dx) * float(self._vel_x) + float(cand_dy) * float(self._vel_y)
        return dot < 0.0

    def _score_at_exact_pos(self, wall_mask: np.ndarray, cx: float, cy: float) -> float:
        """현재 (cx, cy)에서 0px 이동 시 기존 도화지(self.canvas>0)와의 벽 겹침 비율 점수를 계산합니다."""
        mh, mw = wall_mask.shape[:2]
        tpl_bin = wall_mask > 0
        tpl_px = int(tpl_bin.sum())
        if tpl_px < 20:
            return 0.0
        icx, icy = int(round(cx)), int(round(cy))
        x0, y0 = icx - mw // 2, icy - mh // 2
        x1, y1 = x0 + mw, y0 + mh
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            return 0.0
        ref_patch = np.zeros((mh, mw), dtype=bool)
        ref_patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1] > 0
        ref_px = int(ref_patch.sum())
        if ref_px < 20:
            return 0.0
        # 1px 미세 흔들림 허용(3x3 팽창된 기존 도화지 기준 겹침률)으로 맵 가장자리 카메라 0px 잠금 안정성 확보
        ref_dil = cv2.dilate(ref_patch.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        overlap = int((ref_dil & tpl_bin).sum())
        return float(overlap) / float(max(1, min(ref_px, tpl_px)))

    def _update_landmarks(self) -> None:
        """현재 층의 포털·주황 문 좌표를 랜드마크 고정 핀(Anchor) 목록으로 동기화합니다."""
        pts: List[Tuple[float, float]] = list(self.portals)
        try:
            for dcx, dcy, _b, _dist, _near in self.detect_orange_doors_on_mosaic():
                if not any(math.hypot(dcx - lx, dcy - ly) <= 28.0 for lx, ly in pts):
                    pts.append((float(dcx), float(dcy)))
        except Exception:
            pass
        if pts:
            self.landmarks = pts[:32]

    def _paste_mask_at(
        self,
        mask: np.ndarray,
        cx: float,
        cy: float,
        clean_double_lines: bool = False,
        allow_decay: bool = True,
    ) -> None:
        """Confidence Map 기반으로 현재 시야 ROI 내부를 갱신합니다.

        - 현재 시야 내 검출 픽셀: 신뢰도 +0.50 (1프레임=0.50 표시, 2프레임 이상=1.0 영구 잠금)
        - 5x5 보호대 바깥 미확정 노이즈: 감쇠 소거
        - clean_double_lines=True(고신뢰 Tab 정합): 현재 선과 2~6px 떨어진 이중 잔선만 부드럽게 감쇠해 단일 선 유지
        """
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

        patch = mask[src_y0:src_y1, src_x0:src_x1]
        present = patch > 0
        present_count = int(present.sum())
        conf_roi = self._conf[dst_y0:dst_y1, dst_x0:dst_x1]

        # 1) 현재 프레임 검출 픽셀: 신뢰도 +0.50 (1프레임=0.50 표시, 2프레임 이상=1.0 영구 잠금)
        conf_roi[present] = np.minimum(1.0, conf_roi[present] + 0.50)

        # 2) 저밀도/빈 프레임(< 25px, Tab 끄거나 UI 가림) 또는 모드 전환 직후에는 기존 벽선 감쇠 금지
        if allow_decay and present_count >= 25:
            present_u8 = present.astype(np.uint8) * 255
            # 3) 5x5 팽창 보호대(1~2px 서브픽셀 흔들림 보호) + 2프레임 확정 벽선(conf >= 0.85) 영구 잠금
            protected = cv2.dilate(present_u8, _GUARD_DILATE_KERNEL) > 0
            decay_mask = (~protected) & (conf_roi < 0.85)
            conf_roi[decay_mask] *= 0.55
            conf_roi[(conf_roi < 0.25) & decay_mask] = 0.0

            # 4) 고신뢰 Tab 정합 시 현재 선에서 2~6px 옆으로 어긋난 이중 잔선만 부드럽게 감쇠해 칼같은 단일선 유지
            if clean_double_lines:
                tight = cv2.dilate(present_u8, _TIGHT_GUARD_KERNEL) > 0
                halo = (cv2.dilate(present_u8, _HALO_DILATE_KERNEL) > 0) & (~tight)
                conf_roi[halo] *= 0.45
                conf_roi[(conf_roi < 0.25) & halo] = 0.0

        self.wall_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = (conf_roi >= 0.45).astype(np.uint8) * 255
        self.canvas[dst_y0:dst_y1, dst_x0:dst_x1] = cv2.bitwise_or(
            self.wall_canvas[dst_y0:dst_y1, dst_x0:dst_x1],
            self.fog_canvas[dst_y0:dst_y1, dst_x0:dst_x1],
        )

    def _paste_fog_mask_at(
        self,
        fog_mask: np.ndarray,
        cx: float,
        cy: float,
        allow_decay: bool = True,
    ) -> None:
        """하늘색 미탐색 안개 경계선 채널(fog_canvas)을 갱신합니다. 현재 시야 안에서 안개가 걷히면 즉시 소거됩니다."""
        mh, mw = fog_mask.shape[:2]
        x0 = int(round(cx - mw * 0.5))
        y0 = int(round(cy - mh * 0.5))
        x1 = x0 + mw
        y1 = y0 + mh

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

        patch = fog_mask[src_y0:src_y1, src_x0:src_x1]
        present = patch > 0
        fog_roi = self._fog_conf[dst_y0:dst_y1, dst_x0:dst_x1]
        fog_roi[present] = np.minimum(1.0, fog_roi[present] + 0.60)
        if allow_decay:
            # 현재 시야에서 사라진 안개선(플레이어가 걸어가서 밝혀낸 안개)은 즉시 감쇠·소거!
            absent = ~present
            fog_roi[absent] *= 0.35
            fog_roi[fog_roi < 0.25] = 0.0

        self.fog_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = (fog_roi >= 0.45).astype(np.uint8) * 255
        self.canvas[dst_y0:dst_y1, dst_x0:dst_x1] = cv2.bitwise_or(
            self.wall_canvas[dst_y0:dst_y1, dst_x0:dst_x1],
            self.fog_canvas[dst_y0:dst_y1, dst_x0:dst_x1],
        )

    def _paste_corner_mosaic_at(
        self,
        bgr: Optional[np.ndarray],
        cx: float,
        cy: float,
        scale: float = 1.0,
    ) -> None:
        """1순위 메인: 우상단 코너 미니맵 원본 컬러 이미지를 최신순 덮어쓰기(priority=2)로 배치합니다."""
        patch_bgr, content_mask = extract_corner_minimap_patch(bgr)
        if patch_bgr is None or content_mask is None:
            return
        if abs(scale - 1.0) >= 0.02:
            mh, mw = patch_bgr.shape[:2]
            nw = max(16, int(round(mw * scale)))
            nh = max(16, int(round(mh * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            s_bgr = cv2.resize(patch_bgr, (nw, nh), interpolation=interp)
            s_msk = cv2.resize(content_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            out_bgr = np.zeros_like(patch_bgr)
            out_msk = np.zeros_like(content_mask)
            ox, oy = (mw - nw) // 2, (mh - nh) // 2
            dx0, dy0 = max(0, ox), max(0, oy)
            dx1, dy1 = min(mw, ox + nw), min(mh, oy + nh)
            if dx1 > dx0 and dy1 > dy0:
                out_bgr[dy0:dy1, dx0:dx1] = s_bgr[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]
                out_msk[dy0:dy1, dx0:dx1] = s_msk[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]
            patch_bgr, content_mask = out_bgr, out_msk

        mh, mw = patch_bgr.shape[:2]
        x0 = int(round(cx - mw * 0.5))
        y0 = int(round(cy - mh * 0.5))
        x1, y1 = x0 + mw, y0 + mh

        dst_x0, dst_y0 = max(0, x0), max(0, y0)
        dst_x1, dst_y1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return

        src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
        src_x1, src_y1 = src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)

        valid = content_mask[src_y0:src_y1, src_x0:src_x1] > 0
        if not np.any(valid):
            return
        bgr_roi = self.mosaic_bgr[dst_y0:dst_y1, dst_x0:dst_x1]
        prio_roi = self.mosaic_priority[dst_y0:dst_y1, dst_x0:dst_x1]
        bgr_roi[valid] = patch_bgr[src_y0:src_y1, src_x0:src_x1][valid]
        prio_roi[valid] = 2

    def _paste_tab_assist_mosaic_at(
        self,
        wall_mask: np.ndarray,
        fog_mask: np.ndarray,
        cx: float,
        cy: float,
        allow_decay: bool = True,
    ) -> None:
        """2순위 어시스트: Tab 전체 지도는 코너 미니맵 원본(priority==2)을 보존하면서 나머지 영역을 실시간 갱신합니다."""
        mh, mw = wall_mask.shape[:2]
        x0 = int(round(cx - mw * 0.5))
        y0 = int(round(cy - mh * 0.5))
        x1, y1 = x0 + mw, y0 + mh

        dst_x0, dst_y0 = max(0, x0), max(0, y0)
        dst_x1, dst_y1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return

        src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
        src_x1, src_y1 = src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)

        w_patch = wall_mask[src_y0:src_y1, src_x0:src_x1] > 0
        f_patch = fog_mask[src_y0:src_y1, src_x0:src_x1] > 0
        bgr_roi = self.mosaic_bgr[dst_y0:dst_y1, dst_x0:dst_x1]
        prio_roi = self.mosaic_priority[dst_y0:dst_y1, dst_x0:dst_x1]

        # 절대 priority == 2(코너 미니맵 원본)를 덮어쓰지 않음!
        if allow_decay:
            stale = (prio_roi == 1) & (~w_patch) & (~f_patch)
            if np.any(stale):
                bgr_roi[stale] = (0, 0, 0)
                prio_roi[stale] = 0

        non_corner = prio_roi != 2
        fill_wall = non_corner & w_patch
        if np.any(fill_wall):
            bgr_roi[fill_wall] = (215, 175, 190)  # 연보라 벽선
            prio_roi[fill_wall] = 1
        fill_fog = non_corner & f_patch & (~w_patch)
        if np.any(fill_fog):
            bgr_roi[fill_fog] = (240, 200, 75)  # 밝은 하늘색 안개선
            prio_roi[fill_fog] = 1

    def _relocalize_on_canvas(
        self,
        mask: np.ndarray,
        curr_f32: Optional[np.ndarray] = None,
        corr_scale: float = 1.0,
        min_score: float = 0.42,
    ) -> Optional[Tuple[float, float]]:
        """체크포인트/거점 워프나 빠른 이동으로 정합이 끊겼을 때 전체 canvas에서 현재 미니맵 위치를 1/4 축소 템플릿 매칭으로 재탐색합니다."""
        ys, xs = np.where(self.canvas > 0)
        if len(xs) < 250 or int((mask > 0).sum()) < 40:
            return None
        mh, mw = mask.shape[:2]
        pad = max(mh, mw) // 2 + 16
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(self.canvas_size, int(xs.max()) + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(self.canvas_size, int(ys.max()) + pad)
        roi = self.canvas[y0:y1, x0:x1]
        if roi.shape[0] < mh or roi.shape[1] < mw:
            return None

        ds = 4
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
        mask_blur = cv2.GaussianBlur(mask, (5, 5), 0)
        roi_ds = cv2.resize(
            roi_blur,
            (max(16, roi.shape[1] // ds), max(16, roi.shape[0] // ds)),
            interpolation=cv2.INTER_AREA,
        )
        mask_ds = cv2.resize(
            mask_blur,
            (max(8, mw // ds), max(8, mh // ds)),
            interpolation=cv2.INTER_AREA,
        )
        if roi_ds.shape[0] < mask_ds.shape[0] or roi_ds.shape[1] < mask_ds.shape[1]:
            return None
        if float(mask_ds.std()) < 1e-3 or float(roi_ds.std()) < 1e-3:
            return None

        res = cv2.matchTemplate(roi_ds, mask_ds, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < float(min_score):
            return None

        # 동점/유사 복도 후보가 있을 때 층별 랜드마크(주황 문·포털) 인접 후보에 +0.08 보너스 부여
        best_loc = max_loc
        anchor_pts = self.landmarks or self.portals
        if anchor_pts:
            ys_c, xs_c = np.where(res >= float(max_val) - 0.06)
            best_bonus_score = float(max_val)
            for ry_c, rx_c in zip(ys_c, xs_c):
                cand_x = float(x0 + int(rx_c) * ds + mw * 0.5)
                cand_y = float(y0 + int(ry_c) * ds + mh * 0.5)
                s = float(res[int(ry_c), int(rx_c)])
                if any(math.hypot(cand_x - lx, cand_y - ly) <= 180.0 for lx, ly in anchor_pts):
                    s += 0.08
                if s > best_bonus_score:
                    best_bonus_score = s
                    best_loc = (int(rx_c), int(ry_c))

        margin = 64.0
        est_x = max(margin, min(self.canvas_size - margin, float(x0 + best_loc[0] * ds + mw * 0.5)))
        est_y = max(margin, min(self.canvas_size - margin, float(y0 + best_loc[1] * ds + mh * 0.5)))
        corr_dx, corr_dy, _ = self._align_to_canvas(
            mask, est_x, est_y, cur_corr_f32=curr_f32, corr_scale=corr_scale
        )
        rx = max(margin, min(self.canvas_size - margin, est_x + corr_dx))
        ry = max(margin, min(self.canvas_size - margin, est_y + corr_dy))
        return (rx, ry)

    def _calibrate_pos_from_tab(
        self,
        bgr: Optional[np.ndarray],
        wall_mask: np.ndarray,
        fog_mask: np.ndarray,
    ) -> Tuple[float, float]:
        """Tab 전체 지도는 오직 플레이어 좌표(pos_x, pos_y) 보정 전용으로만 사용하고 도화지·모자이크는 0px도 덮어쓰지 않습니다."""
        if int((self.canvas > 0).sum()) < 25:
            return (0.0, 0.0)
        tab_mask = wall_mask if int((wall_mask > 0).sum()) >= 25 else cv2.bitwise_or(wall_mask, fog_mask)
        if int((tab_mask > 0).sum()) < 25:
            return (0.0, 0.0)

        mh, mw = tab_mask.shape[:2]
        cx, cy = int(round(self.pos_x)), int(round(self.pos_y))
        search_r = 96
        rx0, ry0 = cx - mw // 2 - search_r, cy - mh // 2 - search_r
        rx1, ry1 = rx0 + mw + search_r * 2, ry0 + mh + search_r * 2

        ref_roi = np.zeros((mh + search_r * 2, mw + search_r * 2), dtype=np.uint8)
        sx0, sy0 = max(0, rx0), max(0, ry0)
        sx1, sy1 = min(self.canvas_size, rx1), min(self.canvas_size, ry1)
        if sx1 > sx0 and sy1 > sy0:
            ref_roi[sy0 - ry0 : sy1 - ry0, sx0 - rx0 : sx1 - rx0] = self.canvas[sy0:sy1, sx0:sx1]
        if int((ref_roi > 0).sum()) < 25:
            return (0.0, 0.0)

        ds = 2
        ref_blur = cv2.GaussianBlur(ref_roi, (5, 5), 0)
        ref_ds = cv2.resize(
            ref_blur,
            (max(16, ref_roi.shape[1] // ds), max(16, ref_roi.shape[0] // ds)),
            interpolation=cv2.INTER_AREA,
        )
        if float(ref_ds.std()) < 1e-3:
            return (0.0, 0.0)

        best_score = -1.0
        best_shift = (0.0, 0.0)
        best_sc = float(self._mode_scale.get(True, 1.0))
        # 학습된 Tab 비율을 1순위(단독 우선)로 시도해 0.1초 만에 즉시 0px 재정렬
        learned_sc = float(self._mode_scale.get(True, 1.0))
        scale_candidates: List[float] = [learned_sc] if self._tab_scale_learned else []
        for sc in (1.0, 0.90, 1.15, 0.75, 1.35):
            if not any(abs(sc - prev) < 0.03 for prev in scale_candidates):
                scale_candidates.append(sc)

        for idx_sc, sc in enumerate(scale_candidates):
            cand = self._scale_mask_centered(tab_mask, sc) if abs(sc - 1.0) >= 0.02 else tab_mask
            cand_blur = cv2.GaussianBlur(cand, (5, 5), 0)
            cand_ds = cv2.resize(
                cand_blur,
                (max(8, mw // ds), max(8, mh // ds)),
                interpolation=cv2.INTER_AREA,
            )
            if ref_ds.shape[0] < cand_ds.shape[0] or ref_ds.shape[1] < cand_ds.shape[1]:
                continue
            if float(cand_ds.std()) < 1e-3:
                continue
            res = cv2.matchTemplate(ref_ds, cand_ds, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            val = float(max_val)
            if val > best_score:
                best_score = val
                shift_x = float(max_loc[0] * ds - search_r)
                shift_y = float(max_loc[1] * ds - search_r)
                best_shift = (shift_x, shift_y)
                best_sc = float(sc)
            # 학습된 1순위 스케일이 충분히 일치하면 즉시 조기 종료
            if self._tab_scale_learned and idx_sc == 0 and val >= 0.45:
                break

        if best_score < 0.28:
            return (0.0, 0.0)

        self._mode_scale[True] = float(best_sc)
        self._tab_scale_learned = True
        self._save_persisted_tab_scale()
        self._vel_x = 0.0
        self._vel_y = 0.0

        shift_x, shift_y = best_shift
        margin = 64.0
        new_x = max(margin, min(self.canvas_size - margin, self.pos_x + shift_x))
        new_y = max(margin, min(self.canvas_size - margin, self.pos_y + shift_y))
        actual_dx = new_x - self.pos_x
        actual_dy = new_y - self.pos_y
        self.pos_x = new_x
        self.pos_y = new_y
        self.player_offset_x = 0.0
        self.player_offset_y = 0.0
        self._lost_streak = 0
        self.needs_tab_recalibration = False
        self.last_tab_recalibrated_ts = time.monotonic()
        self._prev_is_tab = False
        px_w, py_w = self.get_player_world_pos()
        if math.hypot(actual_dx, actual_dy) >= 0.5:
            self.trail.append((px_w, py_w))
            self._mark_visited(px_w, py_w)
            if len(self.trail) > 2000:
                self.trail = self.trail[-2000:]
        self._maybe_auto_save()
        return (actual_dx, actual_dy)

    def update(self, bgr: Optional[np.ndarray], zone_name: str = "") -> Tuple[float, float]:
        """새 프레임을 받아 코너 미니맵 원본 모자이크(1순위) + Tab 빈 곳 어시스트(2순위)로 누적합니다."""
        clean_zone = (zone_name or "").strip()
        if clean_zone and self.zone_name and clean_zone != self.zone_name:
            self.reset(clean_zone)
        elif clean_zone and not self.zone_name:
            self.zone_name = clean_zone

        wall_mask, fog_mask, is_tab = extract_map_wall_and_fog_masks(bgr)
        # 기본 모드(allow_tab_assist=False): Tab 전체 지도는 플레이어 좌표 계산 전용(도화지·모자이크 그리기 0px 금지),
        # 실제 지도 그리기는 오직 우측 상단 코너 미니맵으로만 수행합니다.
        if is_tab and not self.allow_tab_assist:
            return self._calibrate_pos_from_tab(bgr, wall_mask, fog_mask)
        mask = cv2.bitwise_or(wall_mask, fog_mask)
        outline_px = int((wall_mask > 0).sum()) + int((fog_mask > 0).sum())
        if int((mask > 0).sum()) < 15:
            return (0.0, 0.0)
        # 코너 미니맵 모자이크 덮어쓰기는 실제 벽+안개 윤곽선이 최소 40px 이상일 때만 허용 (패시브·메뉴 UI 오염 원천 차단)
        can_paste_corner_mosaic = (not is_tab) and (outline_px >= 40)

        # Tab↔코너 미니맵 모드 전환 시 기존 도화지와 다중 스케일 정합으로 끊김 없이 축척 보정
        if self._prev_is_tab is not None and self._prev_is_tab != is_tab:
            aligned_mask, shift_x, shift_y = self._align_mode_switch_mask(mask, is_tab)
            mode_sc = self._mode_scale.get(is_tab, 1.0)
            w_scaled = self._scale_mask_centered(wall_mask, mode_sc) if abs(mode_sc - 1.0) >= 0.02 else wall_mask
            f_scaled = self._scale_mask_centered(fog_mask, mode_sc) if abs(mode_sc - 1.0) >= 0.02 else fog_mask
            margin = 64.0
            est_x = max(margin, min(self.canvas_size - margin, self.pos_x + shift_x))
            est_y = max(margin, min(self.canvas_size - margin, self.pos_y + shift_y))
            cdx, cdy, cscore = self._align_to_canvas(aligned_mask, est_x, est_y, search_r=8)
            if cscore >= 0.25 or abs(shift_x) > 0.0 or abs(shift_y) > 0.0:
                if cscore >= 0.25:
                    est_x = float(round(max(margin, min(self.canvas_size - margin, est_x + cdx))))
                    est_y = float(round(max(margin, min(self.canvas_size - margin, est_y + cdy))))
                actual_dx = est_x - self.pos_x
                actual_dy = est_y - self.pos_y
                self.pos_x = est_x
                self.pos_y = est_y
                self._lost_streak = 0
                self.needs_tab_recalibration = False
                if is_tab:
                    self.last_tab_recalibrated_ts = time.monotonic()
                self._paste_mask_at(w_scaled, self.pos_x, self.pos_y, allow_decay=False)
                self._paste_fog_mask_at(f_scaled, self.pos_x, self.pos_y, allow_decay=False)
                if can_paste_corner_mosaic:
                    self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
                elif is_tab:
                    # Tab 어시스트는 빈 곳(priority==0)만 얇은 연보라 벽 + 하늘색 안개선으로 채움
                    self._paste_tab_assist_mosaic_at(w_scaled, f_scaled, self.pos_x, self.pos_y)
                self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=aligned_mask)
                self._update_landmarks()
                self._prev_f32, _ = self._make_corr_f32(aligned_mask)
                self._prev_is_tab = is_tab
                self._maybe_auto_save()
                return (actual_dx, actual_dy)

        # 학습된 모드별 월드 축척이 있으면 일관 적용
        mode_sc = self._mode_scale.get(is_tab, 1.0)
        if abs(mode_sc - 1.0) >= 0.02:
            wall_mask = self._scale_mask_centered(wall_mask, mode_sc)
            fog_mask = self._scale_mask_centered(fog_mask, mode_sc)
            mask = cv2.bitwise_or(wall_mask, fog_mask)

        # 고해상도(896x560)는 1/2 축소 후 블러해 FFT 위상 상관 속도를 4배 높입니다.
        curr_f32, corr_sc = self._make_corr_f32(mask)

        # 코너 미니맵일 때 인페인팅 전 원본에서 주황색 플레이어 × 오프셋을 실시간 갱신
        if not is_tab:
            self._update_player_cross_offset(bgr, mode_scale=self._mode_scale.get(is_tab, 1.0))

        # 최초 프레임 시 기준 프레임만 설정
        if self._prev_f32 is None or self._prev_f32.shape != curr_f32.shape:
            self._prev_f32 = curr_f32
            self._prev_is_tab = is_tab
            self._paste_mask_at(wall_mask, self.pos_x, self.pos_y)
            self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=False)
            if can_paste_corner_mosaic:
                self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
            elif is_tab:
                self._paste_tab_assist_mosaic_at(wall_mask, fog_mask, self.pos_x, self.pos_y)
            self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
            px_w, py_w = self.get_player_world_pos()
            if not self.trail:
                self.trail.append((px_w, py_w))
            self._mark_visited(px_w, py_w)
            self._maybe_auto_save()
            return (0.0, 0.0)

        # 1순위 (코너 미니맵): 깔끔한 1:1 정수 잠금 (±28px -> 실패 시 ±64px 대시/탈출사격 대응)
        # (Tab 896x560 고해상도 프레임은 아래 1/2 축소 phaseCorrelate + _align_to_canvas 0px 정수 잠금으로 ~12ms 고속 처리)
        if not is_tab:
            loc_mask = wall_mask if int((wall_mask > 0).sum()) >= 25 else mask
            loc = self._localize_near_pos(loc_mask, self.pos_x, self.pos_y, search_r=28)
            if loc is None:
                loc = self._localize_near_pos(loc_mask, self.pos_x, self.pos_y, search_r=64)

            if loc is not None:
                new_x, new_y, _score = loc
                actual_dx = new_x - self.pos_x
                actual_dy = new_y - self.pos_y
                self.pos_x = new_x
                self.pos_y = new_y
                self._lost_streak = 0
                self.needs_tab_recalibration = False
                self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, clean_double_lines=False)
                self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=True)
                if can_paste_corner_mosaic:
                    self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
                self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
                self._update_landmarks()
                px_w, py_w = self.get_player_world_pos()
                if math.hypot(actual_dx, actual_dy) >= 0.5:
                    self.trail.append((px_w, py_w))
                    self._mark_visited(px_w, py_w)
                    if len(self.trail) > 2000:
                        self.trail = self.trail[-2000:]
                self._prev_f32 = curr_f32
                self._maybe_auto_save()
                return (actual_dx, actual_dy)

        hann = self._get_hann(curr_f32.shape)
        (dx, dy), response = cv2.phaseCorrelate(self._prev_f32, curr_f32, hann)
        dx *= corr_sc
        dy *= corr_sc
        dist = math.hypot(dx, dy)

        # 원본 고해상도(896x560) 기준 최대 단일 프레임 이동 상한 180px + 저신뢰 계단 겹침 방지(response >= 0.22)
        # 코너 미니맵에서 1순위 _localize_near_pos(±64px)가 이미 실패했다면, 정지 오인(dist<0.5) 또는 저신뢰(response<0.42)·장거리(dist>64)도 위치 상실로 간주!
        corner_lost = (not is_tab) and (
            (dist < 0.5 and int((wall_mask > 0).sum()) >= 400)
            or response < 0.42
            or dist > 64.0
        )
        if response < 0.22 or dist > 180.0 or corner_lost:
            # Tab 전체 지도에서 phaseCorrelate가 흔들려도 기존 도화지 ±36px -> ±80px 직접 정수 잠금 우선 시도
            if is_tab:
                loc_tab = self._localize_near_pos(
                    wall_mask if int((wall_mask > 0).sum()) >= 25 else mask,
                    self.pos_x,
                    self.pos_y,
                    search_r=36,
                )
                if loc_tab is None:
                    loc_tab = self._localize_near_pos(
                        wall_mask if int((wall_mask > 0).sum()) >= 25 else mask,
                        self.pos_x,
                        self.pos_y,
                        search_r=80,
                    )
                if loc_tab is not None:
                    new_x, new_y, _sc = loc_tab
                    actual_dx = new_x - self.pos_x
                    actual_dy = new_y - self.pos_y
                    self.pos_x = new_x
                    self.pos_y = new_y
                    self._lost_streak = 0
                    self.needs_tab_recalibration = False
                    self.last_tab_recalibrated_ts = time.monotonic()
                    self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, clean_double_lines=True)
                    self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=True)
                    self._paste_tab_assist_mosaic_at(wall_mask, fog_mask, self.pos_x, self.pos_y)
                    self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
                    self._update_landmarks()
                    if math.hypot(actual_dx, actual_dy) >= 0.5:
                        self.trail.append((self.pos_x, self.pos_y))
                        self._mark_visited(self.pos_x, self.pos_y)
                        if len(self.trail) > 2000:
                            self.trail = self.trail[-2000:]
                    self._prev_f32 = curr_f32
                    self._maybe_auto_save()
                    return (actual_dx, actual_dy)
            reloc = self._relocalize_on_canvas(mask, curr_f32=curr_f32, corr_scale=corr_sc, min_score=0.42)
            if reloc is None:
                self._lost_streak += 1
                if self._lost_streak >= 3:
                    self.needs_tab_recalibration = True
                # 다층(계단·별도 공간) 자동 감지: 4프레임 이상 위치 상실 + 벽 픽셀 >= 250
                if (not is_tab) and self._lost_streak >= 4 and int((wall_mask > 0).sum()) >= 250:
                    # 1) 먼저 백업된 다른 층(_subfloors) 중에서 일치하는 기존 층(예: 계단 타고 1층 복귀) 탐색
                    sub_hit = self._relocalize_on_subfloor(mask, min_score=0.42)
                    if sub_hit is not None:
                        target_floor, sx_est, sy_est = sub_hit
                        self._subfloors[self.subfloor_index] = self._snapshot_current_floor()
                        self._restore_floor_snapshot(self._subfloors.pop(target_floor))
                        self.subfloor_index = int(target_floor)
                        corr_dx, corr_dy, _ = self._align_to_canvas(mask, sx_est, sy_est)
                        margin = 64.0
                        self.pos_x = max(margin, min(self.canvas_size - margin, sx_est + corr_dx))
                        self.pos_y = max(margin, min(self.canvas_size - margin, sy_est + corr_dy))
                        self._lost_streak = 0
                        self.needs_tab_recalibration = False
                        self._prev_f32 = curr_f32
                        self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, allow_decay=False)
                        self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=False)
                        if can_paste_corner_mosaic:
                            self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
                        self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
                        self._update_landmarks()
                        self._maybe_auto_save()
                        return (0.0, 0.0)
                    # 2) 어느 기존 층에도 맞지 않고 6프레임 이상 연속 상실 -> 현재 층 안전 백업 후 새 층(subfloor_index+1) 자동 전환!
                    if self._lost_streak >= 6:
                        reloc = self._relocalize_on_canvas(mask, curr_f32=curr_f32, corr_scale=corr_sc, min_score=0.34)
                        if reloc is None:
                            self._subfloors[self.subfloor_index] = self._snapshot_current_floor()
                            next_floor = max([self.subfloor_index] + list(self._subfloors.keys())) + 1
                            self.subfloor_index = int(next_floor)
                            self._clear_current_floor_canvas()
                            self._prev_f32 = curr_f32
                            self._prev_is_tab = is_tab
                            self._lost_streak = 0
                            self.needs_tab_recalibration = False
                            self._paste_mask_at(wall_mask, self.pos_x, self.pos_y)
                            self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=False)
                            if can_paste_corner_mosaic:
                                self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
                            self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
                            self._update_landmarks()
                            px_w, py_w = self.get_player_world_pos()
                            self.trail.append((px_w, py_w))
                            self._mark_visited(px_w, py_w)
                            self._maybe_auto_save()
                            return (0.0, 0.0)
                if reloc is None and self._lost_streak >= 3:
                    reloc = self._relocalize_on_canvas(mask, curr_f32=curr_f32, corr_scale=corr_sc, min_score=0.34)
                    if reloc is None:
                        # 미탐색 영역 워프 3회 연속 시 Tab 재동기화 안내 플래그 유지 + 기준 프레임 선행 재동기화
                        self._prev_f32 = curr_f32
                        return (0.0, 0.0)
            if reloc is not None:
                rx, ry = reloc
                actual_dx = rx - self.pos_x
                actual_dy = ry - self.pos_y
                self.pos_x = rx
                self.pos_y = ry
                self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, allow_decay=False)
                self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=False)
                if can_paste_corner_mosaic:
                    self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
                elif is_tab:
                    self.last_tab_recalibrated_ts = time.monotonic()
                    self._paste_tab_assist_mosaic_at(wall_mask, fog_mask, self.pos_x, self.pos_y, allow_decay=False)
                self._prev_f32 = curr_f32
                self._lost_streak = 0
                self.needs_tab_recalibration = False
                self.trail.append((self.pos_x, self.pos_y))
                self._mark_visited(self.pos_x, self.pos_y)
                if len(self.trail) > 2000:
                    self.trail = self.trail[-2000:]
                self._maybe_auto_save()
                return (actual_dx, actual_dy)
            return (0.0, 0.0)
        self._lost_streak = 0
        self.needs_tab_recalibration = False
        if dist < 0.5:
            self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, clean_double_lines=is_tab)
            self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=True)
            if can_paste_corner_mosaic:
                self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
            elif is_tab:
                self.last_tab_recalibrated_ts = time.monotonic()
                self._paste_tab_assist_mosaic_at(wall_mask, fog_mask, self.pos_x, self.pos_y)
            self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
            self._prev_f32 = curr_f32
            self._maybe_auto_save()
            return (0.0, 0.0)

        # 1단계: 직전 프레임 대비 이동량 추정
        moved_dx = -float(dx)
        moved_dy = -float(dy)
        margin = 64.0
        est_x = max(margin, min(self.canvas_size - margin, self.pos_x + moved_dx))
        est_y = max(margin, min(self.canvas_size - margin, self.pos_y + moved_dy))

        # 2단계: 실제 누적 도화지(self.canvas)와 직접 정합해 누적 드리프트 0px 보정
        corr_dx, corr_dy, canvas_resp = self._align_to_canvas(
            mask, est_x, est_y, cur_corr_f32=curr_f32, corr_scale=corr_sc
        )
        new_x = max(margin, min(self.canvas_size - margin, est_x + corr_dx))
        new_y = max(margin, min(self.canvas_size - margin, est_y + corr_dy))
        actual_dx = new_x - self.pos_x
        actual_dy = new_y - self.pos_y
        self.pos_x = new_x
        self.pos_y = new_y

        # 3단계: 1순위 코너 미니맵 원본 최신 덮어쓰기 / 2순위 Tab 빈 곳 어시스트 + 2채널 내부 갱신
        self._paste_mask_at(wall_mask, self.pos_x, self.pos_y, clean_double_lines=(is_tab and canvas_resp >= 0.14))
        self._paste_fog_mask_at(fog_mask, self.pos_x, self.pos_y, allow_decay=True)
        if can_paste_corner_mosaic:
            self._paste_corner_mosaic_at(bgr, self.pos_x, self.pos_y, scale=mode_sc)
        elif is_tab:
            self.last_tab_recalibrated_ts = time.monotonic()
            self._paste_tab_assist_mosaic_at(wall_mask, fog_mask, self.pos_x, self.pos_y)
        self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
        self.trail.append((self.pos_x, self.pos_y))
        self._mark_visited(self.pos_x, self.pos_y)
        if len(self.trail) > 2000:
            self.trail = self.trail[-2000:]
        self._prev_f32 = curr_f32
        self._maybe_auto_save()
        return (actual_dx, actual_dy)

    def render_stitched_map_bgr(
        self,
        size: int = 512,
        show_target: bool = True,
        show_portals: bool = False,
        show_trail: bool = False,
        show_start_marker: bool = False,
    ) -> Optional[np.ndarray]:
        """누적된 전체 지도(원본 모자이크/4색 지형 + 빨강/노랑 현재 위치 + 선택적 예측 목적지 + 방위)를 렌더링합니다.

        주의: Jev API 입력용으로 호출할 때는 반드시 show_target=False를 전달해 이전 예측 마커가
        다음 방향 판단을 오염시키지 않도록 하세요.
        """
        has_mosaic = int((self.mosaic_priority > 0).sum()) >= 50
        if has_mosaic:
            ys, xs = np.where((self.mosaic_priority > 0) | (self.canvas > 0))
        else:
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

        if self.portals:
            pxs = [p[0] for p in self.portals]
            pys = [p[1] for p in self.portals]
            min_x = min(min_x, int(math.floor(min(pxs))))
            max_x = max(max_x, int(math.ceil(max(pxs))))
            min_y = min(min_y, int(math.floor(min(pys))))
            max_y = max(max_y, int(math.ceil(max(pys))))

        target_pt = self.compute_predicted_target() if show_target else None
        if target_pt is not None:
            min_x = min(min_x, int(math.floor(target_pt[0])))
            max_x = max(max_x, int(math.ceil(target_pt[0])))
            min_y = min(min_y, int(math.floor(target_pt[1])))
            max_y = max(max_y, int(math.ceil(target_pt[1])))

        pad = 28
        span = max(64, max(max_x - min_x, max_y - min_y) + pad * 2)
        cx_box = (min_x + max_x) * 0.5
        cy_box = (min_y + max_y) * 0.5
        half = span * 0.5

        x0 = int(round(cx_box - half))
        y0 = int(round(cy_box - half))
        x1 = x0 + span
        y1 = y0 + span

        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(self.canvas_size, x1)
        sy1 = min(self.canvas_size, y1)
        out_size = max(128, int(size))
        if has_mosaic:
            # 1:1 POE2 원본 컬러 모자이크 렌더링 (1순위 코너 미니맵 원본 + 2순위 Tab 누적 선명 벽·안개)
            mosaic_sq = np.full((span, span, 3), (10, 10, 12), dtype=np.uint8)
            if sx1 > sx0 and sy1 > sy0:
                prio_src = self.mosaic_priority[sy0:sy1, sx0:sx1]
                p_src = prio_src > 0
                b_src = self.mosaic_bgr[sy0:sy1, sx0:sx1]
                dst_patch = mosaic_sq[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
                dst_patch[p_src] = b_src[p_src]
                # 코너 미니맵 원본(priority==2)은 100% 보존하고, Tab 누적 영역(priority!=2)은 최신 벽선·안개선으로 선명하게 보강
                non_corner = prio_src != 2
                w_tab = non_corner & (self.wall_canvas[sy0:sy1, sx0:sx1] > 0)
                if np.any(w_tab):
                    dst_patch[w_tab] = (225, 175, 195)
                f_tab = non_corner & (self.fog_canvas[sy0:sy1, sx0:sx1] > 0) & (~w_tab)
                if np.any(f_tab):
                    dst_patch[f_tab] = (250, 215, 70)
            interp_m = cv2.INTER_AREA if out_size < span else cv2.INTER_LINEAR
            img = cv2.resize(mosaic_sq, (out_size, out_size), interpolation=interp_m)
        else:
            # 합성/레거시 테스트 하위 호환 폴백 (self.canvas 직접 조작 시)
            wall_sq = np.zeros((span, span), dtype=np.uint8)
            fog_sq = np.zeros((span, span), dtype=np.uint8)
            if sx1 > sx0 and sy1 > sy0:
                w_src = self.wall_canvas[sy0:sy1, sx0:sx1]
                f_src = self.fog_canvas[sy0:sy1, sx0:sx1]
                if int((w_src > 0).sum()) == 0 and int((f_src > 0).sum()) == 0:
                    w_src = self.canvas[sy0:sy1, sx0:sx1]
                wall_sq[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = w_src
                fog_sq[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = f_src

            interp = cv2.INTER_NEAREST if out_size > span else cv2.INTER_AREA
            scaled_wall = cv2.resize(wall_sq, (out_size, out_size), interpolation=interp)
            scaled_fog = cv2.resize(fog_sq, (out_size, out_size), interpolation=interp)

            img = np.full((out_size, out_size, 3), (44, 38, 30), dtype=np.uint8)
            has_fog_channel = int((fog_sq > 0).sum()) >= 15
            sem = self._compute_semantic_grid(sx0, sy0, sx1, sy1, grid_size=256)
            if sem is not None and sx1 > sx0 and sy1 > sy0:
                reachable_g, blocked_g, frontier_g, _, _ = sem
                dx0_sq = int(round((sx0 - x0) * float(out_size) / float(span)))
                dy0_sq = int(round((sy0 - y0) * float(out_size) / float(span)))
                dx1_sq = int(round((sx1 - x0) * float(out_size) / float(span)))
                dy1_sq = int(round((sy1 - y0) * float(out_size) / float(span)))
                dw_sq = max(1, dx1_sq - dx0_sq)
                dh_sq = max(1, dy1_sq - dy0_sq)

                sub = img[max(0, dy0_sq) : min(out_size, dy1_sq), max(0, dx0_sq) : min(out_size, dx1_sq)]
                sh, sw = sub.shape[:2]
                if sh > 0 and sw > 0:
                    blk_r = cv2.resize(blocked_g.astype(np.uint8) * 255, (dw_sq, dh_sq), interpolation=cv2.INTER_NEAREST)
                    wlk_r = cv2.resize(reachable_g.astype(np.uint8) * 255, (dw_sq, dh_sq), interpolation=cv2.INTER_NEAREST)
                    fr_dil = cv2.dilate(frontier_g.astype(np.uint8) * 255, _TIGHT_GUARD_KERNEL)
                    fr_r = cv2.resize(fr_dil, (dw_sq, dh_sq), interpolation=cv2.INTER_NEAREST)

                    ox_c = max(0, -dx0_sq)
                    oy_c = max(0, -dy0_sq)
                    blk_c = blk_r[oy_c : oy_c + sh, ox_c : ox_c + sw] > 0
                    wlk_c = wlk_r[oy_c : oy_c + sh, ox_c : ox_c + sw] > 0
                    fr_c = fr_r[oy_c : oy_c + sh, ox_c : ox_c + sw] > 0

                    sub[blk_c] = (28, 20, 52)
                    sub[wlk_c] = (14, 14, 18)
                    if not has_fog_channel:
                        sub[fr_c] = (110, 255, 130)

            wall_alpha = np.clip(scaled_wall.astype(np.float32) / 140.0, 0.0, 1.0)
            wall_m = wall_alpha > 0.05
            if np.any(wall_m):
                a = wall_alpha[wall_m]
                img[wall_m, 0] = np.clip(img[wall_m, 0] * (1.0 - a) + 225.0 * a, 0, 255).astype(np.uint8)
                img[wall_m, 1] = np.clip(img[wall_m, 1] * (1.0 - a) + 165.0 * a, 0, 255).astype(np.uint8)
                img[wall_m, 2] = np.clip(img[wall_m, 2] * (1.0 - a) + 180.0 * a, 0, 255).astype(np.uint8)

            fog_alpha = np.clip(scaled_fog.astype(np.float32) / 130.0, 0.0, 1.0)
            fog_m = fog_alpha > 0.05
            if np.any(fog_m):
                a = fog_alpha[fog_m]
                img[fog_m, 0] = np.clip(img[fog_m, 0] * (1.0 - a) + 255.0 * a, 0, 255).astype(np.uint8)
                img[fog_m, 1] = np.clip(img[fog_m, 1] * (1.0 - a) + 235.0 * a, 0, 255).astype(np.uint8)
                img[fog_m, 2] = np.clip(img[fog_m, 2] * (1.0 - a) + 45.0 * a, 0, 255).astype(np.uint8)

        scale_pt = float(out_size) / float(span)

        def _to_px(px: float, py: float) -> Tuple[int, int]:
            return (
                int(round((px - x0) * scale_pt)),
                int(round((py - y0) * scale_pt)),
            )

        # 지나온 발자취는 기본 비표시(show_trail=False)로 지도 가림 제거 (명시 요청 시에만 표시)
        if show_trail and len(self.trail) >= 2:
            pts = np.array([_to_px(px, py) for px, py in self.trail], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=False, color=(94, 197, 34), thickness=2, lineType=cv2.LINE_AA)

        # 포털 마커는 기본 비표시(show_portals=False)로 정체모를 주황 사각형 시각 노이즈를 완전히 제거
        if show_portals:
            for px_w, py_w in self.portals:
                p_door = _to_px(px_w, py_w)
                half_w = max(3, int(round(out_size * 0.008)))
                half_h = max(4, int(round(out_size * 0.010)))
                pt1 = (p_door[0] - half_w, p_door[1] - half_h)
                pt2 = (p_door[0] + half_w, p_door[1] + half_h)
                cv2.rectangle(img, pt1, pt2, (0, 145, 255), -1)
                cv2.rectangle(img, pt1, pt2, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # 현재 캐릭터 위치 (빨강 외곽 + 노랑 중심 십자/원 — 실제 주황 × 오프셋 반영)
        px_cur, py_cur = self.get_player_world_pos()
        p_cur = _to_px(px_cur, py_cur)

        # Jev 입력용 진입 시작점(START) 마커 (show_start_marker=True일 때만 표시)
        if show_start_marker and (self._start_recorded or len(self.trail) > 0):
            p_start = _to_px(self.start_x, self.start_y)
            if 4 <= p_start[0] <= out_size - 4 and 4 <= p_start[1] <= out_size - 4:
                cv2.circle(img, p_start, 6, (255, 220, 120), 2, lineType=cv2.LINE_AA)
                sx_lbl = max(6, min(out_size - 48, p_start[0] - 18))
                sy_lbl = max(24, p_start[1] - 10)
                cv2.putText(img, "START", (sx_lbl, sy_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 235, 160), 1, cv2.LINE_AA)

        # 예측 목적지 마커 (대시보드 미리보기 전용: 금빛 점선 화살표 + 이중 타깃 원 ◎ + TARGET 라벨)
        if target_pt is not None:
            p_tgt = _to_px(target_pt[0], target_pt[1])
            dx_l = float(p_tgt[0] - p_cur[0])
            dy_l = float(p_tgt[1] - p_cur[1])
            seg_len = math.hypot(dx_l, dy_l)
            if seg_len >= 12.0:
                steps = max(4, int(seg_len // 10.0))
                for s_i in range(0, steps, 2):
                    t0_s = float(s_i) / float(steps)
                    t1_s = min(1.0, float(s_i + 1) / float(steps))
                    q0 = (int(round(p_cur[0] + dx_l * t0_s)), int(round(p_cur[1] + dy_l * t0_s)))
                    q1 = (int(round(p_cur[0] + dx_l * t1_s)), int(round(p_cur[1] + dy_l * t1_s)))
                    cv2.line(img, q0, q1, (92, 176, 224), 2, lineType=cv2.LINE_AA)
            # 금빛 이중 타깃 원 + 십자
            cv2.circle(img, p_tgt, 12, (92, 176, 224), 2, lineType=cv2.LINE_AA)
            cv2.circle(img, p_tgt, 5, (70, 220, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(img, (p_tgt[0] - 15, p_tgt[1]), (p_tgt[0] + 15, p_tgt[1]), (92, 176, 224), 1, lineType=cv2.LINE_AA)
            cv2.line(img, (p_tgt[0], p_tgt[1] - 15), (p_tgt[0], p_tgt[1] + 15), (92, 176, 224), 1, lineType=cv2.LINE_AA)
            lbl_x = max(6, min(out_size - 64, p_tgt[0] - 24))
            lbl_y = max(34, p_tgt[1] - 16)
            cv2.putText(img, "TARGET", (lbl_x, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (92, 200, 255), 1, cv2.LINE_AA)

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
