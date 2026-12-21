"""POE2 카메라 보정 잔여 광학 흐름 검출기."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

FLOW_WIDTH = 256
FLOW_HEIGHT = 154

DEFAULT_BASE_MAG_THRESHOLD = 1.60
DEFAULT_MIN_COHERENCE = 0.65
DEFAULT_MIN_FILL_RATIO = 0.38

_HANNING_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_hanning(w: int, h: int) -> np.ndarray:
    key = (w, h)
    win = _HANNING_CACHE.get(key)
    if win is None:
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        _HANNING_CACHE[key] = win
    return win


def _estimate_global_camera_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
    """HUD와 중앙 보스/플레이어 영역을 제외한 배경 4구역 위상 상관 중앙값으로 전역 카메라 이동량(dx, dy)을 추정합니다."""
    fh, fw = prev_gray.shape[:2]
    rois = (
        (int(fh * 0.16), int(fh * 0.42), int(fw * 0.10), int(fw * 0.34)),
        (int(fh * 0.52), int(fh * 0.76), int(fw * 0.10), int(fw * 0.34)),
        (int(fh * 0.16), int(fh * 0.42), int(fw * 0.64), int(fw * 0.84)),
        (int(fh * 0.52), int(fh * 0.76), int(fw * 0.64), int(fw * 0.88)),
    )
    dxs: List[float] = []
    dys: List[float] = []
    for y0, y1, x0, x1 in rois:
        if y1 - y0 < 20 or x1 - x0 < 20:
            continue
        p0 = prev_gray[y0:y1, x0:x1].astype(np.float32)
        p1 = curr_gray[y0:y1, x0:x1].astype(np.float32)
        if float(np.std(p0)) < 1.0 and float(np.std(p1)) < 1.0:
            continue
        p0 -= float(np.mean(p0))
        p1 -= float(np.mean(p1))
        win = _get_hanning(p0.shape[1], p0.shape[0])
        (dx, dy), resp = cv2.phaseCorrelate(p0, p1, win)
        if resp >= 0.10 and math.isfinite(dx) and math.isfinite(dy):
            dxs.append(float(dx))
            dys.append(float(dy))
    if len(dxs) >= 3:
        return float(np.median(dxs)), float(np.median(dys))

    y0, y1 = int(fh * 0.12), int(fh * 0.76)
    x0, x1 = int(fw * 0.20), int(fw * 0.76)
    if y1 - y0 < 32 or x1 - x0 < 32:
        return 0.0, 0.0
    p0 = prev_gray[y0:y1, x0:x1].astype(np.float32)
    p1 = curr_gray[y0:y1, x0:x1].astype(np.float32)
    p0 -= float(np.mean(p0))
    p1 -= float(np.mean(p1))
    win = _get_hanning(p0.shape[1], p0.shape[0])
    (dx, dy), resp = cv2.phaseCorrelate(p0, p1, win)
    if resp < 0.12 or not (math.isfinite(dx) and math.isfinite(dy)):
        return 0.0, 0.0
    return float(dx), float(dy)


def _is_in_hud_mask(nx: float, ny: float) -> bool:
    """상하단 HUD · 상단 타겟/보스 바 · 좌/우하단 HP/MP 텍스트 · 좌측 파티원 UI · 우측 끝 지역/퀘스트 텍스트 제외."""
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
    if nx < 0.08 and 0.12 <= ny <= 0.50:
        return True
    if nx > 0.85 and ny < 0.30:
        return True
    return False


def _build_base_valid_mask(fw: int, fh: int) -> np.ndarray:
    """HUD · 상단 보스바 · 좌/우하단 텍스트 · 좌측 파티원 · 우측 끝 지역/퀘스트 · 중앙 캐릭터(0.075) 제외 마스크."""
    valid = np.zeros((fh, fw), dtype=np.uint8)
    y_top = int(fh * 0.035)
    y_bot = int(fh * 0.80)
    if y_bot > y_top:
        valid[y_top:y_bot, :] = 255

    valid[:int(fh * 0.14), int(fw * 0.28):int(fw * 0.72)] = 0
    valid[int(fh * 0.71):, :int(fw * 0.22)] = 0
    valid[int(fh * 0.71):, int(fw * 0.82):] = 0
    valid[:int(fh * 0.14), :int(fw * 0.12)] = 0
    valid[int(fh * 0.12):int(fh * 0.50), :int(fw * 0.08)] = 0
    valid[:int(fh * 0.30), int(fw * 0.85):] = 0

    cx, cy = int(fw * 0.50), int(fh * 0.47)
    player_r = int(min(fw, fh) * 0.075)
    cv2.circle(valid, (cx, cy), player_r, 0, -1)
    return valid


def _build_skill_effect_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    b_ch, _, r_ch = cv2.split(img_bgr)
    ice = cv2.bitwise_and(cv2.compare(b_ch, 145, cv2.CMP_GE), cv2.compare(cv2.subtract(b_ch, r_ch), 22, cv2.CMP_GE))
    flash = cv2.inRange(img_bgr, (165, 170, 165), (255, 255, 255))
    return cv2.dilate(cv2.bitwise_or(ice, flash), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


def _to_small_bgr_and_gray(img: np.ndarray, fw: int, fh: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """입력 이미지를 광학 흐름 계산용 (fw, fh) 크기의 BGR(선택)과 Grayscale로 축소합니다."""
    if img.ndim == 3:
        small_bgr = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        return small_bgr, small_gray
    small_gray = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
    return None, small_gray


def detect_monsters_residual_flow_bgr(
    prev_bgr: Optional[np.ndarray],
    curr_bgr: Optional[np.ndarray],
    ignore_mask: Optional[np.ndarray] = None,
    *,
    flow_size: Tuple[int, int] = (FLOW_WIDTH, FLOW_HEIGHT),
    base_mag_threshold: float = DEFAULT_BASE_MAG_THRESHOLD,
    min_coherence: float = DEFAULT_MIN_COHERENCE,
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO,
    boss_active: bool = False,
) -> List[Dict[str, Any]]:
    """잔여 광학 흐름 + 방향 일관성(Mean Resultant Length)으로 살아 움직이는 몬스터를 검출합니다.

    Args:
        prev_bgr: 직전 프레임 (BGR 또는 Grayscale).
        curr_bgr: 현재 프레임 (prev_bgr과 동일 해상도).
        ignore_mask: 추가로 제외할 픽셀 마스크 (원본 해상도, 0 초과 픽셀 제외).
        flow_size: 광학 흐름 계산용 축소 해상도 (width, height).
        base_mag_threshold: 잔여 흐름 크기 하한(px, 축소 해상도 기준).
        min_coherence: 뭉치 내부 흐름 벡터 방향 일관성 하한 (0~1, 기본 0.65).
        min_fill_ratio: 바운딩 박스 대비 연속 픽셀 채움률 하한 (기본 0.38).
        boss_active: 상단 보스 체력바 활성 여부 (True일 때 대형 보스 본체 크기 상한·일관성 완화).

    Returns:
        `poe2_local_reflex_bot.py` 호환 딕셔너리 리스트 (화면 중앙에서 가까운 순):
        [{"x", "y", "w", "h", "aimX", "aimY", "kind": "motion", "flowMag", "coherence", "blobArea", "largeBody"}, ...]
    """
    if prev_bgr is None or curr_bgr is None:
        return []
    if prev_bgr.shape[:2] != curr_bgr.shape[:2]:
        return []

    orig_h, orig_w = curr_bgr.shape[:2]
    if orig_h < 120 or orig_w < 160:
        return []

    fw, fh = int(flow_size[0]), int(flow_size[1])
    prev_small_bgr, prev_gray = _to_small_bgr_and_gray(prev_bgr, fw, fh)
    curr_small_bgr, curr_gray = _to_small_bgr_and_gray(curr_bgr, fw, fh)

    cam_dx, cam_dy = _estimate_global_camera_shift(prev_gray, curr_gray)
    max_cam_ratio = 0.042 if boss_active else 0.018
    if math.hypot(cam_dx, cam_dy) > fw * max_cam_ratio:
        return []
    warp_mat = np.float32([[1.0, 0.0, cam_dx], [0.0, 1.0, cam_dy]])
    if abs(cam_dx) > 0.05 or abs(cam_dy) > 0.05:
        prev_aligned_gray = cv2.warpAffine(prev_gray, warp_mat, (fw, fh), borderMode=cv2.BORDER_REPLICATE)
    else:
        prev_aligned_gray = prev_gray

    ig_small: Optional[np.ndarray] = None
    if ignore_mask is not None and ignore_mask.shape[:2] == (orig_h, orig_w):
        ig_small = cv2.resize(ignore_mask, (fw, fh), interpolation=cv2.INTER_AREA)
        ig_pad = cv2.dilate(ig_small, np.ones((7, 7), np.uint8), iterations=1)
        cv2.copyTo(prev_aligned_gray, ig_pad, curr_gray)

    curr_diff = cv2.absdiff(curr_gray, prev_aligned_gray)
    valid = _build_base_valid_mask(fw, fh)
    cam_pad_x = max(5, min(fw // 5, int(math.ceil(abs(cam_dx))) + 2))
    cam_pad_y = min(fh // 5, int(math.ceil(abs(cam_dy))) + 2) if (abs(cam_dx) > 0.05 or abs(cam_dy) > 0.05) else 0
    valid[:, :cam_pad_x] = valid[:, fw - cam_pad_x:] = 0
    if cam_pad_y > 0:
        valid[:cam_pad_y, :] = valid[fh - cam_pad_y:, :] = 0
    changed = cv2.bitwise_and(cv2.compare(curr_diff, 18, cv2.CMP_GE), valid)
    changed_count = cv2.countNonZero(changed)
    max_changed_ratio = 0.38 if boss_active else 0.30
    if changed_count < 8 or changed_count > cv2.countNonZero(valid) * max_changed_ratio:
        return []
    density = cv2.blur(changed, (5, 5))
    if cv2.minMaxLoc(density)[1] < 255 * min_fill_ratio:
        return []

    flow = cv2.calcOpticalFlowFarneback(
        curr_gray,
        prev_aligned_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=9,
        iterations=1,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    fx = -flow[..., 0]
    fy = -flow[..., 1]

    bg_sel = valid > 0
    if not np.any(bg_sel):
        return []

    med_fx = float(np.median(fx[bg_sel]))
    med_fy = float(np.median(fy[bg_sel]))
    total_cam_dx = cam_dx + med_fx
    total_cam_dy = cam_dy + med_fy
    cam_speed = math.hypot(total_cam_dx, total_cam_dy)

    rfx = fx - med_fx
    rfy = fy - med_fy
    rmag = cv2.magnitude(rfx, rfy)

    pad_x = min(fw // 5, int(math.ceil(abs(total_cam_dx))) + 4)
    pad_y = min(fh // 5, int(math.ceil(abs(total_cam_dy))) + 4)
    valid[:pad_y, :] = 0
    valid[fh - pad_y:, :] = 0
    valid[:, :pad_x] = 0
    valid[:, fw - pad_x:] = 0

    if ig_small is not None:
        valid[ig_pad > 0] = 0

    fx_mask: Optional[np.ndarray] = None
    if prev_small_bgr is not None and curr_small_bgr is not None:
        fx_prev = _build_skill_effect_mask_bgr(prev_small_bgr)
        if abs(cam_dx) > 0.05 or abs(cam_dy) > 0.05:
            fx_prev = cv2.warpAffine(fx_prev, warp_mat, (fw, fh), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fx_mask = cv2.bitwise_or(fx_prev, _build_skill_effect_mask_bgr(curr_small_bgr))
        valid[fx_mask > 0] = 0

    if boss_active:
        res_cam_speed = math.hypot(med_fx, med_fy)
        warp_cam_speed = math.hypot(cam_dx, cam_dy)
        mag_thr = (
            float(base_mag_threshold)
            + max(0.0, res_cam_speed - 1.5) * 0.55
            + min(0.45, max(0.0, warp_cam_speed - 2.5) * 0.08)
        )
    else:
        mag_thr = float(base_mag_threshold) + max(0.0, cam_speed - 1.5) * 0.55

    motion = ((rmag >= mag_thr) & (valid > 0)).astype(np.uint8) * 255
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(motion, connectivity=8)
    if num_labels <= 1:
        return []

    min_area = max(18 if boss_active else 20, int(fw * fh * 0.00045))
    max_area = int(fw * fh * (0.18 if boss_active else 0.035))
    min_bw = max(4, int(fw * 0.013))
    min_bh = max(5, int(fh * 0.024))
    max_bw = int(fw * (0.38 if boss_active else 0.18))
    max_bh = int(fh * (0.50 if boss_active else 0.25))
    large_blob_area = int(fw * fh * 0.012)

    sx = orig_w / float(fw)
    sy = orig_h / float(fh)
    orig_cx = orig_w * 0.50
    orig_cy = orig_h * 0.47
    orig_player_r = min(orig_w, orig_h) * 0.075

    results: List[Tuple[float, Dict[str, Any]]] = []

    for lbl in range(1, num_labels):
        blob_area = int(stats_cc[lbl, cv2.CC_STAT_AREA])
        if blob_area < min_area or blob_area > max_area:
            continue

        bx = int(stats_cc[lbl, cv2.CC_STAT_LEFT])
        by = int(stats_cc[lbl, cv2.CC_STAT_TOP])
        bw = int(stats_cc[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_cc[lbl, cv2.CC_STAT_HEIGHT])
        if bw < min_bw or bh < min_bh or bw > max_bw or bh > max_bh:
            continue

        aspect = bw / float(max(1, bh))
        if aspect < 0.28 or aspect > 3.0:
            continue

        fill_ratio = float(blob_area) / float(max(1, bw * bh))
        if fill_ratio < float(min_fill_ratio):
            continue

        if fx_mask is not None:
            fx_roi = fx_mask[by:by + bh, bx:bx + bw]
            if fx_roi.size > 0 and float(np.mean(fx_roi > 0)) >= 0.12:
                continue
        if ig_small is not None:
            ig_roi = ig_small[by:by + bh, bx:bx + bw]
            if ig_roi.size > 0 and float(np.mean(ig_roi > 0)) >= 0.08:
                continue

        blob_mask = labels[by:by + bh, bx:bx + bw] == lbl
        roi_rmag = rmag[by:by + bh, bx:bx + bw][blob_mask]
        if roi_rmag.size == 0:
            continue
        roi_rfx = rfx[by:by + bh, bx:bx + bw][blob_mask]
        roi_rfy = rfy[by:by + bh, bx:bx + bw][blob_mask]

        safe_mag = np.maximum(roi_rmag, 1e-6)
        mean_ux = float(np.mean(roi_rfx / safe_mag))
        mean_uy = float(np.mean(roi_rfy / safe_mag))
        coherence = math.hypot(mean_ux, mean_uy)
        large_blob = bool(boss_active and blob_area >= large_blob_area)
        eff_min_coherence = float(min_coherence) * 0.55 if large_blob else float(min_coherence)
        if coherence < eff_min_coherence:
            continue

        flow_mag = float(np.mean(roi_rmag))

        roi_diff = curr_diff[by:by + bh, bx:bx + bw]
        body_mask = blob_mask & (roi_diff >= 18)
        if np.count_nonzero(body_mask) < max(6, blob_area * 0.055):
            continue
        ys_m, xs_m = np.nonzero(body_mask)
        flow_x = float(np.mean(roi_rfx)) * sx
        flow_y = float(np.mean(roi_rfy)) * sy
        offset = 0.5 if coherence >= 0.90 else 0.0
        aim_x = round((bx + float(np.mean(xs_m)) + 0.5) * sx + offset*flow_x)
        aim_y = round((by + float(np.mean(ys_m)) + 0.5) * sy + offset*flow_y)
        max_ow = orig_w * (0.24 if boss_active else 0.09)
        max_oh = orig_h * (0.36 if boss_active else 0.18)
        ow = round(min(max_ow, max(orig_w*0.027, (bw-8)*sx)))
        oh = round(min(max_oh, max(orig_h*0.061, (bh-8)*sy)))
        ox = max(0, min(orig_w-ow, aim_x-ow//2))
        oy = max(0, min(orig_h-oh, aim_y-oh//2))

        if not (0 <= aim_x < orig_w and 0 <= aim_y < orig_h):
            continue
        if _is_in_hud_mask(aim_x / float(orig_w), aim_y / float(orig_h)):
            continue
        dist = math.hypot(aim_x - orig_cx, aim_y - orig_cy)
        if dist < orig_player_r:
            continue

        is_large = bool(large_blob or (ow * oh >= orig_w * orig_h * 0.012))
        box_dict: Dict[str, Any] = {
            "x": ox,
            "y": oy,
            "w": ow,
            "h": oh,
            "aimX": aim_x,
            "aimY": aim_y,
            "kind": "motion",
            "flowMag": round(flow_mag, 3),
            "flowX": round(flow_x, 3),
            "flowY": round(flow_y, 3),
            "coherence": round(coherence, 3),
            "blobArea": blob_area,
        }
        if is_large:
            box_dict["largeBody"] = True

        results.append((dist, box_dict))

    results.sort(key=lambda item: item[0])
    return [box for _, box in results]
