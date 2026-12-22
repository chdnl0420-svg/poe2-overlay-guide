"""POE2 카메라 보정 잔여 광학 흐름 검출기."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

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


def _estimate_global_camera_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float, bool]:
    """HUD와 중앙 보스/플레이어 영역을 제외한 배경 4구역 위상 상관 중앙값으로 전역 카메라 이동량(dx, dy, 신뢰 여부)을 추정합니다."""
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
        p0 = cv2.GaussianBlur(prev_gray[y0:y1, x0:x1].astype(np.float32), (3, 3), 0)
        p1 = cv2.GaussianBlur(curr_gray[y0:y1, x0:x1].astype(np.float32), (3, 3), 0)
        if float(np.std(p0)) < 1.0 and float(np.std(p1)) < 1.0:
            continue
        p0 -= float(np.mean(p0))
        p1 -= float(np.mean(p1))
        win = _get_hanning(p0.shape[1], p0.shape[0])
        (dx, dy), resp = cv2.phaseCorrelate(p0, p1, win)
        if resp >= 0.15 and math.isfinite(dx) and math.isfinite(dy):
            dxs.append(float(dx))
            dys.append(float(dy))
    if len(dxs) >= 3 or (len(dxs) == 2 and math.hypot(dxs[0] - dxs[1], dys[0] - dys[1]) <= 2.2):
        return float(np.median(dxs)), float(np.median(dys)), True

    y0, y1 = int(fh * 0.12), int(fh * 0.76)
    x0, x1 = int(fw * 0.20), int(fw * 0.76)
    if y1 - y0 < 32 or x1 - x0 < 32:
        return 0.0, 0.0, False
    p0 = prev_gray[y0:y1, x0:x1].astype(np.float32)
    p1 = curr_gray[y0:y1, x0:x1].astype(np.float32)
    p0 -= float(np.mean(p0))
    p1 -= float(np.mean(p1))
    win = _get_hanning(p0.shape[1], p0.shape[0])
    (dx, dy), resp = cv2.phaseCorrelate(p0, p1, win)
    if resp < 0.20 or not (math.isfinite(dx) and math.isfinite(dy)):
        return 0.0, 0.0, False
    return float(dx), float(dy), True


def _align_prev_for_residual_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    track_mask: np.ndarray,
    fw: int,
    fh: int,
    hint_dx: Optional[float] = None,
    hint_dy: Optional[float] = None,
) -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
    """4분할 배경 타일 균등 LK 특징점 + RANSAC 호모그래피로 카메라 이동을 보정하고 정렬 신뢰도와 잔차를 함께 반환합니다."""
    pc_dx, pc_dy, pc_ok = _estimate_global_camera_shift(prev_gray, curr_gray)
    hint_valid = (
        hint_dx is not None
        and hint_dy is not None
        and math.isfinite(float(hint_dx))
        and math.isfinite(float(hint_dy))
    )
    h_dx = float(hint_dx) if hint_valid else 0.0
    h_dy = float(hint_dy) if hint_valid else 0.0
    used_hint = False
    if not pc_ok and hint_valid and (abs(h_dx) > 0.01 or abs(h_dy) > 0.01):
        pc_dx, pc_dy = h_dx, h_dy
        used_hint = True
    has_pc = bool(pc_ok or used_hint) and (abs(pc_dx) > 0.01 or abs(pc_dy) > 0.01)

    mid_x, mid_y = fw // 2, fh // 2
    quad_slices = (
        (0, mid_y, 0, mid_x),
        (0, mid_y, mid_x, fw),
        (mid_y, fh, 0, mid_x),
        (mid_y, fh, mid_x, fw),
    )
    pts_parts: List[np.ndarray] = []
    for y0, y1, x0, x1 in quad_slices:
        q_mask = np.zeros_like(track_mask)
        q_mask[y0:y1, x0:x1] = track_mask[y0:y1, x0:x1]
        if cv2.countNonZero(q_mask) < 60:
            continue
        q_pts = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=60, qualityLevel=0.005, minDistance=7, mask=q_mask, blockSize=5,
        )
        if q_pts is not None and len(q_pts) > 0:
            pts_parts.append(q_pts)
    pts0 = np.concatenate(pts_parts, axis=0) if pts_parts else None

    chosen_H: Optional[np.ndarray] = None
    chosen_dx = pc_dx
    chosen_dy = pc_dy
    align_method = "phase" if pc_ok else ("hint" if used_hint else "none")
    inlier_ratio = 0.0

    def _fit_lk_homography(use_initial_flow: bool) -> Optional[Tuple[np.ndarray, float, float, float]]:
        if pts0 is None or len(pts0) < 12:
            return None
        if use_initial_flow:
            init_pts = pts0.astype(np.float32) + np.array([[[pc_dx, pc_dy]]], dtype=np.float32)
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, pts0, init_pts, winSize=(21, 21), maxLevel=4,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
        else:
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, pts0, None, winSize=(21, 21), maxLevel=4,
            )
        ok = status.ravel() == 1 if status is not None else np.zeros(len(pts0), dtype=bool)
        p0 = pts0[ok].reshape(-1, 2)
        p1 = pts1[ok].reshape(-1, 2)
        if has_pc and len(p0) >= 10:
            deltas = p1 - p0
            near_pc = np.hypot(deltas[:, 0] - pc_dx, deltas[:, 1] - pc_dy) <= max(3.5, math.hypot(pc_dx, pc_dy) * 0.35)
            if int(np.count_nonzero(near_pc)) >= 10:
                p0 = p0[near_pc]
                p1 = p1[near_pc]
        if len(p0) < 10:
            return None
        H, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 1.8)
        if H is None or inliers is None:
            return None
        inl = inliers.ravel().astype(bool)
        inl_cnt = int(np.count_nonzero(inl))
        det_a = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
        if not (
            inl_cnt >= 8
            and inl_cnt >= len(p0) * 0.35
            and 0.65 <= det_a <= 1.45
            and abs(float(H[2, 0])) < 0.002
            and abs(float(H[2, 1])) < 0.002
        ):
            return None
        shifts = p1[inl] - p0[inl]
        cam_dx = float(np.median(shifts[:, 0]))
        cam_dy = float(np.median(shifts[:, 1]))
        if has_pc and math.hypot(cam_dx - pc_dx, cam_dy - pc_dy) > max(3.5, math.hypot(pc_dx, pc_dy) * 0.35):
            return None
        return H.astype(np.float32), cam_dx, cam_dy, float(inl_cnt) / float(max(1, len(p0)))

    lk_res = _fit_lk_homography(True) if (has_pc and math.hypot(pc_dx, pc_dy) >= 2.0) else None
    if lk_res is None:
        lk_res = _fit_lk_homography(False)
    if lk_res is not None:
        chosen_H, chosen_dx, chosen_dy, inlier_ratio = lk_res
        align_method = "lk_ransac"
    else:
        chosen_H = np.array([[1.0, 0.0, chosen_dx], [0.0, 1.0, chosen_dy], [0.0, 0.0, 1.0]], dtype=np.float32)

    bg_sel = track_mask > 0
    if abs(chosen_dx) > 0.05 or abs(chosen_dy) > 0.05:
        warped = cv2.warpPerspective(prev_gray, chosen_H, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = prev_gray
    if np.any(bg_sel):
        diff_bg = cv2.absdiff(curr_gray, warped)[bg_sel]
        unaligned_bg = cv2.absdiff(curr_gray, prev_gray)[bg_sel]
        align_residual = float(np.median(diff_bg))
        unaligned_residual = float(np.median(unaligned_bg))
    else:
        align_residual = 0.0
        unaligned_residual = 0.0

    hint_mag = math.hypot(h_dx, h_dy) if hint_valid else 0.0
    cam_mag = math.hypot(chosen_dx, chosen_dy)
    align_ok = True
    align_reason = "ok"
    if align_method == "none" and hint_mag >= 3.0 and align_residual >= 10.0:
        align_ok = False
        align_reason = "zero_align_with_hint"
    elif align_method == "none" and unaligned_residual >= 20.0:
        align_ok = False
        align_reason = "unaligned_scene_cut"
    elif align_residual >= 24.0:
        align_ok = False
        align_reason = "high_align_residual"
    elif cam_mag >= 2.0 and align_residual > max(16.0, unaligned_residual * 1.15):
        align_ok = False
        align_reason = "warp_worsened_residual"

    meta = {
        "alignOk": align_ok,
        "alignReason": align_reason,
        "method": align_method,
        "inlierRatio": round(inlier_ratio, 3),
        "alignResidual": round(align_residual, 2),
        "unalignedResidual": round(unaligned_residual, 2),
        "pcOk": bool(pc_ok),
        "usedHint": bool(used_hint),
    }
    return chosen_H, chosen_dx, chosen_dy, meta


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
    if nx < 0.045 and 0.12 <= ny <= 0.50:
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
    valid[int(fh * 0.12):int(fh * 0.50), :int(fw * 0.045)] = 0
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


def _is_terrain_parallax_blob(
    rmag: np.ndarray,
    valid: np.ndarray,
    labels: np.ndarray,
    lbl: int,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    flow_mag: float,
    mean_vx: float,
    mean_vy: float,
    cam_dx: float,
    cam_dy: float,
    mag_thr: float,
    bg_p85: float,
    bg_p90: float,
) -> Optional[str]:
    """배경 이동 방향과 나란하거나 주변 배경 잔류 흐름도 함께 높은 3D 지형 시차(수풀·절벽·그림자) 후보를 판별합니다."""
    cam_speed = math.hypot(cam_dx, cam_dy)
    if cam_speed < 2.8 or bg_p85 < 1.8:
        return None
    fh, fw = rmag.shape[:2]
    pad = 3
    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
    rx1, ry1 = min(fw, bx + bw + pad), min(fh, by + bh + pad)
    sub_lbl = labels[ry0:ry1, rx0:rx1] == lbl
    sub_valid = valid[ry0:ry1, rx0:rx1] > 0
    ring_mask = sub_valid & (~cv2.dilate(sub_lbl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    ring_p75 = 0.0
    if int(np.count_nonzero(ring_mask)) >= 8:
        ring_vals = rmag[ry0:ry1, rx0:rx1][ring_mask]
        ring_p75 = float(np.percentile(ring_vals, 75))
        if ring_p75 >= flow_mag * 0.62:
            return "ring_parallax"
    vec_mag = math.hypot(mean_vx, mean_vy)
    if vec_mag >= 0.4 and cam_speed >= 3.0 and bg_p85 >= 2.0 and ring_p75 >= max(0.8, flow_mag * 0.30):
        cos_cam = abs(mean_vx * cam_dx + mean_vy * cam_dy) / (vec_mag * cam_speed)
        if cos_cam >= 0.80 and flow_mag < max(mag_thr * 1.45, bg_p90 * 0.95):
            return "collinear_parallax"
    return None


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
    hint_shift: Optional[Tuple[float, float]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """잔여 광학 흐름 + 방향 일관성(Mean Resultant Length)으로 살아 움직이는 몬스터를 검출합니다."""
    drops: Dict[str, int] = {}
    def _drop(key: str) -> None:
        drops[key] = drops.get(key, 0) + 1

    def _finish(boxes: List[Dict[str, Any]], align_meta: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if diagnostics is not None:
            diagnostics.clear()
            if align_meta:
                diagnostics.update(align_meta)
            diagnostics["dropCounts"] = dict(drops)
            diagnostics["candidateCount"] = len(boxes)
            if extra:
                diagnostics.update(extra)
        return boxes

    if prev_bgr is None or curr_bgr is None:
        _drop("missing_frame")
        return _finish([], {"alignOk": False, "alignReason": "missing_frame"})
    if prev_bgr.shape[:2] != curr_bgr.shape[:2]:
        _drop("shape_mismatch")
        return _finish([], {"alignOk": False, "alignReason": "shape_mismatch"})

    orig_h, orig_w = curr_bgr.shape[:2]
    if orig_h < 120 or orig_w < 160:
        _drop("too_small")
        return _finish([], {"alignOk": False, "alignReason": "too_small"})

    fw, fh = int(flow_size[0]), int(flow_size[1])
    prev_small_bgr, prev_gray = _to_small_bgr_and_gray(prev_bgr, fw, fh)
    curr_small_bgr, curr_gray = _to_small_bgr_and_gray(curr_bgr, fw, fh)

    valid = _build_base_valid_mask(fw, fh)
    p_curr = np.zeros((fh, fw), dtype=np.uint8)
    cv2.ellipse(
        p_curr,
        (int(fw * 0.50), int(fh * 0.44)),
        (max(6, int(fw * 0.072)), max(8, int(fh * 0.13))),
        0, 0, 360, 255, -1,
    )
    p_prev = np.zeros((fh, fw), dtype=np.uint8)
    cv2.ellipse(
        p_prev,
        (int(fw * 0.50), int(fh * 0.43)),
        (max(8, int(fw * 0.12)), max(10, int(fh * 0.145))),
        0, 0, 360, 255, -1,
    )
    track_mask = valid.copy()
    track_mask[p_prev > 0] = 0

    hint_dx = float(hint_shift[0]) * (fw / float(orig_w)) if hint_shift is not None else None
    hint_dy = float(hint_shift[1]) * (fh / float(orig_h)) if hint_shift is not None else None
    warp_h, cam_dx, cam_dy, align_meta = _align_prev_for_residual_flow(
        prev_gray, curr_gray, track_mask, fw, fh, hint_dx=hint_dx, hint_dy=hint_dy,
    )
    cam_dx_orig = cam_dx * (orig_w / float(fw))
    cam_dy_orig = cam_dy * (orig_h / float(fh))
    align_meta["camDx"] = round(cam_dx_orig, 2)
    align_meta["camDy"] = round(cam_dy_orig, 2)
    align_meta["camMagPx"] = round(math.hypot(cam_dx_orig, cam_dy_orig), 2)

    max_cam_ratio = 0.092 if boss_active else 0.088
    if math.hypot(cam_dx, cam_dy) > fw * max_cam_ratio:
        align_meta["alignOk"] = False
        align_meta["alignReason"] = "cam_shift_exceeded"
        _drop("cam_shift_exceeded")
        return _finish([], align_meta)
    if not align_meta.get("alignOk", True):
        _drop(str(align_meta.get("alignReason") or "align_bad"))
        return _finish([], align_meta)
    if abs(cam_dx) > 0.05 or abs(cam_dy) > 0.05:
        prev_aligned_gray = cv2.warpPerspective(
            prev_gray, warp_h, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        p_prev_warped = cv2.warpPerspective(
            p_prev, warp_h, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    else:
        prev_aligned_gray = prev_gray
        p_prev_warped = p_prev

    ig_small: Optional[np.ndarray] = None
    if ignore_mask is not None and ignore_mask.shape[:2] == (orig_h, orig_w):
        ig_small = cv2.resize(ignore_mask, (fw, fh), interpolation=cv2.INTER_AREA)
        ig_pad = cv2.dilate(ig_small, np.ones((7, 7), np.uint8), iterations=1)
        cv2.copyTo(prev_aligned_gray, ig_pad, curr_gray)

    curr_diff = cv2.absdiff(curr_gray, prev_aligned_gray)
    valid[p_curr > 0] = 0
    valid[p_prev_warped > 0] = 0
    cam_pad_x = max(5, min(fw // 5, int(math.ceil(abs(cam_dx))) + 2))
    cam_pad_y = min(fh // 5, int(math.ceil(abs(cam_dy))) + 2) if (abs(cam_dx) > 0.05 or abs(cam_dy) > 0.05) else 0
    valid[:, :cam_pad_x] = valid[:, fw - cam_pad_x:] = 0
    if cam_pad_y > 0:
        valid[:cam_pad_y, :] = valid[fh - cam_pad_y:, :] = 0
    changed = cv2.bitwise_and(cv2.compare(curr_diff, 18, cv2.CMP_GE), valid)
    changed_count = cv2.countNonZero(changed)
    max_changed_ratio = 0.42 if boss_active else 0.36
    valid_nz = cv2.countNonZero(valid)
    if changed_count < 8:
        _drop("changed_too_few")
        return _finish([], align_meta, {"changedCount": changed_count})
    if changed_count > valid_nz * max_changed_ratio:
        align_meta["alignOk"] = False
        align_meta["alignReason"] = "excess_changed_ratio"
        _drop("changed_excess")
        return _finish([], align_meta, {"changedCount": changed_count})
    density = cv2.blur(changed, (5, 5))
    if cv2.minMaxLoc(density)[1] < 255 * min_fill_ratio:
        _drop("density_low")
        return _finish([], align_meta)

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
        _drop("no_valid_bg")
        return _finish([], align_meta)

    med_fx = float(np.median(fx[bg_sel]))
    med_fy = float(np.median(fy[bg_sel]))
    total_cam_dx = cam_dx + med_fx
    total_cam_dy = cam_dy + med_fy
    warp_cam_speed = math.hypot(cam_dx, cam_dy)
    res_cam_speed = math.hypot(med_fx, med_fy)

    rfx = fx - med_fx
    rfy = fy - med_fy
    rmag = cv2.magnitude(rfx, rfy)
    bg_rmag_vals = rmag[bg_sel]
    bg_p85 = float(np.percentile(bg_rmag_vals, 85)) if bg_rmag_vals.size else 0.0
    bg_p90 = float(np.percentile(bg_rmag_vals, 90)) if bg_rmag_vals.size else 0.0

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
            fx_prev = cv2.warpPerspective(
                fx_prev, warp_h, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        fx_mask = cv2.bitwise_or(fx_prev, _build_skill_effect_mask_bgr(curr_small_bgr))
        valid[fx_mask > 0] = 0

    parallax_boost = min(2.10, max(0.0, bg_p85 - 1.1) * 0.52) if warp_cam_speed >= 2.5 else 0.0
    if boss_active:
        mag_thr = (
            float(base_mag_threshold)
            + max(0.0, res_cam_speed - 1.5) * 0.45
            + min(1.10, max(0.0, warp_cam_speed - 2.0) * 0.055)
            + parallax_boost
        )
    else:
        mag_thr = (
            float(base_mag_threshold)
            + max(0.0, res_cam_speed - 1.5) * 0.45
            + min(1.30, max(0.0, warp_cam_speed - 2.0) * 0.055)
            + parallax_boost
        )

    motion = ((rmag >= mag_thr) & (valid > 0)).astype(np.uint8) * 255
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(motion, connectivity=8)
    if num_labels <= 1:
        _drop("no_cc")
        return _finish([], align_meta, {"resCamSpeed": round(res_cam_speed, 2), "bgRmagP85": round(bg_p85, 2)})

    small_min_area = 14
    min_area = max(18 if boss_active else 20, int(fw * fh * 0.00045))
    max_area = int(fw * fh * (0.18 if boss_active else 0.035))
    min_bw = max(3, int(fw * 0.011))
    min_bh = max(4, int(fh * 0.022))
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
        if blob_area < small_min_area or blob_area > max_area:
            _drop("area")
            continue

        bx = int(stats_cc[lbl, cv2.CC_STAT_LEFT])
        by = int(stats_cc[lbl, cv2.CC_STAT_TOP])
        bw = int(stats_cc[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_cc[lbl, cv2.CC_STAT_HEIGHT])
        if bw < min_bw or bh < min_bh or bw > max_bw or bh > max_bh:
            _drop("size")
            continue

        aspect = bw / float(max(1, bh))
        if aspect < 0.28 or aspect > 3.0:
            _drop("aspect")
            continue

        fill_ratio = float(blob_area) / float(max(1, bw * bh))
        if fill_ratio < float(min_fill_ratio):
            _drop("fill")
            continue

        if fx_mask is not None:
            fx_roi = fx_mask[by:by + bh, bx:bx + bw]
            if fx_roi.size > 0 and float(np.mean(fx_roi > 0)) >= 0.12:
                _drop("fx_mask")
                continue
        if ig_small is not None:
            ig_roi = ig_small[by:by + bh, bx:bx + bw]
            if ig_roi.size > 0 and float(np.mean(ig_roi > 0)) >= 0.08:
                _drop("ignore_mask")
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
        is_small_distant = blob_area < min_area
        eff_min_coherence = float(min_coherence) * 0.55 if large_blob else (max(float(min_coherence), 0.78) if is_small_distant else float(min_coherence))
        if coherence < eff_min_coherence:
            _drop("coherence")
            continue

        flow_mag = float(np.mean(roi_rmag))
        if is_small_distant and flow_mag < mag_thr * 1.15:
            _drop("small_weak_flow")
            continue

        mean_vx = float(np.mean(roi_rfx))
        mean_vy = float(np.mean(roi_rfy))
        parallax_reason = _is_terrain_parallax_blob(
            rmag, valid, labels, lbl, bx, by, bw, bh, flow_mag, mean_vx, mean_vy,
            total_cam_dx, total_cam_dy, mag_thr, bg_p85, bg_p90,
        )
        if parallax_reason is not None:
            _drop(parallax_reason)
            continue

        roi_diff = curr_diff[by:by + bh, bx:bx + bw]
        body_mask = blob_mask & (roi_diff >= 18)
        min_diff_ratio = 0.055 if (boss_active or blob_area >= large_blob_area) else 0.12
        if np.count_nonzero(body_mask) < max(6, blob_area * min_diff_ratio):
            _drop("body_diff")
            continue
        ys_m, xs_m = np.nonzero(body_mask)
        flow_x = mean_vx * sx
        flow_y = mean_vy * sy
        offset = 0.5 if coherence >= 0.90 else 0.0
        aim_x = round((bx + float(np.mean(xs_m)) + 0.5) * sx + offset * flow_x)
        aim_y = round((by + float(np.mean(ys_m)) + 0.5) * sy + offset * flow_y)
        max_ow = orig_w * (0.24 if boss_active else 0.09)
        max_oh = orig_h * (0.36 if boss_active else 0.18)
        ow = round(min(max_ow, max(orig_w * 0.027, (bw - 8) * sx)))
        oh = round(min(max_oh, max(orig_h * 0.061, (bh - 8) * sy)))
        ox = max(0, min(orig_w - ow, aim_x - ow // 2))
        oy = max(0, min(orig_h - oh, aim_y - oh // 2))

        if not (0 <= aim_x < orig_w and 0 <= aim_y < orig_h):
            _drop("hud_or_bounds")
            continue
        if _is_in_hud_mask(aim_x / float(orig_w), aim_y / float(orig_h)):
            _drop("hud_or_bounds")
            continue
        dist = math.hypot(aim_x - orig_cx, aim_y - orig_cy)
        if dist < orig_player_r:
            _drop("player_radius")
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
    out_boxes = [box for _, box in results]
    return _finish(out_boxes, align_meta, {"resCamSpeed": round(res_cam_speed, 2), "bgRmagP85": round(bg_p85, 2)})


def _merge_motion_boxes(
    primary_boxes: List[Dict[str, Any]],
    extra_boxes: List[Dict[str, Any]],
    orig_w: int,
    orig_h: int,
) -> List[Dict[str, Any]]:
    """단일 프레임(t-1) 및 다중 프레임(t-k) 모션 검출 박스를 중심 거리/IoU로 병합합니다."""
    if not extra_boxes:
        return list(primary_boxes)
    merged: List[Dict[str, Any]] = [dict(b) for b in primary_boxes]
    merge_rx = max(24.0, orig_w * 0.042)
    merge_ry = max(32.0, orig_h * 0.085)
    for cand in extra_boxes:
        cx = float(cand.get("aimX", cand.get("x", 0) + cand.get("w", 0) * 0.5))
        cy = float(cand.get("aimY", cand.get("y", 0) + cand.get("h", 0) * 0.5))
        dup = False
        for ex in merged:
            ex_cx = float(ex.get("aimX", ex.get("x", 0) + ex.get("w", 0) * 0.5))
            ex_cy = float(ex.get("aimY", ex.get("y", 0) + ex.get("h", 0) * 0.5))
            if abs(cx - ex_cx) <= merge_rx and abs(cy - ex_cy) <= merge_ry:
                dup = True
                break
            ix0 = max(int(cand["x"]), int(ex["x"]))
            iy0 = max(int(cand["y"]), int(ex["y"]))
            ix1 = min(int(cand["x"]) + int(cand["w"]), int(ex["x"]) + int(ex["w"]))
            iy1 = min(int(cand["y"]) + int(cand["h"]), int(ex["y"]) + int(ex["h"]))
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                min_a = float(max(1, min(int(cand["w"]) * int(cand["h"]), int(ex["w"]) * int(ex["h"]))))
                if inter / min_a >= 0.35:
                    dup = True
                    break
        if not dup:
            merged.append(dict(cand))
    ocx, ocy = orig_w * 0.50, orig_h * 0.47
    merged.sort(key=lambda b: math.hypot(float(b["aimX"]) - ocx, float(b["aimY"]) - ocy))
    return merged


class MultiFrameMotionDetector:
    """여러 프레임 누적 차이(t-1 + t-3 + t-5)와 중간 프레임 방향 일관성으로 저속·미동 몬스터를 검출합니다."""

    def __init__(
        self,
        max_history: int = 7,
        lags: Tuple[int, ...] = (3, 5),
        flow_size: Tuple[int, int] = (FLOW_WIDTH, FLOW_HEIGHT),
    ) -> None:
        self.max_history = max(4, int(max_history))
        self.lags = tuple(sorted({int(k) for k in lags if int(k) >= 2}))
        self.flow_size = (int(flow_size[0]), int(flow_size[1]))
        self._history: Deque[Dict[str, Any]] = deque(maxlen=self.max_history)
        self._last_orig_shape: Optional[Tuple[int, int]] = None
        self.last_diagnostics: Dict[str, Any] = {}

    def reset(self) -> None:
        self._history.clear()
        self._last_orig_shape = None
        self.last_diagnostics = {}

    @property
    def history_len(self) -> int:
        return len(self._history)

    def _detect_lag_candidates(
        self,
        curr_small_bgr: Optional[np.ndarray],
        curr_gray: np.ndarray,
        orig_w: int,
        orig_h: int,
        lag: int,
        ignore_mask: Optional[np.ndarray],
        boss_active: bool,
    ) -> List[Dict[str, Any]]:
        if len(self._history) <= lag:
            return []
        fw, fh = self.flow_size
        hist_list = list(self._history)
        curr_idx = len(hist_list) - 1
        ref_idx = curr_idx - lag
        mid_idx = curr_idx - max(1, lag // 2)
        ref_entry = hist_list[ref_idx]
        mid_entry = hist_list[mid_idx]

        # ref -> curr 누적 호모그래피 및 누적 카메라 이동량 계산
        H_cum = np.eye(3, dtype=np.float64)
        cum_dx = 0.0
        cum_dy = 0.0
        max_step_cam = fw * (0.095 if boss_active else 0.088)
        for step_i in range(ref_idx + 1, curr_idx + 1):
            st = hist_list[step_i]
            if not st.get("align_ok", True):
                return []
            if math.hypot(float(st["cam_dx"]), float(st["cam_dy"])) > max_step_cam:
                return []
            H_cum = st["step_H"].astype(np.float64) @ H_cum
            cum_dx += float(st["cam_dx"])
            cum_dy += float(st["cam_dy"])

        max_cum_ratio = (0.30 if lag <= 3 else 0.34) if boss_active else (0.26 if lag <= 3 else 0.30)
        if math.hypot(cum_dx, cum_dy) > fw * max_cum_ratio:
            return []

        H_mid = np.eye(3, dtype=np.float64)
        for step_i in range(mid_idx + 1, curr_idx + 1):
            H_mid = hist_list[step_i]["step_H"].astype(np.float64) @ H_mid

        valid_base = _build_base_valid_mask(fw, fh)
        p_curr = np.zeros((fh, fw), dtype=np.uint8)
        cv2.ellipse(
            p_curr,
            (int(fw * 0.50), int(fh * 0.44)),
            (max(6, int(fw * 0.075)), max(8, int(fh * 0.135))),
            0, 0, 360, 255, -1,
        )
        p_ref = np.zeros((fh, fw), dtype=np.uint8)
        cv2.ellipse(
            p_ref,
            (int(fw * 0.50), int(fh * 0.43)),
            (max(8, int(fw * 0.125)), max(10, int(fh * 0.15))),
            0, 0, 360, 255, -1,
        )

        ones_mask = np.full((fh, fw), 255, dtype=np.uint8)
        H_cum32 = H_cum.astype(np.float32)
        ref_pre_gray = cv2.warpPerspective(
            ref_entry["gray"], H_cum32, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        overlap_ref = cv2.warpPerspective(
            ones_mask, H_cum32, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        p_ref_pre = cv2.warpPerspective(
            p_ref, H_cum32, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        # 누적 드리프트 제거를 위한 2차 정밀 재정렬
        fine_track = cv2.bitwise_and(valid_base, overlap_ref)
        fine_track[p_curr > 0] = 0
        fine_track[p_ref_pre > 0] = 0
        if cv2.countNonZero(fine_track) < 320:
            return []
        H_fine, fine_dx, fine_dy, fine_meta = _align_prev_for_residual_flow(ref_pre_gray, curr_gray, fine_track, fw, fh)
        if not fine_meta.get("alignOk", True) or math.hypot(fine_dx, fine_dy) > fw * 0.06:
            return []
        H_total = (H_fine.astype(np.float64) @ H_cum).astype(np.float32)
        total_dx = cum_dx + fine_dx
        total_dy = cum_dy + fine_dy

        ref_aligned_gray = cv2.warpPerspective(
            ref_entry["gray"], H_total, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        overlap_total = cv2.warpPerspective(
            ones_mask, H_total, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        overlap_total = cv2.erode(overlap_total, np.ones((7, 7), np.uint8), iterations=1)
        p_ref_warped = cv2.warpPerspective(
            p_ref, H_total, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        # 중간 프레임(mid -> curr) 정렬 (깜박임·단발 흔들림 오탐 차단용)
        H_mid32 = H_mid.astype(np.float32)
        mid_pre_gray = cv2.warpPerspective(
            mid_entry["gray"], H_mid32, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        H_mid_fine, mid_fdx, mid_fdy, mid_meta = _align_prev_for_residual_flow(mid_pre_gray, curr_gray, fine_track, fw, fh)
        if mid_meta.get("alignOk", True) and math.hypot(mid_fdx, mid_fdy) <= fw * 0.06:
            H_mid_total = (H_mid_fine.astype(np.float64) @ H_mid).astype(np.float32)
        else:
            H_mid_total = H_mid32
        mid_aligned_gray = cv2.warpPerspective(
            mid_entry["gray"], H_mid_total, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        p_mid_warped = cv2.warpPerspective(
            p_ref, H_mid_total, (fw, fh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        valid = cv2.bitwise_and(valid_base, overlap_total)
        valid[p_curr > 0] = 0
        valid[p_ref_warped > 0] = 0
        valid[p_mid_warped > 0] = 0

        ig_small: Optional[np.ndarray] = None
        ig_pad: Optional[np.ndarray] = None
        if ignore_mask is not None and ignore_mask.shape[:2] == (orig_h, orig_w):
            ig_small = cv2.resize(ignore_mask, (fw, fh), interpolation=cv2.INTER_AREA)
            ig_pad = cv2.dilate(ig_small, np.ones((7, 7), np.uint8), iterations=1)
            cv2.copyTo(ref_aligned_gray, ig_pad, curr_gray)
            cv2.copyTo(mid_aligned_gray, ig_pad, curr_gray)
            valid[ig_pad > 0] = 0

        pad_x = max(6, min(fw // 4, int(math.ceil(abs(total_dx))) + 4))
        pad_y = max(4, min(fh // 4, int(math.ceil(abs(total_dy))) + 4)) if (abs(total_dx) > 0.05 or abs(total_dy) > 0.05) else 4
        valid[:, :pad_x] = 0
        valid[:, fw - pad_x:] = 0
        valid[:pad_y, :] = 0
        valid[fh - pad_y:, :] = 0

        valid_nz = cv2.countNonZero(valid)
        if valid_nz < 400:
            return []

        fx_mask: Optional[np.ndarray] = None
        if curr_small_bgr is not None and ref_entry["bgr"] is not None:
            fx_ref = cv2.warpPerspective(
                _build_skill_effect_mask_bgr(ref_entry["bgr"]),
                H_total,
                (fw, fh),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            fx_mask = cv2.bitwise_or(fx_ref, _build_skill_effect_mask_bgr(curr_small_bgr))
            if mid_entry["bgr"] is not None:
                fx_mid = cv2.warpPerspective(
                    _build_skill_effect_mask_bgr(mid_entry["bgr"]),
                    H_mid_total,
                    (fw, fh),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                fx_mask = cv2.bitwise_or(fx_mask, fx_mid)
            valid[fx_mask > 0] = 0

        curr_diff = cv2.absdiff(curr_gray, ref_aligned_gray)
        mid_diff = cv2.absdiff(curr_gray, mid_aligned_gray)
        ref_mid_diff = cv2.absdiff(mid_aligned_gray, ref_aligned_gray)
        # 최근 1프레임(t-1 -> t)에 완전히 정지/사라진 잔상(과거에만 움직였고 현재는 멈춘 경우)은 제외하여
        # boss_hold 및 사망 직후 잔상 오탐을 방지하고, 현재도 실제로 미세하게 움직이는 저속 몬스터만 검출
        prev1_entry = hist_list[curr_idx - 1]
        st1 = hist_list[curr_idx]
        if abs(float(st1["cam_dx"])) > 0.05 or abs(float(st1["cam_dy"])) > 0.05:
            prev1_aligned = cv2.warpPerspective(
                prev1_entry["gray"], st1["step_H"], (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            prev1_aligned = prev1_entry["gray"]
        recent1_diff = cv2.absdiff(curr_gray, prev1_aligned)
        changed = cv2.bitwise_and(cv2.compare(curr_diff, 15, cv2.CMP_GE), valid)
        changed_count = cv2.countNonZero(changed)
        max_changed_ratio = 0.34 if boss_active else 0.28
        if changed_count < 8 or changed_count > valid_nz * max_changed_ratio:
            return []

        flow = cv2.calcOpticalFlowFarneback(
            curr_gray,
            ref_aligned_gray,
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
        res_cam_speed = math.hypot(med_fx, med_fy)
        if res_cam_speed > 2.4:
            return []

        rfx = fx - med_fx
        rfy = fy - med_fy
        rmag = cv2.magnitude(rfx, rfy)
        bg_rmag_vals = rmag[bg_sel]
        bg_p85 = float(np.percentile(bg_rmag_vals, 85)) if bg_rmag_vals.size else 0.0
        bg_p90 = float(np.percentile(bg_rmag_vals, 90)) if bg_rmag_vals.size else 0.0

        # 중간 프레임 광학 흐름으로 다중 프레임 일관 진행 여부 검증
        flow_mid = cv2.calcOpticalFlowFarneback(
            curr_gray,
            mid_aligned_gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=9,
            iterations=1,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        mfx = -flow_mid[..., 0]
        mfy = -flow_mid[..., 1]
        med_mfx = float(np.median(mfx[bg_sel]))
        med_mfy = float(np.median(mfy[bg_sel]))
        rmfx = mfx - med_mfx
        rmfy = mfy - med_mfy
        rmmag = cv2.magnitude(rmfx, rmfy)

        # 직전 1프레임(t-1 -> t) 미세 흐름 검증: 과거에만 움직이다가 현재 프레임에 사라지거나 정지한 잔상(occlusion/vanish) 차단
        flow_r1 = cv2.calcOpticalFlowFarneback(
            curr_gray,
            prev1_aligned,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=9,
            iterations=1,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        r1fx = -flow_r1[..., 0]
        r1fy = -flow_r1[..., 1]
        med_r1x = float(np.median(r1fx[bg_sel]))
        med_r1y = float(np.median(r1fy[bg_sel]))
        rr1x = r1fx - med_r1x
        rr1y = r1fy - med_r1y
        rr1mag = cv2.magnitude(rr1x, rr1y)

        warp_cam_speed = math.hypot(total_dx, total_dy)
        # lag 프레임 누적 기준: 프레임당 0.45~1.3px 저속 이동(3~5프레임 누적 1.45~4.8px)만 담당하고,
        # 이미 t-1 단일 프레임 검출기가 처리하는 고속 이동(> 5.2px) 및 대형 오브젝트 소멸/가림 잔상은 제외
        base_lag_thr = 1.42 if lag <= 3 else 1.58
        parallax_boost = min(1.60, max(0.0, bg_p85 - 1.1) * 0.45) if warp_cam_speed >= 2.5 else 0.0
        if warp_cam_speed >= 2.0:
            base_lag_thr += min(1.25, (warp_cam_speed - 2.0) * 0.065) + max(0.0, res_cam_speed - 0.6) * 0.50 + parallax_boost
        else:
            base_lag_thr += max(0.0, res_cam_speed - 0.5) * 0.45
        max_slow_Step_mag = 1.55  # 직전 1프레임 이동량이 이미 1.55px 이상이면 t-1 검출 영역이므로 다중프레임 보조 제외

        motion = ((rmag >= base_lag_thr) & (valid > 0)).astype(np.uint8) * 255
        motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(motion, connectivity=8)
        if num_labels <= 1:
            return []

        small_min_area = 12
        min_area = max(16 if boss_active else 18, int(fw * fh * 0.00042))
        max_area = int(fw * fh * (0.16 if boss_active else 0.032))
        min_bw = max(3, int(fw * 0.011))
        min_bh = max(4, int(fh * 0.022))
        max_bw = int(fw * (0.34 if boss_active else 0.16))
        max_bh = int(fh * (0.45 if boss_active else 0.23))
        min_coherence = 0.72 if warp_cam_speed >= 2.0 else 0.68
        min_fill_ratio = 0.40

        sx = orig_w / float(fw)
        sy = orig_h / float(fh)
        orig_cx = orig_w * 0.50
        orig_cy = orig_h * 0.47
        orig_player_r = min(orig_w, orig_h) * 0.078

        out: List[Tuple[float, Dict[str, Any]]] = []
        for lbl in range(1, num_labels):
            blob_area = int(stats_cc[lbl, cv2.CC_STAT_AREA])
            if blob_area < small_min_area or blob_area > max_area:
                continue
            bx = int(stats_cc[lbl, cv2.CC_STAT_LEFT])
            by = int(stats_cc[lbl, cv2.CC_STAT_TOP])
            bw = int(stats_cc[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats_cc[lbl, cv2.CC_STAT_HEIGHT])
            if bw < min_bw or bh < min_bh or bw > max_bw or bh > max_bh:
                continue
            aspect = bw / float(max(1, bh))
            if aspect < 0.30 or aspect > 2.8:
                continue
            if float(blob_area) / float(max(1, bw * bh)) < min_fill_ratio:
                continue
            if fx_mask is not None:
                fx_roi = fx_mask[by:by + bh, bx:bx + bw]
                if fx_roi.size > 0 and float(np.mean(fx_roi > 0)) >= 0.10:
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
            coherence = math.hypot(float(np.mean(roi_rfx / safe_mag)), float(np.mean(roi_rfy / safe_mag)))
            eff_min_coh = max(min_coherence, 0.78) if blob_area < min_area else min_coherence
            if coherence < eff_min_coh:
                continue

            # 전반부(ref->mid), 후반부(mid->curr), 그리고 직전 스텝(t-1->t 미세 차분 >= 7) 모두 실제 진행 중이어야 함
            roi_diff = curr_diff[by:by + bh, bx:bx + bw]
            roi_mid_diff = mid_diff[by:by + bh, bx:bx + bw]
            roi_first_diff = ref_mid_diff[by:by + bh, bx:bx + bw]
            roi_recent1 = recent1_diff[by:by + bh, bx:bx + bw]
            body_mask = blob_mask & (roi_diff >= 15)
            if np.count_nonzero(body_mask) < max(6, int(blob_area * 0.16)):
                continue
            if (
                np.count_nonzero(blob_mask & (roi_mid_diff >= 10)) < max(4, int(blob_area * 0.10))
                or np.count_nonzero(blob_mask & (roi_first_diff >= 10)) < max(4, int(blob_area * 0.10))
                or np.count_nonzero(blob_mask & (roi_recent1 >= 7)) < max(3, int(blob_area * 0.08))
            ):
                continue

            mean_vx = float(np.mean(roi_rfx))
            mean_vy = float(np.mean(roi_rfy))
            if _is_terrain_parallax_blob(
                rmag, valid, labels, lbl, bx, by, bw, bh, float(np.mean(roi_rmag)),
                mean_vx, mean_vy, total_dx, total_dy, base_lag_thr, bg_p85, bg_p90,
            ) is not None:
                continue
            mid_vx = float(np.mean(rmfx[by:by + bh, bx:bx + bw][blob_mask]))
            mid_vy = float(np.mean(rmfy[by:by + bh, bx:bx + bw][blob_mask]))
            mid_mag = float(np.mean(rmmag[by:by + bh, bx:bx + bw][blob_mask]))
            r1_vx = float(np.mean(rr1x[by:by + bh, bx:bx + bw][blob_mask]))
            r1_vy = float(np.mean(rr1y[by:by + bh, bx:bx + bw][blob_mask]))
            r1_mag = float(np.mean(rr1mag[by:by + bh, bx:bx + bw][blob_mask]))
            r1_max = float(np.max(rr1mag[by:by + bh, bx:bx + bw][blob_mask]))
            tot_vec_mag = math.hypot(mean_vx, mean_vy)
            mid_vec_mag = math.hypot(mid_vx, mid_vy)
            r1_vec_mag = math.hypot(r1_vx, r1_vy)
            if mid_mag < 0.35 or tot_vec_mag < 1.0 or r1_mag < 0.18 or r1_vec_mag < 0.12:
                continue
            # 1프레임 이동량이 이미 크거나(t-1 대상), 직전 1프레임에 급격한 소멸/가림 변위(r1_max > 2.4 또는 고밀도 차분)가 발생한 잔상 차단
            if (
                r1_mag > max_slow_Step_mag
                or r1_max > 2.45
                or float(np.mean(roi_rmag)) > 4.6
                or r1_mag > float(np.mean(roi_rmag)) * 0.65
                or np.count_nonzero(blob_mask & (roi_recent1 >= 26)) > int(blob_area * 0.55)
            ):
                continue
            if mid_vec_mag >= 0.25 and (mean_vx * mid_vx + mean_vy * mid_vy) < 0.25 * tot_vec_mag * mid_vec_mag:
                continue
            if (mean_vx * r1_vx + mean_vy * r1_vy) < 0.25 * tot_vec_mag * r1_vec_mag:
                continue

            # 배경 Tab 반투명 파란 지도 선 오탐 방어
            if curr_small_bgr is not None:
                patch_bgr = curr_small_bgr[by:by + bh, bx:bx + bw]
                blue_line_ratio = float(
                    np.mean(
                        (patch_bgr[..., 0].astype(np.int16) - patch_bgr[..., 2].astype(np.int16) >= 22)
                        & (patch_bgr[..., 0] >= 115)
                    )
                )
                if blue_line_ratio >= 0.35:
                    continue

            ys_m, xs_m = np.nonzero(body_mask)
            # 프레임당 속도 스케일로 환산해 트래커(MonsterTracker) 속도 정합성 유지, flowMag는 검출 강도 보존
            per_frame_fx = (mean_vx / float(lag)) * sx
            per_frame_fy = (mean_vy / float(lag)) * sy
            flow_mag = max(1.62, float(np.mean(roi_rmag)))
            aim_x = round((bx + float(np.mean(xs_m)) + 0.5) * sx)
            aim_y = round((by + float(np.mean(ys_m)) + 0.5) * sy)
            if not (0 <= aim_x < orig_w and 0 <= aim_y < orig_h):
                continue
            if _is_in_hud_mask(aim_x / float(orig_w), aim_y / float(orig_h)):
                continue
            dist = math.hypot(aim_x - orig_cx, aim_y - orig_cy)
            if dist < orig_player_r:
                continue

            max_ow = orig_w * (0.24 if boss_active else 0.09)
            max_oh = orig_h * (0.36 if boss_active else 0.18)
            ow = round(min(max_ow, max(orig_w * 0.027, (bw - 6) * sx)))
            oh = round(min(max_oh, max(orig_h * 0.061, (bh - 6) * sy)))
            ox = max(0, min(orig_w - ow, aim_x - ow // 2))
            oy = max(0, min(orig_h - oh, aim_y - oh // 2))
            out.append((dist, {
                "x": ox,
                "y": oy,
                "w": ow,
                "h": oh,
                "aimX": aim_x,
                "aimY": aim_y,
                "kind": "motion",
                "flowMag": round(flow_mag, 3),
                "flowX": round(per_frame_fx, 3),
                "flowY": round(per_frame_fy, 3),
                "coherence": round(coherence, 3),
                "blobArea": blob_area,
                "multiFrameLag": int(lag),
            }))

        out.sort(key=lambda item: item[0])
        return [box for _, box in out]

    def update_and_detect(
        self,
        curr_bgr: Optional[np.ndarray],
        *,
        prev_bgr: Optional[np.ndarray] = None,
        ignore_mask: Optional[np.ndarray] = None,
        boss_active: bool = False,
        primary_boxes: Optional[List[Dict[str, Any]]] = None,
        base_mag_threshold: float = DEFAULT_BASE_MAG_THRESHOLD,
        min_coherence: float = DEFAULT_MIN_COHERENCE,
        hint_shift: Optional[Tuple[float, float]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """현재 프레임을 히스토리 버퍼에 누적하고 t-1 및 다중 프레임(t-3, t-5) 저속 몬스터 검출 결과를 병합 반환합니다."""
        if curr_bgr is None:
            return list(primary_boxes or ())
        orig_h, orig_w = curr_bgr.shape[:2]
        if orig_h < 120 or orig_w < 160:
            return list(primary_boxes or ())
        if self._last_orig_shape != (orig_h, orig_w):
            self.reset()
            self._last_orig_shape = (orig_h, orig_w)

        fw, fh = self.flow_size
        valid_track = _build_base_valid_mask(fw, fh)
        p_prev = np.zeros((fh, fw), dtype=np.uint8)
        cv2.ellipse(
            p_prev,
            (int(fw * 0.50), int(fh * 0.43)),
            (max(8, int(fw * 0.12)), max(10, int(fh * 0.145))),
            0, 0, 360, 255, -1,
        )
        valid_track[p_prev > 0] = 0

        # 버퍼가 비어 있는데 직전 프레임(prev_bgr)이 주어졌다면 시드로 먼저 등록
        if not self._history and prev_bgr is not None and prev_bgr.shape[:2] == (orig_h, orig_w):
            p_small_bgr, p_gray = _to_small_bgr_and_gray(prev_bgr, fw, fh)
            self._history.append({
                "bgr": p_small_bgr,
                "gray": p_gray,
                "step_H": np.eye(3, dtype=np.float32),
                "cam_dx": 0.0,
                "cam_dy": 0.0,
                "align_ok": True,
            })

        hint_dx = float(hint_shift[0]) * (fw / float(orig_w)) if hint_shift is not None else None
        hint_dy = float(hint_shift[1]) * (fh / float(orig_h)) if hint_shift is not None else None
        step_align_meta: Dict[str, Any] = {"alignOk": True, "alignReason": "seed"}
        curr_small_bgr, curr_gray = _to_small_bgr_and_gray(curr_bgr, fw, fh)
        if self._history:
            last_gray = self._history[-1]["gray"]
            # 동일 프레임 중복 호출 방지
            if np.array_equal(last_gray, curr_gray):
                step_H = np.eye(3, dtype=np.float32)
                cam_dx, cam_dy = 0.0, 0.0
                step_align_meta = {"alignOk": True, "alignReason": "duplicate_frame"}
            else:
                step_H, cam_dx, cam_dy, step_align_meta = _align_prev_for_residual_flow(
                    last_gray, curr_gray, valid_track, fw, fh, hint_dx=hint_dx, hint_dy=hint_dy,
                )
                if math.hypot(cam_dx, cam_dy) > fw * 0.25:
                    self._history.clear()
                    step_H = np.eye(3, dtype=np.float32)
                    cam_dx, cam_dy = 0.0, 0.0
                    step_align_meta = {"alignOk": False, "alignReason": "scene_jump_reset"}
                self._history.append({
                    "bgr": curr_small_bgr,
                    "gray": curr_gray,
                    "step_H": step_H,
                    "cam_dx": cam_dx,
                    "cam_dy": cam_dy,
                    "align_ok": bool(step_align_meta.get("alignOk", True)),
                })
        else:
            self._history.append({
                "bgr": curr_small_bgr,
                "gray": curr_gray,
                "step_H": np.eye(3, dtype=np.float32),
                "cam_dx": 0.0,
                "cam_dy": 0.0,
                "align_ok": True,
            })

        single_diag: Dict[str, Any] = {}
        if primary_boxes is not None:
            merged = [dict(b) for b in primary_boxes]
        elif prev_bgr is not None:
            merged = detect_monsters_residual_flow_bgr(
                prev_bgr,
                curr_bgr,
                ignore_mask=ignore_mask,
                flow_size=self.flow_size,
                base_mag_threshold=base_mag_threshold,
                min_coherence=min_coherence,
                boss_active=boss_active,
                hint_shift=hint_shift,
                diagnostics=single_diag,
            )
        else:
            merged = []

        single_count = len(merged)
        multi_extra_count = 0
        for lag in self.lags:
            if len(self._history) <= lag:
                continue
            extra = self._detect_lag_candidates(
                curr_small_bgr,
                curr_gray,
                orig_w,
                orig_h,
                lag,
                ignore_mask,
                boss_active,
            )
            if extra:
                multi_extra_count += len(extra)
                merged = _merge_motion_boxes(merged, extra, orig_w, orig_h)

        summary_diag = dict(single_diag if single_diag else step_align_meta)
        summary_diag["historyLen"] = len(self._history)
        summary_diag["singleCount"] = single_count
        summary_diag["multiExtraCount"] = multi_extra_count
        summary_diag["mergedCount"] = len(merged)
        self.last_diagnostics = summary_diag
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(summary_diag)
        return merged


def _is_bar_blocked_by_hud(bar_nx: float, bar_ny: float, bw: int, bh: int, w: int, h: int) -> bool:
    """체력바 자체 위치가 실제 HUD 영역인지 판정 (상단 보스바 아래 북쪽 플레이필드 0.080<ny<=0.14 풀폭 월드 바 허용)."""
    if bar_ny > 0.785 or bar_ny < 0.035:
        return True
    if 0.28 <= bar_nx <= 0.72 and bar_ny <= 0.14:
        # 실제 상단 보스/희귀 HUD 체력바(ny ~ 0.048..0.077), 우하단 원형 상태이상 아이콘(14x9),
        # 및 짧은 tiny 조각(bw < 0.022*w)은 차단하고 북쪽 플레이필드의 얇고 선명한 월드 바(bw>=0.022*w, bh>=3)만 허용
        if bar_ny <= 0.079:
            return True
        max_world_bh = max(6, int(round(h * 0.011)))
        if bh < 3 or bh > max_world_bh or bw < max(int(round(w * 0.022)), int(math.ceil(bh * 3.5))):
            return True
        return False
    if bar_nx < 0.22 and bar_ny > 0.71:
        return True
    if bar_nx > 0.82 and bar_ny > 0.71:
        return True
    if bar_nx < 0.12 and bar_ny < 0.14:
        return True
    if bar_nx < 0.045 and 0.12 <= bar_ny <= 0.50:
        return True
    if bar_nx > 0.85 and bar_ny < 0.30:
        return True
    return False


def low_bar_mask(short, rg, green, w):
    track = ((rg >= 4) & (rg <= 28) &
             (green >= 10) & (green <= 44)).astype(np.float32)

    score = cv2.boxFilter(
        track,
        cv2.CV_32F,
        (max(5, round(w * .0315) - 4), 1),
        anchor=(0, 0),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )

    valid = score >= .84
    mask = np.zeros_like(short, dtype=np.uint8)
    mask[:, :-1] = valid[:, 1:]
    mask[:, :-2] |= valid[:, 2:]
    mask *= 255

    return short & mask


def layered_shield_mask(blue, green, r, w):
    h, width = green.shape
    mask = np.zeros((h, width), dtype=np.uint8)
    if h < 6 or width == 0:
        return mask

    g = green
    rg = cv2.subtract(r, green)
    bright = cv2.inRange(g,108,255) & cv2.inRange(rg,12,68) & cv2.inRange(cv2.absdiff(blue,g),0,26)
    pink = cv2.inRange(g,68,145) & cv2.inRange(rg,16,80)
    dark = cv2.inRange(g, 0, 55)

    candidates = np.zeros_like(mask)
    candidates[2:-3] = (
        bright[2:-3]
        & pink[3:-2]
        & pink[4:-1]
        & dark[:-5]
        & dark[5:]
    )

    min_width = max(1, int(np.ceil(0.024 * w)))
    max_width = int(np.floor(0.034 * w))
    if max_width < min_width or width < min_width:
        return mask

    closed = cv2.morphologyEx(
        candidates,
        cv2.MORPH_CLOSE,
        np.ones((1, 5), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
    )
    opened = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        np.ones((1, min_width | 1), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
    )

    for contour in cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,bw,bh = cv2.boundingRect(contour)
        if bh != 1 or not min_width <= bw <= max_width:
            continue
        peak = g[y,x:x+bw]
        if (peak.std() < 18 and np.median(peak) >= np.median(g[y+1,x:x+bw]) + 15
                and rg[y+2,x:x+bw].mean() >= 20):
            mask[y:y+3,x:x+bw] = 255
    return mask


def full_shield_mask(blue, green, r, w):
    h, width = blue.shape
    mask = np.zeros_like(blue, dtype=np.uint8)
    min_w = max(3, int(np.ceil(w * 0.023)))
    max_w = int(w * 0.034)
    if max_w < min_w or h < 4:
        return mask

    cyan = cv2.inRange(blue, 87, 255)
    cyan &= cv2.inRange(green, 82, 255)
    cyan &= cv2.inRange(cv2.subtract(blue, r), 5, 255)
    cyan &= cv2.inRange(cv2.subtract(green, r), 2, 255)
    cyan &= cv2.inRange(cv2.absdiff(blue, green), 0, 36)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_w, 2))
    opened = cv2.morphologyEx(
        cyan, cv2.MORPH_OPEN, kernel,
        anchor=((min_w - 1) // 2, 0),
        borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    dx = int(min_w % 2 == 0)
    contours, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        x += dx
        y += 1
        if not (min_w <= cw <= max_w and 2 <= ch <= 4):
            continue

        x2, y2 = x + cw, y + ch
        if x < 1 or y < 1 or x2 >= width or y2 >= h:
            continue

        stripe = cyan[y:y2, x:x2]
        counts = np.count_nonzero(stripe, axis=1)
        if counts.min() < cw * 0.90:
            continue
        if np.max(np.count_nonzero(stripe[:-1] & stripe[1:], axis=1)) < cw * 0.96:
            continue

        left, right = max(0, x - 2), min(width, x2 + 2)
        top, bottom = max(0, y - 2), min(h, y2 + 2)
        roi = np.s_[top:bottom, left:right]
        lum = cv2.addWeighted(green[roi], 0.65, blue[roi], 0.35, 0)
        a, b = y - top, x - left
        c, d = a + ch, b + cw
        core = lum[a:c, b:d]
        bright = float(core.mean())
        if bright < 94 or core.std() > 30:
            continue

        dark = min(105, bright - 35)
        upper = lum[:a, b:d]
        lower = lum[c:, b:d]
        if np.max(np.count_nonzero(upper <= dark, axis=1)) < cw * 0.90:
            continue
        if np.max(np.count_nonzero(lower <= dark, axis=1)) < cw * 0.90:
            continue

        if not np.any(np.all(lum[a:c, :b] <= dark, axis=0)):
            continue
        if not np.any(np.all(lum[a:c, d:] <= dark, axis=0)):
            continue

        mask[y:y2, x:x2] = 255

    return mask


def distinct_bar_row(existing, x, y, bw, bh):
    top = existing.get('barTop')
    left = existing.get('barLeft')
    if top is None or left is None:
        return False
    width = existing.get('barPixels', bw)
    return (
        abs(top - y) >= max(6, bh + 2)
        and left < x + bw
        and x < left + width
    )


def detect_monster_hp_bars_bgr(
    img_bgr: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    *,
    hsv: Optional[np.ndarray] = None,
    has_boss_bar: bool = False,
    special: Optional[Tuple[str, int]] = None,
    body_extent_fn: Optional[Callable[[np.ndarray, int, int, int, int], int]] = None,
) -> Tuple[List[Tuple[int, int, float, bool]], List[Dict[str, Any]]]:
    """플레이필드 몬스터 체력게이지(일반/마법/희귀/보호막/반피/탭지도 중첩/하단·상단 필드) 정밀 검출."""
    if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3:
        return [], []
    h, w = img_bgr.shape[:2]
    if h < 100 or w < 140:
        return [], []
    if hsv is None:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 하단 스킬바 위쪽 플레이필드(0.73*h ~ 0.76*h, 576p 기준 ~438px) 남쪽 근접 몬스터 체력바 누락 해결
    # (스킬바/경험치바 상단 y>=424 부근 tiny 슬라이버 오탐 차단을 위해 tiny 모드는 기존 0.73*h 적용)
    field_bottom = min(h, int(h * 0.765))
    tiny_field_bottom = min(field_bottom, int(h * 0.73))
    field = hsv[:field_bottom]
    blue, green, r = [cv2.extractChannel(img_bgr[:field_bottom], i) for i in range(3)]
    rg = cv2.subtract(r, green)
    rb = cv2.subtract(r, blue)

    # 기본 적색 마스크 (몬스터 본체 붉은 윤곽선과 체력바가 세로로 붙지 않도록 기존 선명한 HSV 기준 유지)
    red_strict = cv2.bitwise_or(
        cv2.inRange(field, (0, 100, 32), (11, 255, 255)),
        cv2.inRange(field, (166, 100, 32), (180, 255, 255)),
    )
    cv2.bitwise_and(red_strict, cv2.inRange(rg, 24, 255), red_strict)

    # 중앙 Tab 반투명 파란 지도 선이 빨간 체력바를 가로지르는 픽셀만 국소 복원:
    # 실제로 파란 지도 선(B >= G + 6, B >= 80)과 적색 바 코어(R-G >= 24, R >= 84)가 겹치면서
    # 좌우 인접 픽셀에 원래 적색 체력바(red_strict)가 존재할 때만 브릿지 픽셀로 채택!
    near_strict_red = cv2.dilate(red_strict, np.ones((1, 7), np.uint8))
    tab_blended_red = (
        cv2.inRange(rg, 24, 255)
        & cv2.inRange(r, 84, 255)
        & cv2.inRange(blue, 75, 255)
        & cv2.inRange(cv2.subtract(blue, green), 4, 48)
        & near_strict_red
    )
    red_bridged = cv2.bitwise_or(red_strict, tab_blended_red)

    orange = cv2.inRange(field, (11, 165, 130), (26, 255, 255))
    cv2.bitwise_and(orange, cv2.inRange(cv2.subtract(green, blue), 35, 255), orange)

    short = cv2.bitwise_and(red_strict, cv2.inRange(rg, 31, 255))
    pale = cv2.inRange(rg, 28, 64) & cv2.inRange(green, 74, 158) & cv2.inRange(cv2.absdiff(blue, green), 0, 18)
    # 에너지 쉴드(ES) 하늘색/청백색 밝은 바 우측 + 좌측 적색 체력 코어 복합 바 마스크
    es_red_tip = cv2.inRange(rg, 26, 255) & cv2.inRange(r, 95, 255)

    paired: List[Tuple[Tuple[int, int, float, bool], Dict[str, Any]]] = []
    max_bar_w = w * 0.085  # 넓은 마법/희귀 월드 체력바 허용 (상단 보스바 ~0.22w+는 제외)
    max_bar_h = max(7, int(round(h * 0.015)))

    mask_specs = (
        (red_strict, max(5, int(w * 0.008)), "red_strict"),
        (red_bridged, max(5, int(w * 0.008)), "red_bridged"),
        (orange, max(12, int(w * 0.021)), "orange"),
        (short, max(3, round(w * 0.003)), "tiny"),
        (low_bar_mask(short, rg, green, w), 1, "sliver"),
        (full_shield_mask(blue, green, r, w) | layered_shield_mask(blue, green, r, w), max(8, int(w * .023)), "full_es"),
        (pale, max(15, round(w * 0.022)), "shielded"),
        (es_red_tip, max(4, round(w * 0.004)), "es_composite"),
    )

    for raw_mask, min_width, mode in mask_specs:
        tiny = mode in ("tiny", "sliver")
        shielded = mode == "shielded"
        is_orange = mode == "orange"
        es_comp = mode == "es_composite"

        mask = raw_mask.copy()
        if ignore_mask is not None and ignore_mask.shape == (h, w):
            cv2.subtract(mask, ignore_mask[:field_bottom], mask)

        if tiny:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, min_width), np.uint8))
        elif es_comp:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, min_width), np.uint8))
        else:
            # red_strict는 기존 (1, 3)으로 몬스터 본체 적색 윤곽선과의 합쳐짐을 막고,
            # red_bridged는 (1, 5) 가로 브릿지로 중앙 Tab 반투명 파란 지도 선(2~4px)에 끊긴 체력바를 복원
            close_w = 5 if mode == "red_bridged" else 3
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, close_w), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, min_width | 1), np.uint8))

        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, bw, bh = cv2.boundingRect(c)
            if tiny:
                y -= 1
                if mode == "sliver" and (bw > 2 or x < 2 or short[y:y+bh,x-1].any()):
                    continue
                if y < 5 or bw > w * 0.010 or bh > 5 or y + bh + 5 >= tiny_field_bottom:
                    continue
            if es_comp:
                if y < 5 or bw > w * 0.022 or not (2 <= bh <= 5) or y + bh + 5 >= field_bottom:
                    continue
            if y < 4 or y + bh + 4 >= field_bottom:
                continue
            if not (min_width <= bw <= max_bar_w) or not (2 <= bh <= max_bar_h):
                continue

            bar_nx = (x + bw * 0.5) / float(w)
            bar_ny = (y + bh * 0.5) / float(h)
            if (not tiny and not es_comp and bw < bh * (4.5 if is_orange else 2.0)):
                continue
            if _is_bar_blocked_by_hud(bar_nx, bar_ny, bw, bh, w, h):
                continue
            if not tiny and not es_comp and cv2.countNonZero(mask[y:y + bh, x:x + bw]) < bw * bh * 0.52:
                continue

            band = np.s_[y:y + bh, x:x + bw]
            above = np.s_[y - 4:y - 1, x:x + bw]
            below = np.s_[y + bh + 1:y + bh + 4, x:x + bw]
            if r[above].size == 0 or r[below].size == 0:
                continue
            bar_r = cv2.mean(r[band])[0]
            top, bottom = cv2.mean(r[above])[0], cv2.mean(r[below])[0]
            full_width = bw

            if mode == "full_es":
                if bh > 4 or bw > w*.034 or cv2.countNonZero(raw_mask[band]) < bw*bh*.88:
                    continue
            elif shielded:
                if not (0.024 * w <= bw <= 0.042 * w) or bh > 4 or cv2.countNonZero(mask[band]) < bw * bh * 0.85:
                    continue
                outside = max(cv2.mean(green[above])[0], cv2.mean(green[below])[0])
                if green[band].std() > 26 or cv2.mean(green[band])[0] - outside < 40:
                    continue
            elif es_comp:
                # 좌측 적색 체력 코어 + 우측 밝은 청백색 에너지 쉴드(ES) 복합 체력바 (예: 금고펄떡임/수호병)
                nominal = int(round(w * 0.0315))
                end = min(w, x + nominal)
                es_w = end - (x + bw)
                if es_w < int(round(w * 0.010)) or rg[band].max() < 34:
                    continue
                jump_tip = cv2.mean(rg[band])[0] - max(cv2.mean(rg[above])[0], cv2.mean(rg[below])[0])
                if jump_tip < 18:
                    continue
                es_band = np.s_[max(0, y - 1):min(field_bottom, y + bh + 1), x + bw:end]
                es_above = np.s_[max(0, y - 5):max(1, y - 2), x + bw:end]
                es_below = np.s_[min(field_bottom - 1, y + bh + 2):min(field_bottom, y + bh + 5), x + bw:end]
                if green[es_band].size == 0 or green[es_above].size == 0 or green[es_below].size == 0:
                    continue
                es_b = blue[es_band].astype(np.int16)
                es_g = green[es_band].astype(np.int16)
                es_r = r[es_band].astype(np.int16)
                es_bright = (es_g >= 86) & (es_b >= 86) & (np.abs(es_b - es_g) <= 22) & ((es_b - es_r) >= -4) & ((es_b - es_r) <= 26)
                row_cov = es_bright.mean(axis=1)
                if int(np.count_nonzero(row_cov >= 0.68)) < 2:
                    continue
                best_rows = np.argsort(row_cov)[-2:]
                es_mean_g = float(es_g[best_rows].mean())
                out_g = max(float(green[es_above].mean()), float(green[es_below].mean()))
                if es_mean_g - out_g < 18 or float(es_g[best_rows].std()) > 26:
                    continue
                full_width = nominal
            elif tiny:
                full_width = round(w * 0.0315)
                end = x + full_width - 1
                if end > w or rg[band].max() < 42:
                    continue
                tail = green[y:y + bh, x + bw:end]
                tint = rg[y:y + bh, x + bw:end]
                if tail.size == 0:
                    continue
                shade = ((tint >= 4) & (tint <= 28) & (tail < 45)).mean(axis=1)
                if np.count_nonzero(shade >= 0.76) < 2 or not (10 < tail.mean() < 36) or tail.std() >= 12.5:
                    continue
                outside = max(rg[y - 5:y - 2, x:end].mean(), rg[y + bh + 2:y + bh + 5, x:end].mean())
                if rg[y:y + bh, x:end].mean() - outside < 9.5:
                    continue
            elif is_orange:
                if bar_r - max(top, bottom) < 55:
                    continue
            else:
                # Tab 파란 지도 선 픽셀(B > G + 10)을 제외한 실제 적색 코어 픽셀 기준으로 색상 밸런스 평가
                band_rg = rg[band]
                band_g = green[band]
                band_b = blue[band]
                band_s = field[band][..., 1]
                red_core_sel = band_rg >= 24
                if int(np.count_nonzero(red_core_sel)) >= max(6, int(bw * bh * 0.40)):
                    core_rg_mean = float(np.mean(band_rg[red_core_sel]))
                    saturation = float(np.mean(band_s[red_core_sel]))
                    non_map_sel = red_core_sel & ((band_b.astype(np.int16) - band_g.astype(np.int16)) <= 12)
                    if int(np.count_nonzero(non_map_sel)) >= 5:
                        gb_diff = abs(float(np.mean(band_g[non_map_sel])) - float(np.mean(band_b[non_map_sel])))
                    else:
                        gb_diff = abs(float(np.mean(band_g[red_core_sel])) - float(np.mean(band_b[red_core_sel])))
                else:
                    core_rg_mean = cv2.mean(band_rg)[0]
                    saturation = cv2.mean(hsv[band])[1]
                    gb_diff = abs(cv2.mean(band_g)[0] - cv2.mean(band_b)[0])

                jump = core_rg_mean - max(cv2.mean(rg[above])[0], cv2.mean(rg[below])[0])
                core = False
                if has_boss_bar and 0.016 * w <= bw <= 0.045 * w and jump >= 24 and saturation >= 130:
                    bright = (band_rg >= 50) & (band_g < 62) & (cv2.absdiff(band_g, band_b) < 25)
                    stripe = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
                    core = bool(np.any((stripe[1:] & stripe[:-1]).sum(axis=1) >= max(0.015 * w, bw * 0.57)))

                if jump < 8 or saturation < 116 or (not core and gb_diff > 14):
                    continue
                dip = min(cv2.mean(green[above])[0], cv2.mean(green[below])[0]) - cv2.mean(band_g)[0]
                if jump < 14 and dip < 24:
                    continue

                # 밝은 모래/얼음 배경 위 풀피 체력바: 한쪽은 밝은 모래(high R >= 105), 반대쪽은 어두운 그림자(low G)여서
                # dip < 22 및 bar_r - max(top,bottom) < 22 이더라도 rg jump(>=24)와 풀폭(>=0.022*w)·채도(>=132)가 뚜렷할 때만 허용
                bright_bg_bar = (
                    jump >= 24.0
                    and saturation >= 132.0
                    and bw >= w * 0.022
                    and bh >= 3
                    and max(top, bottom) >= 95.0
                    and (dip >= 8.0 or (bar_r - min(top, bottom)) >= 24.0)
                )
                solid = (
                    core
                    or bright_bg_bar
                    or (jump >= 14 and bw >= w * 0.017 and (dip >= 22 or bar_r - max(top, bottom) >= 22))
                )

                nominal = int(round(w * 0.0315))
                if bw < nominal - 2:
                    end = min(w, x + nominal)
                    tail = green[y:y + bh, x + bw:end]
                    if tail.size:
                        side = min(
                            cv2.mean(green[y - 4:y - 1, x + bw:end])[0],
                            cv2.mean(green[y + bh + 1:y + bh + 4, x + bw:end])[0],
                        )
                        tinted = rg[y:y + bh, x + bw:end]
                        strong = (band_rg > 66).sum(axis=1)
                        twin_rows = np.count_nonzero(strong >= bw * 0.65) >= 2
                        # 어두운 습지 바닥 위 반피(깎인) 체력바: 상하 배경(side)보다 빈 슬롯이 약간이라도 어둡고(>=3.5),
                        # 적색 코어 강도(strong>66 2줄 이상)와 우측 암적색 빈 슬롯(6..26)이 나머지 폭 전체를 채울 때만 허용
                        marsh_dark_slot = (
                            jump >= 26.0
                            and bw >= w * 0.010
                            and end - x == nominal
                            and cv2.mean(tail)[0] < 38.0
                            and float(tail.std()) < 11.5
                            and twin_rows
                            and (side - cv2.mean(tail)[0]) >= 3.5
                            and cv2.countNonZero(cv2.inRange(tinted, 6, 26)) >= 0.80 * tail.size
                        )
                        dark_tail = (
                            jump >= 26
                            and bw >= w * 0.010
                            and end - x == nominal
                            and cv2.mean(tail)[0] < 38
                            and (has_boss_bar or (twin_rows and side - cv2.mean(tail)[0] >= 5))
                            and cv2.countNonZero(cv2.inRange(tinted, 6, 26)) >= 0.80 * tail.size
                        )
                        if (
                            dark_tail
                            or marsh_dark_slot
                            or (side - cv2.mean(tail)[0] >= 17 and cv2.countNonZero(cv2.inRange(tail, 0, 49)) >= tail.size * 0.55)
                        ):
                            full_width = nominal

                left = x + bw - nominal
                shield = False
                if full_width == bw and bw < w * 0.022 and left >= 0 and left < x and jump >= 25:
                    strip = np.s_[y:y + bh, left:x]
                    if green[strip].size > 0 and green[y - 4:y - 1, left:x].size > 0 and green[y + bh + 1:y + bh + 4, left:x].size > 0:
                        bright = (green[strip] >= 80) & (r[strip] >= 100) & (cv2.absdiff(blue[strip], green[strip]) < 22)
                        outside = max(green[y - 4:y - 1, left:x].mean(), green[y + bh + 1:y + bh + 4, left:x].mean())
                        if np.count_nonzero(bright.mean(axis=1) >= 0.8) >= 2 and green[strip].mean() > outside + 35:
                            shield = True
                            full_width = nominal

                # 탭 지도 선이 바 끝부분 1~2px을 가려 0.0205*w 정도로 살짝 짧아진 고대비 바도 허용
                has_tab_blue_cross = int(np.count_nonzero((band_b.astype(np.int16) - band_g.astype(np.int16)) >= 8)) >= 2
                min_full_w = (0.0205 * w) if (has_tab_blue_cross and jump >= 28.0 and saturation >= 142.0 and bh >= 3 and full_width == bw and solid) else (0.022 * w)
                if full_width < min_full_w or (not solid and full_width == bw):
                    continue
                if bw < nominal * 0.5 and bh < h * 0.0052 and bar_r < 70:
                    continue

                span = max(3, min(bw, nominal // 6)) | 1
                if bw <= span:
                    peak = float(band_rg.max())
                else:
                    stripe = cv2.blur(band_rg, (span, 1), borderType=cv2.BORDER_ISOLATED | cv2.BORDER_REPLICATE)
                    inner = stripe[:, span // 2:max(span // 2 + 1, bw - span // 2)]
                    peak = float(inner.max()) if inner.size else float(stripe.max())
                if peak < 50 or core_rg_mean < 30:
                    continue
                if full_width > bw and peak < 70 and green[y:y + bh, x:x + full_width].mean(axis=1).min() > 42:
                    continue

                sides = rg[max(0, y - 10):min(field_bottom, y + bh + 10), max(0, x - 4):min(w, x + bw + 4)]
                tall = cv2.morphologyEx(
                    cv2.inRange(sides, 31, 255),
                    cv2.MORPH_OPEN,
                    np.ones((bh + 5, 1), np.uint8),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                if not core and cv2.countNonZero(tall) >= (bh + 5) * 2:
                    continue
                if shield:
                    x = left

            tag = hsv[max(0, y - 9):y + 1, max(0, x - 14):x + 2]
            if tag.size and cv2.countNonZero(cv2.inRange(tag, (21, 130, 170), (36, 255, 255))) >= 6:
                continue

            tx = min(w - 1, x + full_width // 2)
            box_w = max(int(w * 0.055), int(round(full_width * 1.5)))
            box_h = max(36, int(h * 0.19))
            bx = max(0, min(w - box_w, tx - box_w // 2))
            by = y + bh + max(2, int(h * 0.008))
            if body_extent_fn is not None:
                box_h = body_extent_fn(img_bgr, tx, by, box_w, box_h)
            ty = by + int(box_h * 0.55)
            # 북쪽 플레이필드(0.079 < bar_ny <= 0.14) 월드 몬스터 체력바가 body_extent 단축으로
            # ty <= 0.14*h에 걸치더라도 상단 HUD 보스바(<=0.079*h)보다 한참 아래인 실제 몬스터 몸통(>=0.142*h)으로 조준 보정
            if 0.28 <= (tx / float(w)) <= 0.72 and 0.079 < bar_ny <= 0.14 and (ty / float(h)) <= 0.14:
                min_north_ty = int(math.ceil(h * 0.145))
                if by + max(28, box_h) >= min_north_ty:
                    ty = min_north_ty
            if ty >= h or _is_in_hud_mask(tx / float(w), ty / float(h)):
                continue
            if any(abs(tx - t[0]) <= 16 and abs(ty - t[1]) <= 16 and not distinct_bar_row(old, x, y, bw, bh) for t, old in paired):
                continue
            dist = math.hypot(tx - w * 0.50, ty - h * 0.47)
            paired.append((
                (tx, ty, dist, has_boss_bar),
                {
                    "x": bx,
                    "y": by,
                    "w": box_w,
                    "h": box_h,
                    "kind": "hp_bar",
                    "aimX": tx,
                    "aimY": ty,
                    "barPixels": bw,
                    "barLeft": int(x), "barTop": int(y),
                },
            ))

    if special and special[0] == "rare" and 15 <= special[1] <= 45:
        def stripe_fraction(m: np.ndarray, width: int) -> np.ndarray:
            return cv2.boxFilter(m.astype(np.float32), -1, (width, 2), anchor=(0, 0))

        head = stripe_fraction((rg > 43) & (green < 70), 5)
        tail = stripe_fraction((rg > 3) & (rg < 36) & (green < 45), 16)
        possible = ((head[:, :-11] > 0.79) & (tail[:, 11:] > 0.76)).astype(np.uint8)
        for contour in cv2.findContours(possible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, span, rows = cv2.boundingRect(contour)
            tx, ty = x + 15, y + 67
            if not (3 <= span <= 11 and 2 <= rows <= 4 and 45 < y < field_bottom - 30 and 35 < x < w - 55):
                continue
            if _is_bar_blocked_by_hud(tx / float(w), y / float(h), 30, rows, w, h) or _is_in_hud_mask(tx / float(w), ty / float(h)):
                continue
            if ignore_mask is not None and cv2.countNonZero(ignore_mask[y:y + 4, x:x + 30]):
                continue
            if abs(span + 3 - special[1] * 0.30) > 4 or np.count_nonzero(rg[y + 6:min(field_bottom, y + 90), max(0, x - 25):min(w, x + 55)] > 49) < 24:
                continue
            if any(abs(tx - t[0]) <= 16 and abs(y - (b_ex["y"] - 8)) <= 12 for t, b_ex in paired):
                continue
            if any(abs(tx - t[0]) <= 16 and abs(ty - t[1]) <= 64 for t, _ in paired):
                continue
            paired.append((
                (tx, ty, math.hypot(tx - w * 0.50, ty - h * 0.47), has_boss_bar),
                dict(x=tx - 26, y=y + 7, w=52, h=109, kind="hp_bar", aimX=tx, aimY=ty, barPixels=span + 3),
            ))

    paired.sort(key=lambda item: item[0][2])
    return [t for t, _ in paired], [box for _, box in paired]
