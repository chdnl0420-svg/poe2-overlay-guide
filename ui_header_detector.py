"""13종 POE2 인게임 UI 상단 금색 배너 고속 3중 정밀 템플릿 감지기 (`ui_header_detector.py`).

1차 멀티스케일 그레이스케일 매칭 후,
(1) 금색 배너 HSV 색상 게이트 (흰색/회색 Windows 타이틀바 100% 차단),
(2) 금색 바 내부 검은 한글 글자 잉크(Dark-Ink) 정밀 대조 (교차 오탐 0%),
(3) 젬 가공 3종 상단 금색 바 + 하단 자막 이중 검증
을 모두 통과한 후보만 채택합니다.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# 13종 공식 UI 헤더 템플릿 매핑 (key -> filename)
UI_TEMPLATE_FILES: Dict[str, str] = {
    "inventory": "header_inventory.png",
    "stash": "header_stash.png",
    "skills": "header_skills.png",
    "passive": "header_passive.png",
    "passive_refund": "header_passive_refund.png",
    "gem_cutting": "header_gem_cutting.png",
    "gem_cutting_skill": "header_gem_cutting_skill.png",
    "gem_cutting_support": "header_gem_cutting_support.png",
    "gem_cutting_spirit": "header_gem_cutting_spirit.png",
    "waypoint": "header_waypoint.png",
    "world": "header_world.png",
    "options": "header_options.png",
    "social": "header_social.png",
    "challenges": "header_challenges.png",
}

GEM_CUTTING_SUBMODES: Dict[str, str] = {
    "gem_cutting_skill": "skill",
    "gem_cutting_support": "support",
    "gem_cutting_spirit": "spirit",
}

PAUSE_MINIMAP_PANELS: Set[str] = {
    "inventory",
    "passive",
    "passive_refund",
    "gem_cutting",
    "waypoint",
    "world",
    "options",
    "social",
    "challenges",
}

# 각 템플릿의 금색 바 상대 Y 구간 (y0_ratio, y1_ratio) 기본값 (BGR 로드 시 자동 실측 보강)
_DEFAULT_GOLD_BANDS: Dict[str, Tuple[float, float]] = {
    "inventory": (0.45, 0.82),
    "gem_cutting_skill": (0.04, 0.52),
    "gem_cutting_support": (0.04, 0.52),
    "gem_cutting_spirit": (0.05, 0.54),
}

_DEFAULT_TEMPLATES_CACHE: Optional[Dict[str, np.ndarray]] = None
_GOLD_BANDS_CACHE: Dict[str, Tuple[float, float]] = dict(_DEFAULT_GOLD_BANDS)


@dataclass
class UiHeaderState:
    """POE2 상단 배너 감지 결과."""

    visible_panels: Set[str] = field(default_factory=set)
    gem_cutting_mode: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    boxes: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    pause_minimap: bool = False


def resolve_ui_templates_dir() -> Optional[Path]:
    """개발 실행 및 PyInstaller 배포 실행 모두에서 `data/ui_templates` 경로를 찾습니다."""
    candidates: List[Path] = [
        Path(__file__).resolve().parent / "data" / "ui_templates",
        Path(sys.executable).resolve().parent / "data" / "ui_templates",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "data" / "ui_templates")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _imread_bgr_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _measure_gold_band_ratios(bgr: np.ndarray, key: str) -> Tuple[float, float]:
    """템플릿 BGR에서 실제 금색 배너 바의 Y 비율 (y0, y1)을 측정합니다."""
    if key in _DEFAULT_GOLD_BANDS:
        return _DEFAULT_GOLD_BANDS[key]
    h = bgr.shape[0]
    if h < 10:
        return (0.15, 0.85)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(
        hsv,
        np.array([10, 45, 115], dtype=np.uint8),
        np.array([42, 255, 255], dtype=np.uint8),
    )
    row_ratio = (gold > 0).mean(axis=1)
    ys = np.where(row_ratio >= 0.22)[0]
    if len(ys) < 4:
        return (0.15, 0.85)
    return (max(0.0, float(ys[0]) / float(h)), min(1.0, float(ys[-1] + 1) / float(h)))


def load_ui_templates(template_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """13종 UI 헤더 템플릿을 그레이스케일 ndarray로 로드하고 금색 바 구간을 캐시합니다."""
    global _DEFAULT_TEMPLATES_CACHE
    if template_dir is None and _DEFAULT_TEMPLATES_CACHE is not None:
        return _DEFAULT_TEMPLATES_CACHE

    base_dir = Path(template_dir) if template_dir is not None else resolve_ui_templates_dir()
    loaded: Dict[str, np.ndarray] = {}
    if base_dir is None or not base_dir.is_dir():
        return loaded

    for key, fname in UI_TEMPLATE_FILES.items():
        fp = base_dir / fname
        if not fp.is_file():
            continue
        bgr = _imread_bgr_unicode(fp)
        if bgr is not None and bgr.size > 0:
            loaded[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            _GOLD_BANDS_CACHE[key] = _measure_gold_band_ratios(bgr, key)

    if template_dir is None and loaded:
        _DEFAULT_TEMPLATES_CACHE = loaded
    return loaded


def has_ui_header_templates() -> bool:
    """13종 UI 헤더 템플릿이 정상 로드 가능한지 반환합니다."""
    return len(load_ui_templates()) > 0


def _scale_pair(tpl_gray, scale, coarse_ratio):
    if abs(scale - 1.0) < 0.005:
        full = tpl_gray
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        full = cv2.resize(tpl_gray, None, fx=scale, fy=scale, interpolation=interp)

    cw = max(6, int(round(full.shape[1] * coarse_ratio)))
    ch = max(4, int(round(full.shape[0] * coarse_ratio)))
    coarse = cv2.resize(full, (cw, ch), interpolation=cv2.INTER_AREA)

    full.flags.writeable = False
    coarse.flags.writeable = False
    return full, coarse


@lru_cache(maxsize=4)
def _template_batch(snapshot, scales, coarse_ratio):
    result = []
    for key, shape, dtype, data in snapshot:
        source = np.frombuffer(data, dtype=dtype).reshape(shape)
        levels = tuple(_scale_pair(source, scale, coarse_ratio) for scale in scales)
        result.append((key, source, levels))
    return tuple(result)


def _scaled_templates(templates, scales, coarse_ratio):
    snapshot = tuple((key, a.shape, a.dtype.str, a.tobytes()) for key, a in templates.items())
    return _template_batch(snapshot, tuple(round(float(sc),3) for sc in scales), coarse_ratio)


def flat_drop_plates(hsv,frame_height=None):
    h,w=hsv.shape[:2]
    h=frame_height or h
    gold=cv2.inRange(hsv,(8,105,172),(34,220,255))
    for left,top,width,height,count in cv2.connectedComponentsWithStats(gold)[2][1:]:
        if not (.021*h<=height<=.04*h and .04*w<=width<=.20*w and count>=width*height*.65):
            continue
        patch=hsv[top:top+height,left:left+width]
        background=np.median(patch.reshape(-1,3),axis=0)
        even=np.max(np.abs(patch-background),axis=2)<12
        if even.mean()<.59 or np.count_nonzero(patch[:,:,2]<background[2]*.44)<12:
            continue
        if min(even[:2].mean(1).max(),even[-2:].mean(1).max(),
               even[:,:2].mean(0).max(),even[:,-2:].mean(0).max())>=.8:
            yield tuple(map(int,(left,top,width,height)))


def _banner_integral(gold):
    padded = cv2.copyMakeBorder(gold, 0, 3, 0, 3, cv2.BORDER_CONSTANT)
    return cv2.integral((padded != 0).astype(np.uint8))


def _possible_banner(integral, width, height):
    dx, dy = width + 3, height + 3
    if dx >= integral.shape[1] or dy >= integral.shape[0]:
        return False
    mass = (integral[dy::4, dx::4] - integral[:-dy:4, dx::4]
            - integral[dy::4, :-dx:4] + integral[:-dy:4, :-dx:4])
    return int(mass.max()) * 4 >= width * height


def _gold_band(key, width, height):
    top, bottom = _GOLD_BANDS_CACHE.get(key, (0.15, 0.85))
    return round(width * .08), round(height * top), round(width * .92), round(height * bottom)


def _gold_banner_ratio(strip_hsv: Optional[np.ndarray], key: str, box: Tuple[int, int, int, int]) -> float:
    """매칭 박스 내 금색 배너 바 영역에서 실제 금색(HSV H 10~42, S>=45, V>=115) 픽셀 비율을 반환합니다."""
    if strip_hsv is None:
        return 1.0
    sh, sw = strip_hsv.shape[:2]
    bx, by, bw, bh = box
    left, top, right, bottom = _gold_band(key, bw, bh)
    y0 = max(0, min(sh, by + top))
    y1 = max(y0 + 1, min(sh, by + bottom))
    x0 = max(0, min(sw, bx + left))
    x1 = max(x0 + 1, min(sw, bx + right))
    roi = strip_hsv[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    gold = cv2.inRange(
        roi,
        np.array([10, 45, 115], dtype=np.uint8),
        np.array([42, 255, 255], dtype=np.uint8),
    )
    return float((gold > 0).mean())


def _dark_ink_map(gray: np.ndarray) -> np.ndarray:
    """금색 배경 무늬를 제거하고 어두운 한글 글자 획(Dark-Ink)만 강조한 float32 맵을 생성합니다."""
    f = gray.astype(np.float32)
    local_bg = cv2.GaussianBlur(f, (0, 0), 3.0)
    diff = np.clip(local_bg - f, 0.0, 255.0)
    dark_boost = np.where(gray < 95, 1.35, 1.0).astype(np.float32)
    return diff * dark_boost


def _dark_ink_text_score(
    strip_gray: np.ndarray,
    tpl_full: np.ndarray,
    key: str,
    x: int,
    y: int,
) -> float:
    """금색 바 중앙 텍스트 영역(가로 18~82%)에서 검은 한글 글자 잉크 간 정밀 상관을 계산합니다."""
    sh, sw = strip_gray.shape[:2]
    th, tw = tpl_full.shape[:2]
    if tw < 12 or th < 8:
        return 0.0

    gy0_r, gy1_r = _GOLD_BANDS_CACHE.get(key, (0.15, 0.85))
    cx0 = int(round(tw * 0.18))
    cx1 = max(cx0 + 6, int(round(tw * 0.82)))
    cy0 = int(round(th * gy0_r))
    cy1 = max(cy0 + 4, int(round(th * gy1_r)))

    tpl_patch = tpl_full[cy0:cy1, cx0:cx1]
    ph, pw = tpl_patch.shape[:2]
    if pw < 6 or ph < 4:
        return 0.0

    pad = 4
    rx0 = max(0, x + cx0 - pad)
    ry0 = max(0, y + cy0 - pad)
    rx1 = min(sw, x + cx1 + pad)
    ry1 = min(sh, y + cy1 + pad)
    roi = strip_gray[ry0:ry1, rx0:rx1]
    if roi.shape[0] < ph or roi.shape[1] < pw:
        return 0.0

    tpl_ink = _dark_ink_map(tpl_patch)
    roi_ink = _dark_ink_map(roi)
    if float(tpl_ink.std()) < 1.0 or float(roi_ink.std()) < 1.0:
        return 0.0

    res = cv2.matchTemplate(roi_ink, tpl_ink, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max_val)


def _gem_subtitle_score(strip_gray: np.ndarray, tpl_full: np.ndarray, x: int, y: int) -> float:
    """젬 가공 3종 템플릿 하단 자막 영역(높이 52~98%, 가로 15~85%)의 정밀 상관을 검증합니다."""
    sh, sw = strip_gray.shape[:2]
    th, tw = tpl_full.shape[:2]
    sx0 = int(round(tw * 0.15))
    sx1 = max(sx0 + 6, int(round(tw * 0.85)))
    sy0 = int(round(th * 0.52))
    sy1 = max(sy0 + 4, int(round(th * 0.98)))
    tpl_sub = tpl_full[sy0:sy1, sx0:sx1]
    ph, pw = tpl_sub.shape[:2]
    if pw < 6 or ph < 4:
        return 0.0

    pad = 4
    rx0 = max(0, x + sx0 - pad)
    ry0 = max(0, y + sy0 - pad)
    rx1 = min(sw, x + sx1 + pad)
    ry1 = min(sh, y + sy1 + pad)
    roi = strip_gray[ry0:ry1, rx0:rx1]
    if roi.shape[0] < ph or roi.shape[1] < pw:
        return 0.0
    if float(tpl_sub.std()) < 1.5 or float(roi.std()) < 1.5:
        return 0.0

    res = cv2.matchTemplate(roi, tpl_sub, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max_val)


_frame_check = ContextVar("frame_headers", default=None)


@contextmanager
def frame_headers(frame):
    token = _frame_check.set([frame,None,None])
    try:
        yield
    finally:
        _frame_check.reset(token)


def detect_ui_headers(
    frame_bgr: Optional[np.ndarray],
    templates: Optional[Dict[str, np.ndarray]] = None,
    threshold: float = 0.72,
) -> UiHeaderState:
    """POE2 게임 프레임 상단 스트립에서 13종 UI 배너를 3중 정밀 검증으로 고속 감지합니다."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim < 2:
        return UiHeaderState()

    fh, fw = frame_bgr.shape[:2]
    if fw < 320 or fh < 240:
        return UiHeaderState()

    check = _frame_check.get()
    if check is not None and check[0] is frame_bgr and templates is None and threshold == .72:
        if check[1] is None or not np.array_equal(frame_bgr,check[1]):
            pixels = frame_bgr.copy()
            check[2] = _detect_headers(pixels,templates,threshold)
            check[1] = pixels
        return deepcopy(check[2])
    return _detect_headers(frame_bgr,templates,threshold)


def _detect_headers(frame_bgr,templates,threshold):
    fh, fw = frame_bgr.shape[:2]
    tpl_map = templates if templates is not None else load_ui_templates()
    if not tpl_map:
        return UiHeaderState()

    # 상단 0 ~ 19% 스트립 크롭
    strip_h = max(120, min(fh, int(round(fh * 0.19))))
    strip = frame_bgr[:strip_h, :]
    if strip.ndim == 3:
        strip_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        strip_hsv: Optional[np.ndarray] = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    else:
        strip_gray = strip
        strip_hsv = None

    coarse_ratio = 0.5
    c_w = max(64, int(round(fw * coarse_ratio)))
    c_h = max(32, int(round(strip_h * coarse_ratio)))
    strip_coarse = cv2.resize(strip_gray, (c_w, c_h), interpolation=cv2.INTER_AREA)

    if float(strip_coarse.std()) < 6.0:
        return UiHeaderState()

    # 빠른 사전 컷: 컬러 프레임 상단 스트립 전체에 금색 픽셀 자체가 거의 없으면(예: 흰 타이틀바 + 어두운 빈 화면) 즉시 종료
    integral = None
    possible = {}
    if strip_hsv is not None:
        for x,y,width,height in flat_drop_plates(strip_hsv,fh):
            strip_hsv[y:y+height,x:x+width]=0
        any_gold = cv2.inRange(
            strip_hsv,
            np.array([10, 45, 115], dtype=np.uint8),
            np.array([42, 255, 255], dtype=np.uint8),
        )
        if int((any_gold > 0).sum()) < 120:
            return UiHeaderState()
        integral = _banner_integral(any_gold)

    title_rows = np.flatnonzero((strip_gray[:round(fh*.05)] > 185).mean(axis=1) > .85)
    border = int(title_rows[0]+title_rows[-1]+1) if len(title_rows) >= 5 else 0
    native_scale = (fh-border) / 1494.0
    scale_1080 = float(fh) / 1080.0
    raw_scales = [
        native_scale,
        1.0,
        scale_1080,
        native_scale * 0.90,
        native_scale * 1.10,
        scale_1080 * 0.81,
        scale_1080 * 0.65,
    ]
    scales: List[float] = []
    for sc in raw_scales:
        sc_clamped = max(0.35, min(2.2, float(sc)))
        if not any(abs(sc_clamped - prev) < 0.035 for prev in scales):
            scales.append(sc_clamped)

    # 후보: (key, full_score, ink_score, box_xywh, center_x)
    candidates: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []

    for key, tpl_gray, levels in _scaled_templates(tpl_map, scales, coarse_ratio):
        best_score = -1.0
        best_ink = -1.0
        best_box: Optional[Tuple[int, int, int, int]] = None

        for tpl_full, tpl_coarse in levels:
            tch, tcw = tpl_coarse.shape[:2]
            if c_h < tch or c_w < tcw:
                continue
            if integral is not None:
                left, top, right, bottom = _gold_band(key, tpl_full.shape[1], tpl_full.shape[0])
                size = max(1, right - left), max(1, bottom - top)
                if size not in possible:
                    possible[size] = _possible_banner(integral, *size)
                if not possible[size]:
                    continue
            res = cv2.matchTemplate(strip_coarse, tpl_coarse, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            val = float(max_val)
            if val < float(threshold):
                continue

            bx = int(round(max_loc[0] / coarse_ratio))
            by = int(round(max_loc[1] / coarse_ratio))
            bw, bh = int(tpl_full.shape[1]), int(tpl_full.shape[0])

            # 풀해상도 ±3px 정밀 재정렬 및 점수 검증 (border == 0 포함)
            x0, y0 = max(0, bx - 3), max(0, by - 3)
            local = strip_gray[y0 : by + bh + 3, x0 : bx + bw + 3]
            if local.shape[0] < bh or local.shape[1] < bw:
                continue
            _, full_val, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(local, tpl_full, cv2.TM_CCOEFF_NORMED))
            full_score = float(full_val)
            if full_score < float(threshold):
                continue
            bx, by = x0 + dx, y0 + dy
            box = (bx, by, bw, bh)

            # (1) 금색 배너 색상 게이트: 실제 금색 픽셀 비율 >= 0.25 (흰 타이틀바 100% 탈락!)
            if _gold_banner_ratio(strip_hsv, key, box) < 0.25:
                continue

            # (2) 검은 한글 글자 잉크(Dark-Ink) 정밀 대조 (>= 0.50 필수)
            ink_score = _dark_ink_text_score(strip_gray, tpl_full, key, bx, by)
            if border and key in ("passive", "passive_refund") and full_score > .87 and ink_score < .5:
                for delta in (-1, 1):
                    scale = (bw + delta) / tpl_gray.shape[1]
                    adjusted = cv2.resize(tpl_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    ink_score = max(ink_score, _dark_ink_text_score(strip_gray, adjusted, key, bx, by))
            if ink_score < 0.50:
                continue

            # (3) 젬 가공 3종 자막 이중 검증 (상단 '젬 가공' + 하단 자막 모두 일치)
            if key in GEM_CUTTING_SUBMODES:
                sub_score = _gem_subtitle_score(strip_gray, tpl_full, bx, by)
                if sub_score < 0.55:
                    continue
                ink_score = 0.55 * ink_score + 0.45 * sub_score

            if full_score > best_score:
                best_score = full_score
                best_ink = ink_score
                best_box = box
            if full_score >= 0.90:
                break

        if best_score >= float(threshold) and best_box is not None:
            bx, by, bw, bh = best_box
            cx = float(bx) + float(bw) * 0.5
            candidates.append((key, best_score, best_ink, best_box, cx))

    if not candidates:
        return UiHeaderState()

    # 같은 X 영역(|cx1 - cx2| < x_merge_dist 또는 가로 박스 겹침 >= 35%) 클러스터에서 글자 잉크 점수 중심 승자독식(NMS)
    x_merge_dist = max(140.0, 140.0 * native_scale)

    def _rank_tuple(item: Tuple[str, float, float, Tuple[int, int, int, int], float]) -> Tuple[float, float, int]:
        k, s_full, s_ink, _, _ = item
        is_submode = 1 if k in GEM_CUTTING_SUBMODES else 0
        combined = (s_ink+s_full)*.5 if border else 0.65 * s_ink + 0.35 * s_full
        if k == "gem_cutting":
            combined -= 0.08
        return (round(combined, 4), round(s_ink, 4), is_submode)

    candidates.sort(key=_rank_tuple, reverse=True)

    accepted: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
    for cand in candidates:
        _, _, _, (bx, _, bw, _), cx = cand
        conflict = False
        for acc in accepted:
            _, _, _, (ax, _, aw, _), acx = acc
            if abs(cx - acx) < x_merge_dist:
                conflict = True
                break
            ov_x = min(bx + bw, ax + aw) - max(bx, ax)
            if ov_x > 0 and float(ov_x) >= 0.35 * float(min(bw, aw)):
                conflict = True
                break
        if conflict:
            continue
        accepted.append(cand)

    visible: Set[str] = set()
    scores: Dict[str, float] = {}
    boxes: Dict[str, Tuple[int, int, int, int]] = {}
    gem_mode = ""

    for key, s_full, s_ink, box, _ in accepted:
        visible.add(key)
        scores[key] = round(max(s_full, s_ink), 4)
        boxes[key] = box
        if key in GEM_CUTTING_SUBMODES:
            visible.add("gem_cutting")
            scores["gem_cutting"] = max(scores.get("gem_cutting", 0.0), scores[key])
            boxes.setdefault("gem_cutting", box)
            gem_mode = GEM_CUTTING_SUBMODES[key]
        elif key == "passive_refund":
            visible.add("passive")
            scores["passive"] = max(scores.get("passive", 0.0), scores[key])
            boxes.setdefault("passive", box)

    return UiHeaderState(
        visible_panels=visible,
        gem_cutting_mode=gem_mode,
        scores=scores,
        boxes=boxes,
        pause_minimap=bool(visible & PAUSE_MINIMAP_PANELS),
    )
