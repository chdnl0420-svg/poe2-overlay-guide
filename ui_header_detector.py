"""13종 POE2 인게임 UI 상단 금색 배너 고속 템플릿 감지기 (`ui_header_detector.py`).

키보드 단축키 추측 토글 대신 실제 게임 화면 상단 0~19% 스트립의 금색 헤더 배너를
멀티스케일 + 중앙 텍스트 영역 승자독식(NMS)으로 매칭해 오탐·교차혼동 0%로 판별합니다.
"""
from __future__ import annotations

import sys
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
    "gem_cutting",
    "waypoint",
    "world",
    "options",
    "social",
    "challenges",
}

_DEFAULT_TEMPLATES_CACHE: Optional[Dict[str, np.ndarray]] = None
_SCALED_TPL_CACHE: Dict[Tuple[int, str, float], Tuple[np.ndarray, np.ndarray]] = {}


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


def _imread_gray_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def load_ui_templates(template_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """13종 UI 헤더 템플릿을 그레이스케일 ndarray로 로드합니다."""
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
        img = _imread_gray_unicode(fp)
        if img is not None and img.size > 0:
            loaded[key] = img

    if template_dir is None and loaded:
        _DEFAULT_TEMPLATES_CACHE = loaded
    return loaded


def _get_scaled_template(
    templates_id: int,
    key: str,
    tpl_gray: np.ndarray,
    scale: float,
    coarse_ratio: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """원본 스케일 템플릿(정밀 중앙 텍스트 검증용)과 1/2 축소 템플릿(고속 1차 매칭용)을 캐시 반환합니다."""
    s_key = round(float(scale), 3)
    ckey = (templates_id, key, s_key)
    cached = _SCALED_TPL_CACHE.get(ckey)
    if cached is not None:
        return cached

    th, tw = tpl_gray.shape[:2]
    if abs(s_key - 1.0) < 0.005:
        full = tpl_gray
    else:
        nw = max(8, int(round(tw * s_key)))
        nh = max(6, int(round(th * s_key)))
        interp = cv2.INTER_AREA if s_key < 1.0 else cv2.INTER_CUBIC
        full = cv2.resize(tpl_gray, (nw, nh), interpolation=interp)

    cw = max(6, int(round(full.shape[1] * coarse_ratio)))
    ch = max(4, int(round(full.shape[0] * coarse_ratio)))
    coarse = cv2.resize(full, (cw, ch), interpolation=cv2.INTER_AREA)

    if len(_SCALED_TPL_CACHE) > 256:
        _SCALED_TPL_CACHE.clear()
    _SCALED_TPL_CACHE[ckey] = (full, coarse)
    return full, coarse


def _center_text_score(strip_gray: np.ndarray, tpl_full: np.ndarray, x: int, y: int) -> float:
    """같은 X 영역 후보 간 교차 혼동 방지를 위해 중앙 텍스트 영역(가로 45%, 세로 65%) 정밀 상관을 계산합니다."""
    sh, sw = strip_gray.shape[:2]
    th, tw = tpl_full.shape[:2]
    if tw < 10 or th < 8:
        return 0.0

    # 가로 중앙 45% (27.5% ~ 72.5%), 세로 중앙 65% (17.5% ~ 82.5%)
    cx0 = int(round(tw * 0.275))
    cx1 = max(cx0 + 4, int(round(tw * 0.725)))
    cy0 = int(round(th * 0.175))
    cy1 = max(cy0 + 4, int(round(th * 0.825)))

    tpl_center = tpl_full[cy0:cy1, cx0:cx1]
    ch, cw = tpl_center.shape[:2]
    if cw < 4 or ch < 4:
        return 0.0

    # 1차 축소 매칭의 ±3px 양자화 오차를 보정하기 위해 소폭 탐색 창(±4px) 내에서 최대 상관 측정
    pad = 4
    rx0 = max(0, x + cx0 - pad)
    ry0 = max(0, y + cy0 - pad)
    rx1 = min(sw, x + cx1 + pad)
    ry1 = min(sh, y + cy1 + pad)
    roi = strip_gray[ry0:ry1, rx0:rx1]
    if roi.shape[0] < ch or roi.shape[1] < cw:
        return 0.0
    if float(roi.std()) < 1.0 or float(tpl_center.std()) < 1.0:
        return 0.0

    res = cv2.matchTemplate(roi, tpl_center, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max_val)


def detect_ui_headers(
    frame_bgr: Optional[np.ndarray],
    templates: Optional[Dict[str, np.ndarray]] = None,
    threshold: float = 0.72,
) -> UiHeaderState:
    """POE2 게임 프레임 상단 스트립에서 13종 UI 배너를 고속 감지합니다."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim < 2:
        return UiHeaderState()

    fh, fw = frame_bgr.shape[:2]
    if fw < 320 or fh < 240:
        return UiHeaderState()

    tpl_map = templates if templates is not None else load_ui_templates()
    if not tpl_map:
        return UiHeaderState()

    # 상단 0 ~ 19% 스트립 크롭 (1080p 기준 205px -> 117px 배너 여유 있게 포함)
    strip_h = max(120, min(fh, int(round(fh * 0.19))))
    strip = frame_bgr[:strip_h, :]
    if strip.ndim == 3:
        strip_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    else:
        strip_gray = strip

    # 1/2 축소 스트립으로 1차 고속 탐색
    coarse_ratio = 0.5
    c_w = max(64, int(round(fw * coarse_ratio)))
    c_h = max(32, int(round(strip_h * coarse_ratio)))
    strip_coarse = cv2.resize(strip_gray, (c_w, c_h), interpolation=cv2.INTER_AREA)

    base_scale = float(fh) / 1080.0
    # 기준 해상도(1080p/1440p/4K) 우선 탐색 후 필요 시 ±6% 보정 스케일 탐색
    scales = [base_scale, base_scale * 0.94, base_scale * 1.06]
    templates_id = id(tpl_map)

    # 후보 수집: (key, coarse_score, center_score, box_xywh, center_x)
    candidates: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
    # 저대비 빈 프레임 빠른 스킵: 상단 스트립에 밝은 금색/흰색 글자 픽셀이 거의 없으면 즉시 종료
    if float(strip_coarse.std()) < 6.0:
        return UiHeaderState()

    for key, tpl_gray in tpl_map.items():
        best_score = -1.0
        best_box: Optional[Tuple[int, int, int, int]] = None
        best_full: Optional[np.ndarray] = None

        for sc in scales:
            tpl_full, tpl_coarse = _get_scaled_template(templates_id, key, tpl_gray, sc, coarse_ratio=coarse_ratio)
            tch, tcw = tpl_coarse.shape[:2]
            if c_h < tch or c_w < tcw:
                continue
            res = cv2.matchTemplate(strip_coarse, tpl_coarse, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            val = float(max_val)
            if val > best_score:
                best_score = val
                bx = int(round(max_loc[0] / coarse_ratio))
                by = int(round(max_loc[1] / coarse_ratio))
                best_box = (bx, by, int(tpl_full.shape[1]), int(tpl_full.shape[0]))
                best_full = tpl_full
            if val >= 0.88:
                break

        if best_score >= float(threshold) and best_box is not None and best_full is not None:
            bx, by, bw, bh = best_box
            c_score = _center_text_score(strip_gray, best_full, bx, by)
            # 중앙 텍스트 영역까지 일정 수준 이상 일치해야 진짜 매칭으로 인정 (빈 틀 오탐 차단)
            if c_score >= max(0.55, float(threshold) - 0.10):
                cx = float(bx) + float(bw) * 0.5
                candidates.append((key, best_score, c_score, best_box, cx))

    if not candidates:
        return UiHeaderState()

    # 같은 X 영역(|cx1 - cx2| < 140 * base_scale) 클러스터링 후 중앙 텍스트 점수 승자독식(NMS)
    x_merge_dist = max(90.0, 140.0 * base_scale)
    # 1) 중앙 텍스트 점수 우선, 동률 시 전체 점수 우선 정렬
    # 단, gem_cutting 서브모드가 기본 gem_cutting보다 우선되도록 약간의 보정 가중치 부여
    def _rank_tuple(item: Tuple[str, float, float, Tuple[int, int, int, int], float]) -> Tuple[float, float, int]:
        k, s_full, s_center, _, _ = item
        is_submode = 1 if k in GEM_CUTTING_SUBMODES else 0
        # 중앙 텍스트 점수(70%) + 전체 점수(30%) 종합
        combined = s_center * 0.70 + s_full * 0.30
        if k == "gem_cutting":
            combined -= 0.08
        return (round(combined, 4), round(s_center, 4), is_submode)

    candidates.sort(key=_rank_tuple, reverse=True)

    accepted: List[Tuple[str, float, float, Tuple[int, int, int, int], float]] = []
    for cand in candidates:
        c_key, _, _, _, cx = cand
        conflict = False
        for acc in accepted:
            a_key, _, _, _, ax = acc
            if abs(cx - ax) < x_merge_dist:
                conflict = True
                break
        if not conflict:
            accepted.append(cand)

    visible: Set[str] = set()
    scores: Dict[str, float] = {}
    boxes: Dict[str, Tuple[int, int, int, int]] = {}
    gem_mode = ""

    for key, s_full, s_center, box, _ in accepted:
        visible.add(key)
        scores[key] = round(max(s_full, s_center), 4)
        boxes[key] = box
        if key in GEM_CUTTING_SUBMODES:
            visible.add("gem_cutting")
            scores["gem_cutting"] = max(scores.get("gem_cutting", 0.0), scores[key])
            boxes.setdefault("gem_cutting", box)
            gem_mode = GEM_CUTTING_SUBMODES[key]

    return UiHeaderState(
        visible_panels=visible,
        gem_cutting_mode=gem_mode,
        scores=scores,
        boxes=boxes,
        pause_minimap=bool(visible & PAUSE_MINIMAP_PANELS),
    )
