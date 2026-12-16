"""Jev(TypeSafe) + Gemini 비전 겸용 POE2 8방향 AI 방향 판단 및 미니멀 화살표 오버레이 모듈.

- 외부 AI SDK 없이 표준 urllib.request + cv2 + PySide6만 사용합니다.
- TypeSafe API 키(UI 입력 또는 환경변수 TYPESAFE_API_KEY -> JEV_API_KEY -> TYPESAFE_KEY)가 있으면
  Jev(POST https://api.typesafe.ai/v1/systemone, Choice 프리미티브)로 8방향을 판단합니다.
- TypeSafe 키가 없을 때는 Google AI Studio Gemini 2.5 Flash 비전 API로 자동 폴백합니다.
- 오버레이 UI는 궤도 원·배경 박스 없이 시야를 방해하지 않는 슬림 반투명 화살표(셰브론) +
  아주 작은 방향 라벨(예: '북동 84%')만 표시합니다.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from win_utils import (
    get_window_rect_physical,
    set_exclude_from_capture,
    set_window_click_through,
    set_window_no_activate,
    set_window_rect_physical,
)

TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_DEFAULT_MODEL = "jev-latest"
TYPESAFE_ENV_KEYS: Tuple[str, ...] = (
    "TYPESAFE_API_KEY",
    "JEV_API_KEY",
    "TYPESAFE_KEY",
)

GEMINI_VISION_MODEL = "gemini-flash-latest"
GEMINI_VISION_LITE_MODEL = "gemini-flash-lite-latest"
GEMINI_VISION_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_VISION_MODEL}:generateContent?key={{api_key}}"
)
AI_STUDIO_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={api_key}"
)

AI_NAV_PROVIDERS: Tuple[Tuple[str, str], ...] = (
    ("gemini_flash", "Gemini Flash (고정확도)"),
    ("gemini_flash_lite", "Gemini Flash-Lite (가성비)"),
    ("jev", "Jev (초저가)"),
)
_VALID_AI_NAV_PROVIDER_KEYS = frozenset(k for k, _ in AI_NAV_PROVIDERS)
GEMINI_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}


def normalize_ai_nav_provider(raw: Any, default: str = "jev") -> str:
    """AI 방향 가이드 엔진 키를 gemini_flash | gemini_flash_lite | jev 중 하나로 정규화합니다."""
    val = str(raw or "").strip().lower()
    if val in _VALID_AI_NAV_PROVIDER_KEYS:
        return val
    return default if default in _VALID_AI_NAV_PROVIDER_KEYS else "jev"


def get_ai_nav_provider_display_name(provider_mode: str) -> str:
    """AI 방향 가이드 엔진 키를 사용자 표시명(Gemini Flash / Gemini Flash-Lite / Jev)으로 변환합니다."""
    val = str(provider_mode or "").strip().lower()
    if val in ("gemini_flash", "gemini"):
        return "Gemini Flash"
    if val in ("gemini_flash_lite", "gemini-flash-lite", "flash_lite"):
        return "Gemini Flash-Lite"
    return "Jev"


def build_gemini_vision_endpoint(model: str, api_key: str) -> str:
    """실측 200 OK 검증된 generativelanguage.googleapis.com Gemini 엔드포인트 URL을 생성합니다 (AQ./AIza 모두 지원)."""
    clean_model = (model or GEMINI_VISION_MODEL).strip() or GEMINI_VISION_MODEL
    clean_key = (api_key or "").strip()
    quoted_key = urllib.parse.quote(clean_key, safe="")
    return AI_STUDIO_ENDPOINT_TEMPLATE.format(model=clean_model, api_key=quoted_key)


def extract_quest_panel_jpg_b64(bgr: Optional[np.ndarray], max_width: int = 384) -> str:
    """게임 화면 우측 퀘스트 목록 영역(x: 68~100%, y: 16~68%)을 가로 최대 384px JPEG base64로 추출합니다."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return ""
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return ""
    x0, x1 = int(w * 0.68), w
    y0, y1 = int(h * 0.16), int(h * 0.68)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return ""
    ch, cw = crop.shape[:2]
    if cw > max_width:
        nh = max(16, int(round(ch * float(max_width) / float(cw))))
        crop = cv2.resize(crop, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")

DEFAULT_INTERVAL_SEC = 30
MIN_INTERVAL_SEC = 5
MAX_INTERVAL_SEC = 120
DEFAULT_ARRIVAL_RECALL_SEC = 5
MIN_ARRIVAL_RECALL_SEC = 1
MAX_ARRIVAL_RECALL_SEC = 60
DEFAULT_MIN_CONFIDENCE_PCT = 10
MIN_DISPLAY_CONFIDENCE = 0.10
MINIMAP_MOTION_THRESHOLD = 3.5

JEV_INPUT_USD_PER_1M_TOKENS = 0.042
JEV_DEFAULT_BUDGET_USD = 18.0
JEV_EST_TOKENS_STITCHED = 1000
JEV_EST_TOKENS_DUAL = 1800

VALID_DIRECTIONS: Tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW", "NONE")

DIRECTION_KO_LABELS: Dict[str, str] = {
    "N": "북",
    "NE": "북동",
    "E": "동",
    "SE": "남동",
    "S": "남",
    "SW": "남서",
    "W": "서",
    "NW": "북서",
}

DIRECTION_ARROWS: Dict[str, str] = {
    "N": "↑",
    "NE": "↗",
    "E": "→",
    "SE": "↘",
    "S": "↓",
    "SW": "↙",
    "W": "←",
    "NW": "↖",
}

# 화면 좌표계 기준 각도 (0도 = 동쪽/+X, 90도 = 남쪽/+Y, -90도 = 북쪽/-Y)
DIRECTION_ANGLES_DEG: Dict[str, float] = {
    "N": -90.0,
    "NE": -45.0,
    "E": 0.0,
    "SE": 45.0,
    "S": 90.0,
    "SW": 135.0,
    "W": 180.0,
    "NW": -135.0,
}

OPPOSITE_DIR: Dict[str, str] = {
    "N": "S",
    "S": "N",
    "E": "W",
    "W": "E",
    "NE": "SW",
    "SW": "NE",
    "NW": "SE",
    "SE": "NW",
}


def apply_anti_oscillation(
    probabilities: Dict[str, Any],
    prev_direction: str = "NONE",
    allow_backtrack: bool = False,
) -> Tuple[str, float]:
    """직전 진행 방향의 180도 정반대(핑퐁) 확률이 압도적이지 않으면 0.30 페널티를 적용해 미탐색 방향을 선택합니다."""
    scores: Dict[str, float] = {}
    for k, v in (probabilities or {}).items():
        d = _normalize_direction(k)
        if d == "NONE":
            continue
        scores[d] = max(scores.get(d, 0.0), _clamp_confidence(v))

    if not scores:
        return ("NONE", 0.0)

    prev_norm = _normalize_direction(prev_direction)
    opp = OPPOSITE_DIR.get(prev_norm, "")
    if opp and opp in scores and not allow_backtrack:
        opp_prob = scores[opp]
        runner_up = max((p for d, p in scores.items() if d != opp), default=0.0)
        if opp_prob < 0.50 and (opp_prob - runner_up) < 0.20:
            scores[opp] = opp_prob * 0.30

    best_dir, best_prob = max(scores.items(), key=lambda kv: kv[1])
    if best_prob < MIN_DISPLAY_CONFIDENCE:
        return ("NONE", best_prob)
    return (best_dir, best_prob)


def apply_blocked_direction_filter(
    probabilities: Dict[str, Any],
    open_directions: Optional[List[str]] = None,
    blocked_directions: Optional[List[str]] = None,
    allow_backtrack: bool = False,
) -> Tuple[str, float]:
    """벽으로 막힌 방향(blocked_directions)에 0.08 강한 페널티를 적용해 열린 길 중 최고 방향을 선택합니다."""
    scores: Dict[str, float] = {}
    for k, v in (probabilities or {}).items():
        d = _normalize_direction(k)
        if d == "NONE":
            continue
        scores[d] = max(scores.get(d, 0.0), _clamp_confidence(v))

    if not scores:
        return ("NONE", 0.0)

    open_set = {_normalize_direction(d) for d in (open_directions or []) if _normalize_direction(d) != "NONE"}
    blocked_set = {_normalize_direction(d) for d in (blocked_directions or []) if _normalize_direction(d) != "NONE"}
    if blocked_set and open_set and not allow_backtrack:
        for bd in blocked_set:
            if bd in scores and scores[bd] < 0.55:
                scores[bd] = scores[bd] * 0.08

    best_dir, best_prob = max(scores.items(), key=lambda kv: kv[1])
    if best_prob < MIN_DISPLAY_CONFIDENCE:
        return ("NONE", best_prob)
    return (best_dir, best_prob)

JEV_REASON_KO_MAP: Dict[str, str] = {
    "quest_marker": "퀘스트 마커 방향",
    "zone_exit": "구역 출구 방향",
    "unexplored": "미탐험 경로",
    "boss_or_poi": "보스·거점 방향",
    "none": "",
}

POE2_TOWN_ZONES: Tuple[str, ...] = (
    "클리어펠 야영지",
    "clearfell encampment",
    "아르듀라 카라반",
    "아르듀라 대상",
    "아르두라 카라반",
    "아르두라 대상",
    "ardura caravan",
    "the ardura caravan",
    "지구라트 야영지",
    "ziggurat encampment",
    "킹스마치",
    "kingsmarch",
    "지구라트 피난처",
    "ziggurat refuge",
    "the ziggurat refuge",
)

POE2_HIDEOUT_SUFFIXES: Tuple[str, ...] = (
    "은신처",
    "hideout",
)


def is_town_zone(zone_name: str) -> bool:
    """POE2 실제 마을·은신처 화이트리스트에 해당하는 구역만 True를 반환합니다 ('오검 마을' 등 사냥터는 False)."""
    low = " ".join((zone_name or "").strip().lower().split())
    if not low:
        return False
    if any(suf in low for suf in POE2_HIDEOUT_SUFFIXES):
        return True
    return any(town in low for town in POE2_TOWN_ZONES)


@dataclass
class DirectionResult:
    direction: str  # N, NE, E, SE, S, SW, W, NW, NONE
    confidence: float  # 0.0 ~ 1.0
    reason: str = ""
    provider: str = "jev"  # "jev" | "gemini"
    input_tokens: int = 0
    cost_usd: float = 0.0
    resolved_target: str = ""


def estimate_jev_remaining_hours(
    budget_usd: float,
    spent_usd: float,
    interval_sec: float,
    call_count: int = 0,
) -> float:
    """현재 예산·누적 사용액·호출 주기 기준으로 남은 Jev 사용 가능 시간(시간 단위)을 계산합니다."""
    remaining = max(0.0, float(budget_usd or 0.0) - max(0.0, float(spent_usd or 0.0)))
    if remaining <= 0.0:
        return 0.0
    if call_count > 0 and float(spent_usd or 0.0) > 0.0:
        avg_cost = float(spent_usd) / float(call_count)
    else:
        avg_cost = JEV_EST_TOKENS_STITCHED * JEV_INPUT_USD_PER_1M_TOKENS / 1_000_000.0
    calls_per_hour = 3600.0 / max(5.0, float(interval_sec or DEFAULT_INTERVAL_SEC))
    return remaining / max(1e-12, avg_cost * calls_per_hour)


def format_jev_budget_summary(
    budget_usd: float,
    total_spent_usd: float,
    interval_sec: float,
    call_count: int = 0,
    last_call_usd: float = 0.0,
    session_spent_usd: float = 0.0,
) -> str:
    """대시보드 상태 줄에 표시할 Jev 4항목(방금 1회 · 이번 실행 · 남은 잔액 · 예상 사용 가능 시간)을 포맷합니다."""
    total_spent = max(0.0, float(total_spent_usd or 0.0))
    last_call = max(0.0, float(last_call_usd or 0.0))
    session_spent = max(0.0, float(session_spent_usd or 0.0))
    remaining = max(0.0, float(budget_usd or 0.0) - total_spent)
    hours = estimate_jev_remaining_hours(budget_usd, total_spent, interval_sec, call_count=call_count)
    if hours >= 100.0:
        hours_str = f"약 {int(round(hours)):,}시간"
    else:
        hours_str = f"약 {hours:.1f}시간"
    return (
        f"💰 방금 ${last_call:.5f} · 이번 실행 ${session_spent:.4f} "
        f"· 남은 ${remaining:.4f} · {hours_str}"
    )


def format_jev_search_target(
    goal_type: str = "",
    goal_target: str = "",
    quest_hint: str = "",
    zone_name: str = "",
) -> str:
    """현재 Jev가 탐색 중인 목표(오브젝트·맵 입구·보스·퀘스트·미탐색 구역)를 한 줄 한글 문구로 포맷합니다."""
    def _clip(text: str, max_len: int) -> str:
        s = " ".join((text or "").split()).strip()
        if len(s) <= max_len:
            return s
        return s[: max(1, max_len - 1)].rstrip() + "…"

    gt = " ".join((goal_type or "").split()).strip()
    target = " ".join((goal_target or "").split()).strip()
    qh = " ".join((quest_hint or "").split()).strip()
    zn = " ".join((zone_name or "").split()).strip()

    if target:
        core = f"[{gt}] {target}" if gt else target
        if qh:
            t_norm = target.replace(" ", "")
            q_norm = qh.replace(" ", "")
            if t_norm not in q_norm and q_norm not in t_norm:
                core = f"{core} ({_clip(qh, 28)})"
        return f"🎯 찾는 대상: {core}"
    if qh:
        return f"🎯 찾는 대상: {_clip(qh, 48)}"
    if zn:
        return f"🎯 찾는 대상: {zn} 미탐색 구역 / 출구"
    return "🎯 찾는 대상: 현재 구역 퀘스트·출구 탐색 중"


def clamp_interval_sec(value: Any) -> int:
    """자동 판단 주기를 5~120초 범위로 안전하게 보정합니다 (기본 30초)."""
    try:
        sec = int(value)
    except (TypeError, ValueError):
        return DEFAULT_INTERVAL_SEC
    return max(MIN_INTERVAL_SEC, min(MAX_INTERVAL_SEC, sec))


def clamp_arrival_recall_sec(value: Any) -> int:
    """목적지 근처 도달 시 자동 재탐색 최소 딜레이를 1~60초 범위로 안전하게 보정합니다 (기본 5초)."""
    try:
        sec = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_ARRIVAL_RECALL_SEC
    return max(MIN_ARRIVAL_RECALL_SEC, min(MAX_ARRIVAL_RECALL_SEC, sec))


def clamp_min_confidence_pct(value: Any) -> int:
    """사용자 지정 최소 표시 확률(%)을 0~100 정수 범위로 안전하게 보정합니다 (기본 10%)."""
    try:
        if isinstance(value, bool):
            return DEFAULT_MIN_CONFIDENCE_PCT
        pct = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_MIN_CONFIDENCE_PCT
    return max(0, min(100, pct))


def should_display_direction(
    result: Optional[DirectionResult],
    min_confidence_pct: int = DEFAULT_MIN_CONFIDENCE_PCT,
) -> bool:
    """Jev/AI 방향 결과가 사용자 지정 최소 확률(%) 기준을 충족해 화면에 표시해야 하는지 판정합니다."""
    if result is None:
        return False
    norm_d = _normalize_direction(getattr(result, "direction", "NONE"))
    if norm_d == "NONE" or norm_d not in DIRECTION_ANGLES_DEG:
        return False
    threshold_pct = float(clamp_min_confidence_pct(min_confidence_pct))
    conf_pct = _clamp_confidence(getattr(result, "confidence", 0.0)) * 100.0
    return (conf_pct + 1e-9) >= threshold_pct


def resolve_typesafe_api_key(explicit_key: str = "") -> Tuple[str, str]:
    """TypeSafe(Jev) API 키를 UI 입력값 우선, 없으면 환경변수에서 자동 조회합니다.

    반환값: (api_key, source) — source는 "ui", "env", 또는 "" 입니다.
    키 원문은 절대 로그나 상태 메시지에 출력하지 않습니다.
    """
    direct = (explicit_key or "").strip()
    if direct:
        return direct, "ui"
    for env_name in TYPESAFE_ENV_KEYS:
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val, "env"
    return "", ""


def _normalize_direction(raw: Any) -> str:
    val = str(raw or "").strip().upper()
    return val if val in VALID_DIRECTIONS else "NONE"


def _clamp_confidence(raw: Any) -> float:
    try:
        c = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, c))


def extract_minimap_thumb(bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """우측 상단 미니맵 영역(x: 72~100%, y: 0~32%)을 64x64 그레이스케일 썸네일로 추출합니다."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return None
    mx0 = int(w * 0.72)
    my1 = max(32, int(h * 0.32))
    crop = bgr[0:my1, mx0:w]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def compute_minimap_motion(
    prev_thumb: Optional[np.ndarray],
    curr_thumb: Optional[np.ndarray],
) -> float:
    """직전 판단 시점과 현재 미니맵 64x64 썸네일의 평균 절댓값 차이(mean |curr - prev|)를 반환합니다."""
    if prev_thumb is None or curr_thumb is None:
        return 999.0
    if prev_thumb.shape != curr_thumb.shape:
        return 999.0
    diff = np.abs(curr_thumb.astype(np.float32) - prev_thumb.astype(np.float32))
    return float(np.mean(diff))


def prepare_nav_images(
    bgr: Optional[np.ndarray],
    stitched_map_bgr: Optional[np.ndarray] = None,
) -> Tuple[str, str]:
    """누적 전체 지도(512x512 Q85 단독) 또는 폴백용 POE2 전체 화면(768w Q75)+우상단 미니맵(384x384)을 base64 JPEG로 인코딩합니다."""
    has_valid_stitched = (
        stitched_map_bgr is not None
        and isinstance(stitched_map_bgr, np.ndarray)
        and stitched_map_bgr.ndim == 3
        and stitched_map_bgr.shape[0] >= 64
        and stitched_map_bgr.shape[1] >= 64
    )

    if has_valid_stitched:
        # 누적 매핑 지도가 있으면 게임 전체 화면 인코딩을 건너뛰어 CPU/메모리·전송량 절약
        if stitched_map_bgr.shape[0] != 512 or stitched_map_bgr.shape[1] != 512:
            minimap = cv2.resize(stitched_map_bgr, (512, 512), interpolation=cv2.INTER_AREA)
        else:
            minimap = stitched_map_bgr
        ok2, buf2 = cv2.imencode(".jpg", minimap, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok2:
            raise RuntimeError("누적 지도 JPEG 인코딩 실패")
        return "", base64.b64encode(buf2.tobytes()).decode("ascii")

    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        raise ValueError("유효한 BGR 이미지가 아닙니다.")
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        raise ValueError("이미지 크기가 너무 작습니다.")

    # 1) 폴백 모드: 전체 화면 768w 축소 (JPEG Q75, Jev 최소 치수 보장: 세로 >= 320px)
    if w > 768:
        scale = 768.0 / float(w)
        sh = max(320, int(round(h * scale)))
        screen_resized = cv2.resize(bgr, (768, sh), interpolation=cv2.INTER_AREA)
    else:
        sw = max(384, w)
        sh = max(320, h)
        screen_resized = (
            cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_CUBIC)
            if (sw != w or sh != h)
            else bgr
        )

    ok1, buf1 = cv2.imencode(".jpg", screen_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok1:
        raise RuntimeError("전체 화면 JPEG 인코딩 실패")
    screen_b64 = base64.b64encode(buf1.tobytes()).decode("ascii")

    # 2) 폴백 모드: 우상단 미니맵 크롭(384x384)
    mx0 = int(w * 0.72)
    my1 = max(32, int(h * 0.32))
    minimap = bgr[0:my1, mx0:w]
    minimap = cv2.resize(minimap, (384, 384), interpolation=cv2.INTER_CUBIC)

    ok2, buf2 = cv2.imencode(".jpg", minimap, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok2:
        raise RuntimeError("미니맵 JPEG 인코딩 실패")
    minimap_b64 = base64.b64encode(buf2.tobytes()).decode("ascii")

    return screen_b64, minimap_b64


def query_jev_direction(
    screen_jpg_b64: str,
    minimap_jpg_b64: str,
    zone_name: str,
    api_key: str,
    timeout_sec: float = 15.0,
    active_quest: str = "",
    has_stitched_map: bool = False,
    goal_type: str = "",
    goal_target: str = "",
    discovered_portals: str = "",
    layout_hint: str = "",
    previous_direction: str = "NONE",
    open_directions: Optional[List[str]] = None,
    blocked_directions: Optional[List[str]] = None,
    exploration_context: str = "",
) -> DirectionResult:
    """TypeSafe Jev System One API(POST /v1/systemone)로 8방향 Choice 판단을 수행합니다."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("TypeSafe API 키가 비어 있습니다.")

    state_obj: Dict[str, Any] = {
        "zone_name": zone_name or "알 수 없는 구역",
        "minimap_image": "poe2-minimap",
    }
    if not has_stitched_map:
        state_obj["screen_image"] = "poe2-screen"
    if (active_quest or "").strip():
        state_obj["active_quest"] = active_quest.strip()
    if (goal_type or "").strip():
        state_obj["goal_type"] = goal_type.strip()
    if (goal_target or "").strip():
        state_obj["goal_target"] = goal_target.strip()
    if (discovered_portals or "").strip():
        state_obj["discovered_portals"] = discovered_portals.strip()
    if (layout_hint or "").strip():
        state_obj["layout_hint"] = layout_hint.strip()
    prev_dir_norm = _normalize_direction(previous_direction)
    allow_backtrack = "되돌아가기" in (goal_target or "")
    if prev_dir_norm != "NONE":
        state_obj["previous_direction"] = prev_dir_norm
    clean_open = [_normalize_direction(d) for d in (open_directions or []) if _normalize_direction(d) != "NONE"]
    clean_blocked = [_normalize_direction(d) for d in (blocked_directions or []) if _normalize_direction(d) != "NONE"]
    if clean_open:
        state_obj["open_directions"] = clean_open
    if clean_blocked:
        state_obj["blocked_directions"] = clean_blocked
    if (exploration_context or "").strip():
        state_obj["exploration_context"] = exploration_context.strip()

    if has_stitched_map:
        dir_instructions = (
            "Inspect ONLY the single accumulated stitched full map `minimap_image` from Path of Exile 2 "
            "(current area: `zone_name`, active quest: `active_quest`, current goal: `goal_type` / `goal_target`, "
            "discovered portals: `discovered_portals`, layout hint: `layout_hint` if provided). "
            "Legend in `minimap_image` (real POE2 minimap mosaic): "
            "dark charcoal-gray floor = already-explored walkable corridor, "
            "black area BEYOND lavender/purple lines = IMPASSABLE solid wall or cliff (NEVER choose this!), "
            "black area BEYOND bright glowing cyan lines/arcs = UNEXPLORED walkable passage you can still enter (MUST prioritize moving toward these bright cyan arcs!), "
            "orange square/doorway icon (if visible) = zone entrance/portal, "
            "red/yellow crosshair = current player position, N/E/S/W = compass directions. "
            "Navigation rules: "
            "(0) TOP PRIORITY — VISIBLE QUEST LABELS & ICONS: If Korean place labels already visible on `minimap_image` "
            "(e.g. `우나의 집`, `사냥터`, `으스스한 덩굴`, `붉은 계곡`), orange zone doorway icons, or yellow/gold quest icons "
            "match or relate to `active_quest` or `goal_target`, ALWAYS choose the direction toward that visible label/icon as #1 priority over distant unexplored fog! "
            "(1) CRITICAL — distinguish impassable vs unexplored: lavender line + black behind it = DEAD END / WALL (blocked); bright cyan arc + black behind it = OPEN UNEXPLORED PASSAGE. "
            "NEVER choose any direction listed in `blocked_directions`; whenever `open_directions` is non-empty, STRONGLY prioritize choosing one of the listed `open_directions` where bright cyan fog-of-war arcs lead into the unexplored black area beyond them. "
            "(2) Do NOT pick a direction that stays only inside already-explored gray floor unless backtracking; extend toward the bright cyan fog-of-war boundary into unseen territory! "
            "(3) If `goal_type`/`goal_target` is a zone entrance, waypoint exit, or backtracking (`맵 입구`, `경유지 출구`, `되돌아가기`) "
            "and `discovered_portals` already lists a matching exit direction, prioritize moving toward that exit (or toward an unexplored cyan arc if not yet found). "
            "(4) If `goal_type`/`goal_target` is a monster/boss (`몬스터·보스`) or interactable object (`오브젝트`), "
            "avoid backtracking into already-explored gray floor and prioritize bright cyan fog-of-war arcs and `layout_hint`. "
            "Ignore optional side bosses with no main quest requirement or permanent reward (passive points, spirit, resistance, life, ascendancy) and prioritize the next main zone exit instead. "
            "(5) Unless `goal_target` explicitly says `되돌아가기`, do NOT reverse 180 degrees opposite to `previous_direction` "
            "(already-explored path); prefer an unexplored cyan-arc direction instead. "
            "(6) ENTRY START vs NEW EXIT: NEVER backtrack toward the entry `START` marker/entrance listed in `exploration_context` "
            "(unless `goal_target` explicitly says `되돌아가기`); prioritize newly detected orange exit doorways and top unexplored fog-ratio directions! "
            "Choose the single best 8-way compass direction from the current crosshair. "
            "Choose NONE only if the map is nearly empty or no clear open path exists."
        )
        reason_instructions = (
            "What is the primary map cue in `minimap_image` supporting the best movement direction?"
        )
        assets_obj: Dict[str, Any] = {
            "poe2-minimap": {
                "type": "image",
                "format": "jpeg",
                "data_base64": minimap_jpg_b64,
            },
        }
    else:
        dir_instructions = (
            "Inspect `screen_image` and the top-right `minimap_image` from Path of Exile 2 "
            "(current area: `zone_name`, current objective: `active_quest` if provided). "
            "Choose the single best 8-way compass direction the player should move next to reach "
            "the active quest objective, quest marker, zone exit, or unexplored corridor. "
            "Choose NONE if a full-screen menu/loading/town UI is open or no clear direction exists."
        )
        reason_instructions = (
            "What is the primary visual cue in `minimap_image` and `screen_image` supporting "
            "the best movement direction?"
        )
        assets_obj = {
            "poe2-screen": {
                "type": "image",
                "format": "jpeg",
                "data_base64": screen_jpg_b64,
            },
            "poe2-minimap": {
                "type": "image",
                "format": "jpeg",
                "data_base64": minimap_jpg_b64,
            },
        }

    payload: Dict[str, Any] = {
        "model": TYPESAFE_DEFAULT_MODEL,
        "state": state_obj,
        "assets": assets_obj,
        "questions": {
            "best_direction": {
                "type": "choice",
                "instructions": dir_instructions,
                "criteria": {
                    "N": "North (straight up on map)",
                    "NE": "Northeast (up-right)",
                    "E": "East (straight right)",
                    "SE": "Southeast (down-right)",
                    "S": "South (straight down)",
                    "SW": "Southwest (down-left)",
                    "W": "West (straight left)",
                    "NW": "Northwest (up-left)",
                    "NONE": "Empty/unclear map, menu, loading screen, or town UI",
                },
            },
            "reason_category": {
                "type": "choice",
                "instructions": reason_instructions,
                "criteria": {
                    "quest_marker": "Quest icon or yellow/orange objective marker on the minimap",
                    "zone_exit": "Zone transition, doorway, bridge, or area exit path",
                    "unexplored": "Unexplored fog-of-war corridor or open walkable path",
                    "boss_or_poi": "Boss arena, checkpoint, or point of interest",
                    "none": "No clear navigation cue",
                },
            },
        },
    }

    req = urllib.request.Request(
        TYPESAFE_SYSTEMONE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {clean_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "TypeSafe-Danger-Zone-Images": "true",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    answers = data.get("answers") or {}
    dir_ans = answers.get("best_direction") or {}
    direction = _normalize_direction(dir_ans.get("choice"))
    confidence = _clamp_confidence(dir_ans.get("confidence"))
    probs = dir_ans.get("probabilities") if isinstance(dir_ans.get("probabilities"), dict) else {}
    if confidence == 0.0 and probs:
        confidence = _clamp_confidence(probs.get(direction, 0.0))

    # 1) 막힌 길 하드 가드: blocked_directions에 페널티(×0.08)를 적용해 막힌 길 오선택 차단
    if probs and clean_blocked and clean_open and not allow_backtrack:
        filt_dir, filt_prob = apply_blocked_direction_filter(
            probs,
            open_directions=clean_open,
            blocked_directions=clean_blocked,
            allow_backtrack=allow_backtrack,
        )
        if filt_dir != "NONE" and filt_prob >= MIN_DISPLAY_CONFIDENCE:
            direction = filt_dir
            confidence = filt_prob

    # 2) NONE이 1위이거나 신뢰도가 10% 미만, 또는 직전 방향과 180도 핑퐁 가능성이 있으면 anti-oscillation 적용
    if probs:
        if (
            direction == "NONE"
            or confidence < MIN_DISPLAY_CONFIDENCE
            or (prev_dir_norm != "NONE" and not allow_backtrack and direction == OPPOSITE_DIR.get(prev_dir_norm, ""))
        ):
            # 막힌 길 페널티가 반영된 확률 맵 위에서 anti-oscillation 수행
            adj_probs = dict(probs)
            if clean_blocked and clean_open and not allow_backtrack:
                for bd in clean_blocked:
                    if bd in adj_probs:
                        adj_probs[bd] = _clamp_confidence(adj_probs[bd]) * 0.08
            adj_dir, adj_prob = apply_anti_oscillation(
                adj_probs,
                prev_direction=prev_dir_norm,
                allow_backtrack=allow_backtrack,
            )
            if adj_dir != "NONE" and adj_prob >= MIN_DISPLAY_CONFIDENCE:
                direction = adj_dir
                confidence = adj_prob

    reason_ans = answers.get("reason_category") or {}
    reason_key = str(reason_ans.get("choice") or "none").strip().lower()
    reason = JEV_REASON_KO_MAP.get(reason_key, "")

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    raw_tokens = (
        usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or usage.get("total_tokens")
    )
    try:
        input_tokens = int(raw_tokens) if raw_tokens is not None else 0
    except (TypeError, ValueError):
        input_tokens = 0
    if input_tokens <= 0:
        input_tokens = JEV_EST_TOKENS_STITCHED if has_stitched_map else JEV_EST_TOKENS_DUAL

    raw_cost = data.get("cost_usd")
    if raw_cost is None and isinstance(usage, dict):
        raw_cost = usage.get("cost_usd")
    try:
        cost_usd = float(raw_cost) if raw_cost is not None else -1.0
    except (TypeError, ValueError):
        cost_usd = -1.0
    if cost_usd < 0.0:
        cost_usd = float(input_tokens) * JEV_INPUT_USD_PER_1M_TOKENS / 1_000_000.0

    return DirectionResult(
        direction=direction,
        confidence=confidence,
        reason=reason,
        provider="jev",
        input_tokens=input_tokens,
        cost_usd=cost_usd,
    )


def query_gemini_vision_direction(
    screen_jpg_b64: str,
    minimap_jpg_b64: str,
    zone_name: str,
    api_key: str,
    timeout_sec: float = 20.0,
    active_quest: str = "",
    has_stitched_map: bool = False,
    goal_type: str = "",
    goal_target: str = "",
    discovered_portals: str = "",
    layout_hint: str = "",
    previous_direction: str = "NONE",
    open_directions: Optional[List[str]] = None,
    blocked_directions: Optional[List[str]] = None,
    exploration_context: str = "",
    model: str = GEMINI_VISION_MODEL,
    quest_panel_jpg_b64: str = "",
) -> DirectionResult:
    """Vertex AI Express(AQ.) 또는 Google AI Studio(AIza) Gemini 비전 API로 8방향 + 자율 목표 JSON 판단을 수행합니다."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Google AI Studio / Vertex AI API 키가 비어 있습니다.")

    ctx_bits = []
    if (active_quest or "").strip():
        ctx_bits.append(f"현재 활성 퀘스트 전체 목록: {active_quest.strip()}")
    if (goal_type or "").strip() or (goal_target or "").strip():
        ctx_bits.append(f"참고 목표: {(goal_type or '').strip()} / {(goal_target or '').strip()}".strip(" /"))
    if (discovered_portals or "").strip():
        ctx_bits.append(f"발견된 맵 입구(주황 사각 마커): {discovered_portals.strip()}")
    if (layout_hint or "").strip():
        ctx_bits.append(f"지형 힌트: {layout_hint.strip()}")
    if (exploration_context or "").strip():
        ctx_bits.append(f"탐험 요약: {exploration_context.strip()}")
    clean_open = [_normalize_direction(d) for d in (open_directions or []) if _normalize_direction(d) != "NONE"]
    clean_blocked = [_normalize_direction(d) for d in (blocked_directions or []) if _normalize_direction(d) != "NONE"]
    if clean_open:
        ctx_bits.append(f"열린 미탐색 방향: {', '.join(clean_open)}")
    if clean_blocked:
        ctx_bits.append(f"벽으로 막힌 방향: {', '.join(clean_blocked)}")
    quest_clause = (" " + " · ".join(ctx_bits) + ".") if ctx_bits else ""

    has_quest_panel = bool((quest_panel_jpg_b64 or "").strip())
    has_screen = bool((screen_jpg_b64 or "").strip())

    quest_self_rule = (
        "자율 퀘스트 우선순위 규칙(매우 중요!): "
        "전달된 현재 활성 퀘스트 전체 목록과 현재 구역명을 스스로 비교·분석해 이 맵에서 지금 가장 먼저 찾아야 할 대상을 결정하고 JSON의 `target` 필드에 짧게 적으세요(예: `의식 제단`, `오검 마을 입구`, `처형자`). "
        "우선순위: ① 현재 맵 내부 목표(의식 제단 정화, 보스/몬스터 처치, 퀘스트 오브젝트 회수) → ② 현재 맵에서 연결된 다음 퀘스트 구역 입구 → ③ 마을 복귀/NPC 보고. "
        "단, 메인 퀘스트 필수 보스나 영구 보상(패시브 포인트·정신력·저항·생명력·전직 해금)이 없는 보상 없는 선택 보스는 무시하고 다음 메인 구역 출구를 우선 안내하세요. "
    )
    if has_quest_panel:
        quest_self_rule += (
            "이미지 1은 누적 미니맵, 이미지 2는 현재 화면 우측에 떠 있는 실제 퀘스트 목록입니다. "
            "이미지 2에서 금색으로 강조(하이라이트)된 현재 구역 퀘스트와 모든 퀘스트 문구를 직접 읽고 "
            "현재 구역에서 가장 먼저 찾아야 할 대상을 스스로 판단해 `target`과 `direction`을 반환하세요. "
        )

    if has_stitched_map or not has_screen:
        prompt = (
            f"Path of Exile 2 현재 구역({zone_name or '미상'})의 원본 미니맵 모자이크 누적 지도입니다.{quest_clause} "
            f"{quest_self_rule}"
            "지도 범례(중요!): 어두운 회색 바닥=이미 밝혀진 걸어갈 수 있는 길, "
            "연보라색 선 너머 검정 영역=갈 수 없는 막힌 벽·절벽(절대 선택 금지!), "
            "밝은 하늘색 둥근 선(호) 너머 검정 영역=아직 보이진 않지만 더 갈 수 있는 미탐색 통로(반드시 이 밝은 하늘색 호가 열린 방향으로 진행!), "
            "빨강/노랑 십자=현재 캐릭터 위치, N/E/S/W=방위. "
            "탐색 규칙: (0) 최우선 — 지도 이미지 위에 이미 보이는 한글 지명 라벨(예: `우나의 집`, `사냥터`, `으스스한 덩굴`, `붉은 계곡`), 주황색 구역 문 아이콘, 노란/황금색 퀘스트 아이콘이 현재 퀘스트·목표와 일치하면 멀리 있는 미탐색 안개보다 그 방향을 1순위로 선택하세요! "
            "(1) 이미 밝혀진 회색 바닥 안에서만 고르지 말고, 밝은 하늘색 둥근 안개 호 너머의 미탐색 검정 영역으로 뻗어 나가는 방향을 최우선 선택하세요. `열린 미탐색 방향` 목록이 주어지면 반드시 그중 하나를 우선 선택하세요. "
            "(2) 연보라색 벽선으로 막힌 방향은 절대 선택하지 마세요. "
            "(3) 진입 시작 입구(START)로 되돌아가지 말고, 새로 감지된 주황색 출구와 미탐색 안개량 상위 방향을 우선 선택하세요. "
            "최적의 8방향(N, NE, E, SE, S, SW, W, NW) 하나를 고르고, 지도가 거의 비어 있을 때만 NONE을 반환하세요. "
            "reason은 12자 이내 짧은 한국어 한 줄로, target은 지금 찾는 핵심 대상명(15자 이내)으로 적으세요."
        )
        parts: list[Dict[str, Any]] = [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": minimap_jpg_b64}},
        ]
        if has_quest_panel:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": quest_panel_jpg_b64}})
    else:
        prompt = (
            f"Path of Exile 2 현재 구역({zone_name or '미상'})의 전체 화면과 우상단 미니맵 이미지입니다.{quest_clause} "
            f"{quest_self_rule}"
            "퀘스트 목표·마커, 다음 구역 출구, 미탐험 통로를 보고 지금 이동할 최적의 8방향(N, NE, E, SE, S, SW, W, NW)을 고르세요. "
            "메뉴·로딩·마을 UI이거나 방향을 알 수 없으면 NONE을 반환하세요. "
            "reason은 12자 이내 짧은 한국어 한 줄로, target은 지금 찾는 핵심 대상명(15자 이내)으로 적으세요."
        )
        parts = [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": screen_jpg_b64}},
            {"inline_data": {"mime_type": "image/jpeg", "data": minimap_jpg_b64}},
        ]
        if has_quest_panel:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": quest_panel_jpg_b64}})

    clean_model = (model or GEMINI_VISION_MODEL).strip() or GEMINI_VISION_MODEL
    gen_config: Dict[str, Any] = {
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "direction": {"type": "STRING", "enum": list(VALID_DIRECTIONS)},
                "confidence": {"type": "NUMBER"},
                "reason": {"type": "STRING"},
                "target": {"type": "STRING"},
            },
            "required": ["direction", "confidence", "reason"],
        },
        "temperature": 0.1,
    }
    # gemini-flash-lite-latest는 thinkingConfig 전달 시 HTTP 400을 반환하므로 lite가 아닐 때만 포함
    if "lite" not in clean_model.lower():
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    payload: Dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": parts,
            }
        ],
        "generationConfig": gen_config,
    }

    url = build_gemini_vision_endpoint(clean_model, clean_key)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    text_out = ""
    for cand in candidates:
        c_parts = (cand.get("content") or {}).get("parts") or []
        for part in c_parts:
            if isinstance(part.get("text"), str) and part["text"].strip():
                text_out = part["text"].strip()
                break
        if text_out:
            break

    parsed = json.loads(text_out) if text_out else {}
    direction = _normalize_direction(parsed.get("direction"))
    confidence = _clamp_confidence(parsed.get("confidence"))
    reason = str(parsed.get("reason") or "").strip()[:30]
    resolved_target = str(parsed.get("target") or "").strip()[:40]

    allow_backtrack = "되돌아가기" in (goal_target or "") or "되돌아가기" in (active_quest or "")
    prev_dir_norm = _normalize_direction(previous_direction)
    if direction != "NONE" and confidence > 0.0:
        syn_probs: Dict[str, float] = {direction: confidence}
        if clean_blocked and clean_open and not allow_backtrack and direction in clean_blocked and confidence < 0.55:
            direction, confidence = apply_blocked_direction_filter(
                syn_probs,
                open_directions=clean_open,
                blocked_directions=clean_blocked,
                allow_backtrack=allow_backtrack,
            )
        if prev_dir_norm != "NONE" and not allow_backtrack and direction == OPPOSITE_DIR.get(prev_dir_norm, ""):
            direction, confidence = apply_anti_oscillation(
                {direction: confidence},
                prev_direction=prev_dir_norm,
                allow_backtrack=allow_backtrack,
            )

    usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    cand_tokens = int(usage.get("candidatesTokenCount") or 0)
    in_price, out_price = GEMINI_PRICING_PER_1M.get(clean_model, (0.30, 2.50))
    cost_usd = (prompt_tokens * in_price + cand_tokens * out_price) / 1_000_000.0

    return DirectionResult(
        direction=direction,
        confidence=confidence,
        reason=reason,
        provider="gemini",
        input_tokens=prompt_tokens,
        cost_usd=cost_usd,
        resolved_target=resolved_target,
    )


class AiDirectionEngine:
    """백그라운드 스레드에서 중복 호출을 막으며 Jev/Gemini 8방향 판단을 수행하는 엔진."""

    def __init__(
        self,
        enabled: bool = False,
        interval_sec: int = DEFAULT_INTERVAL_SEC,
        typesafe_api_key: str = "",
        gemini_api_key: str = "",
        on_result: Optional[Callable[[DirectionResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        provider_mode: str = "jev",
        arrival_recall_sec: int = DEFAULT_ARRIVAL_RECALL_SEC,
    ) -> None:
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._interval_sec = clamp_interval_sec(interval_sec)
        self._arrival_recall_sec = clamp_arrival_recall_sec(arrival_recall_sec)
        self._typesafe_api_key = (typesafe_api_key or "").strip()
        self._gemini_api_key = (gemini_api_key or "").strip()
        self._provider_mode = normalize_ai_nav_provider(provider_mode, default="jev")
        self._on_result = on_result
        self._on_status = on_status
        self._in_flight = False
        self._stopped = False
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._last_minimap_thumb: Optional[np.ndarray] = None
        self._last_zone_name: Optional[str] = None
        self._last_direction: str = "NONE"
        self._minimap_motion_threshold: float = MINIMAP_MOTION_THRESHOLD
        self._last_req_ts: float = 0.0
        self._stationary_paused: bool = False
        self._last_search_target: str = ""
        self._min_confidence_pct: int = DEFAULT_MIN_CONFIDENCE_PCT

    @property
    def min_confidence_pct(self) -> int:
        with self._lock:
            return self._min_confidence_pct

    @property
    def min_confidence(self) -> float:
        with self._lock:
            return float(self._min_confidence_pct) / 100.0

    @property
    def last_search_target(self) -> str:
        with self._lock:
            return self._last_search_target

    def get_search_target_text(
        self,
        goal_type: str = "",
        goal_target: str = "",
        quest_hint: str = "",
        zone_name: str = "",
    ) -> str:
        """현재 Jev가 찾고 있는 대상 문구를 반환합니다(인자가 주어지면 즉시 포맷, 없으면 마지막 호출 기준)."""
        if any((goal_type or "").strip() or (goal_target or "").strip() or (quest_hint or "").strip() or (zone_name or "").strip() for _ in (0,)):
            return format_jev_search_target(
                goal_type=goal_type,
                goal_target=goal_target,
                quest_hint=quest_hint,
                zone_name=zone_name,
            )
        with self._lock:
            cached = self._last_search_target
        return cached if cached else format_jev_search_target()

    def stop(self) -> None:
        """엔진을 중지해 이후 백그라운드 결과 콜백이 발행되지 않도록 막습니다."""
        with self._lock:
            self._stopped = True
            self._enabled = False

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def interval_sec(self) -> int:
        with self._lock:
            return self._interval_sec

    @property
    def arrival_recall_sec(self) -> int:
        with self._lock:
            return self._arrival_recall_sec

    @property
    def provider_mode(self) -> str:
        with self._lock:
            return self._provider_mode

    def set_config(
        self,
        enabled: bool,
        interval_sec: int,
        typesafe_api_key: str,
        gemini_api_key: str,
        min_confidence_pct: Optional[int] = None,
        provider_mode: Optional[str] = None,
        arrival_recall_sec: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._interval_sec = clamp_interval_sec(interval_sec)
            self._typesafe_api_key = (typesafe_api_key or "").strip()
            self._gemini_api_key = (gemini_api_key or "").strip()
            if min_confidence_pct is not None:
                self._min_confidence_pct = clamp_min_confidence_pct(min_confidence_pct)
            if provider_mode is not None:
                self._provider_mode = normalize_ai_nav_provider(provider_mode, default=self._provider_mode)
            if arrival_recall_sec is not None:
                self._arrival_recall_sec = clamp_arrival_recall_sec(arrival_recall_sec)
            if not self._enabled:
                self._stationary_paused = False

    def get_next_call_status(self, now: Optional[float] = None) -> Tuple[str, Optional[int]]:
        """다음 Jev/AI 탐색까지 남은 시간과 상태 문구 `(label, remaining_sec)`를 반환합니다."""
        now_ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._in_flight:
                return (f"🔄 {get_ai_nav_provider_display_name(self._provider_mode)} 분석 중...", 0)
            if not self._enabled:
                return ("⏸ 자동 탐색 꺼짐", None)
            interval = float(self._interval_sec)
            last_ts = self._last_req_ts
            paused = self._stationary_paused
        if last_ts > 0.0:
            rem_f = max(0.0, interval - (now_ts - last_ts))
            rem = int(math.ceil(rem_f))
        else:
            rem = 0
        if paused and rem == 0:
            return ("⏸ 이동 대기 중 (움직이면 즉시 탐색)", 0)
        return (f"⏳ 다음 탐색: {rem}초", rem)

    def _emit_status(self, message: str) -> None:
        cb = self._on_status
        if cb is not None:
            try:
                cb(message)
            except Exception:
                pass

    def _emit_result(self, result: DirectionResult) -> None:
        cb = self._on_result
        if cb is not None:
            try:
                cb(result)
            except Exception:
                pass

    def request_judge(
        self,
        bgr: np.ndarray,
        zone_name: str = "",
        force: bool = False,
        active_quest: str = "",
        stitched_map_bgr: Optional[np.ndarray] = None,
        goal_type: str = "",
        goal_target: str = "",
        discovered_portals: str = "",
        layout_hint: str = "",
        open_directions: Optional[List[str]] = None,
        blocked_directions: Optional[List[str]] = None,
        exploration_context: str = "",
        near_target: bool = False,
        now: Optional[float] = None,
    ) -> bool:
        """비동기 8방향 AI 판단을 요청합니다.

        자동 주기 호출(force=False)에서 같은 구역이고 미니맵 지형 변화가 임계값 미만이면
        API 호출을 생략하고 기존 화살표를 그대로 유지한 채 False를 반환합니다.
        목적지 근처 도달(near_target=True) 시 arrival_recall_sec(기본 5초) 이상 경과했으면 즉시 재호출합니다.
        """
        curr_thumb = extract_minimap_thumb(bgr)
        stationary_skip = False
        now_ts = time.monotonic() if now is None else float(now)

        with self._lock:
            if self._stopped or self._in_flight:
                return False
            if not force and not self._enabled:
                return False
            explicit_ts = self._typesafe_api_key
            gemini_key = self._gemini_api_key
            ts_key, ts_src = resolve_typesafe_api_key(explicit_ts)
            if not ts_key and not gemini_key:
                return False
            # 목적지 근처 도달 자동 재호출: 최소 딜레이(arrival_recall_sec) 미만이면 연타 차단
            if near_target and not force:
                if self._last_req_ts > 0.0 and (now_ts - self._last_req_ts) < float(self._arrival_recall_sec):
                    return False
                self._in_flight = True
                self._stationary_paused = False
                self._last_req_ts = now_ts
                self._last_search_target = format_jev_search_target(
                    goal_type=goal_type,
                    goal_target=goal_target,
                    quest_hint=active_quest,
                    zone_name=zone_name,
                )
                self._idle_event.clear()
            # 캐릭터 위치(미니맵) 불변 시 불필요한 API 호출 차단 + 기존 화살표 유지
            elif (
                not force
                and self._last_minimap_thumb is not None
                and zone_name == self._last_zone_name
                and curr_thumb is not None
                and compute_minimap_motion(self._last_minimap_thumb, curr_thumb) < self._minimap_motion_threshold
            ):
                stationary_skip = True
                self._stationary_paused = True
            else:
                self._in_flight = True
                self._stationary_paused = False
                self._last_req_ts = now_ts
                self._last_search_target = format_jev_search_target(
                    goal_type=goal_type,
                    goal_target=goal_target,
                    quest_hint=active_quest,
                    zone_name=zone_name,
                )
                self._idle_event.clear()

        if stationary_skip:
            self._emit_status("⏸ 위치 변동 없음 · 대기 중 (이동 시 재개)")
            return False

        frame_copy = bgr.copy()
        stitched_copy = stitched_map_bgr.copy() if isinstance(stitched_map_bgr, np.ndarray) else None
        use_stitched = stitched_copy is not None

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                self._emit_status("🧭 AI 방향 분석 중...")
                screen_b64, minimap_b64 = prepare_nav_images(frame_copy, stitched_map_bgr=stitched_copy)
                result: Optional[DirectionResult] = None
                last_err = ""

                with self._lock:
                    prev_dir_for_req = self._last_direction if zone_name == self._last_zone_name else "NONE"
                    active_provider_mode = self._provider_mode

                def _call_jev() -> Optional[DirectionResult]:
                    nonlocal last_err
                    if not ts_key:
                        return None
                    try:
                        return query_jev_direction(
                            screen_b64,
                            minimap_b64,
                            zone_name,
                            ts_key,
                            active_quest=active_quest,
                            has_stitched_map=use_stitched,
                            goal_type=goal_type,
                            goal_target=goal_target,
                            discovered_portals=discovered_portals,
                            layout_hint=layout_hint,
                            previous_direction=prev_dir_for_req,
                            open_directions=open_directions,
                            blocked_directions=blocked_directions,
                            exploration_context=exploration_context,
                        )
                    except Exception as exc:
                        last_err = f"Jev {type(exc).__name__}"
                        return None

                def _call_gemini(model_name: str) -> Optional[DirectionResult]:
                    nonlocal last_err
                    if not gemini_key:
                        return None
                    try:
                        quest_panel_b64 = extract_quest_panel_jpg_b64(frame_copy)
                        return query_gemini_vision_direction(
                            screen_b64,
                            minimap_b64,
                            zone_name,
                            gemini_key,
                            active_quest=active_quest,
                            has_stitched_map=use_stitched,
                            goal_type=goal_type,
                            goal_target=goal_target,
                            discovered_portals=discovered_portals,
                            layout_hint=layout_hint,
                            previous_direction=prev_dir_for_req,
                            open_directions=open_directions,
                            blocked_directions=blocked_directions,
                            exploration_context=exploration_context,
                            model=model_name,
                            quest_panel_jpg_b64=quest_panel_b64,
                        )
                    except Exception as exc:
                        last_err = f"Gemini {type(exc).__name__}"
                        return None

                if active_provider_mode in ("gemini_flash", "gemini_flash_lite"):
                    gemini_model = (
                        GEMINI_VISION_LITE_MODEL
                        if active_provider_mode == "gemini_flash_lite"
                        else GEMINI_VISION_MODEL
                    )
                    result = _call_gemini(gemini_model)
                    if result is None:
                        result = _call_jev()
                else:
                    result = _call_jev()
                    if result is None:
                        result = _call_gemini(GEMINI_VISION_MODEL)

                with self._lock:
                    if self._stopped:
                        return
                    # 판단 성공 시점의 미니맵·구역·진행 방향을 기준점으로 저장 (구역 변경 시 직전 방향 리셋)
                    if result is not None:
                        if zone_name != self._last_zone_name:
                            self._last_direction = "NONE"
                        if curr_thumb is not None:
                            self._last_minimap_thumb = curr_thumb
                            self._last_zone_name = zone_name
                        if result.direction != "NONE" and result.confidence >= MIN_DISPLAY_CONFIDENCE:
                            self._last_direction = result.direction

                elapsed = time.monotonic() - t0
                if result is not None:
                    self._emit_result(result)
                    if result.direction == "NONE" or result.confidence < MIN_DISPLAY_CONFIDENCE:
                        self._emit_status(
                            f"🧭 판단 유보 ({result.provider.upper()} · {int(round(result.confidence * 100))}% · {elapsed:.2f}초)"
                        )
                    else:
                        ko = DIRECTION_KO_LABELS.get(result.direction, result.direction)
                        arr = DIRECTION_ARROWS.get(result.direction, "")
                        pct = int(round(result.confidence * 100))
                        src_tag = "Jev" if result.provider == "jev" else "Gemini"
                        self._emit_status(f"🧭 {arr} {ko} {pct}% ({src_tag} · {elapsed:.2f}초)")
                else:
                    self._emit_status(f"⚠ AI 방향 분석 실패 ({last_err or '오류'})")
            finally:
                with self._lock:
                    self._in_flight = False
                    self._last_req_ts = time.monotonic()
                self._idle_event.set()

        threading.Thread(target=_worker, name="AiDirectionWorker", daemon=True).start()
        return True

    def wait_until_idle(self, timeout_sec: float = 5.0) -> bool:
        return self._idle_event.wait(timeout=timeout_sec)


def compute_direction_label_rect(
    cx: float,
    cy: float,
    radius: float,
    angle_deg: float,
    text_w: float,
    text_h: float,
    canvas_w: float,
    canvas_h: float,
) -> Tuple[float, float, float, float]:
    """화살표(ax±12, ay±12)와 단 1px도 겹치지 않는 방향·확률 라벨 사각형 (left, top, right, bottom)을 계산합니다."""
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    arrow_pad = 15.0
    gap = 8.0
    proj_half = abs(ca) * (text_w * 0.5) + abs(sa) * (text_h * 0.5)
    label_r = float(radius) + arrow_pad + gap + proj_half

    lcx = float(cx) + ca * label_r
    lcy = float(cy) + sa * label_r
    margin = 4.0
    left = max(margin, min(float(canvas_w) - float(text_w) - margin, lcx - float(text_w) * 0.5))
    top = max(margin, min(float(canvas_h) - float(text_h) - margin, lcy - float(text_h) * 0.5))
    return (left, top, left + float(text_w), top + float(text_h))


class AiDirectionOverlay(QtWidgets.QWidget):
    """궤도 원·배경 박스 없이 슬림 반투명 셰브론 화살표 + 작은 방향 텍스트만 표시하는 클릭 통과 오버레이."""

    OVERLAY_SIZE = 320

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2 AI 8방향 안내")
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
        self.resize(self.OVERLAY_SIZE, self.OVERLAY_SIZE)

        self._result: Optional[DirectionResult] = None
        self._live_angle_deg: Optional[float] = None
        self._pulse_phase: float = 0.0
        self._pulse_timer = QtCore.QTimer(self)
        self._pulse_timer.timeout.connect(self._tick_pulse)
        self._pulse_timer.start(70)

    @property
    def current_direction(self) -> str:
        return self._result.direction if self._result is not None else "NONE"

    def _tick_pulse(self) -> None:
        if self.isVisible():
            self._pulse_phase = (self._pulse_phase + 0.14) % (2.0 * math.pi)
            self.update()

    def sync_to_poe_client_rect(self, left: int, top: int, right: int, bottom: int) -> None:
        """POE2 클라이언트 화면 중앙(캐릭터 주변)에 오버레이를 물리 좌표로 배치합니다."""
        cw = right - left
        ch = bottom - top
        if cw < 200 or ch < 150:
            return
        cx = int(round(left + cw * 0.50))
        cy = int(round(top + ch * 0.48))
        x = cx - self.OVERLAY_SIZE // 2
        y = cy - self.OVERLAY_SIZE // 2

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)
        set_window_no_activate(hwnd)
        set_exclude_from_capture(hwnd, True)

        cur = get_window_rect_physical(hwnd)
        target = (x, y, x + self.OVERLAY_SIZE, y + self.OVERLAY_SIZE)
        if cur != target:
            if not set_window_rect_physical(hwnd, x, y, self.OVERLAY_SIZE, self.OVERLAY_SIZE):
                self.setGeometry(x, y, self.OVERLAY_SIZE, self.OVERLAY_SIZE)

    def set_min_confidence_pct(self, pct: int) -> None:
        """오버레이 화살표 최소 표시 확률(%) 기준을 갱신합니다."""
        self._min_confidence_pct = clamp_min_confidence_pct(pct)
        if not should_display_direction(self._result, self._min_confidence_pct):
            if self.isVisible():
                self.hide()

    def set_result(self, result: Optional[DirectionResult]) -> None:
        """판단 결과만 갱신합니다. NONE 또는 설정된 최소 확률 기준 미만이면 자동으로 숨깁니다."""
        self._result = result
        self._live_angle_deg = None
        min_pct = getattr(self, "_min_confidence_pct", DEFAULT_MIN_CONFIDENCE_PCT)
        if not should_display_direction(result, min_pct):
            if self.isVisible():
                self.hide()
            return
        self.update()

    def set_live_angle(self, angle_deg: float, dir8: str, confidence: float) -> None:
        """고정된 예상 목적지(◎ TARGET)를 향해 캐릭터 이동에 맞춰 360° 실시간 화살표 각도를 갱신합니다."""
        norm_d = _normalize_direction(dir8)
        conf = _clamp_confidence(confidence)
        min_pct = getattr(self, "_min_confidence_pct", DEFAULT_MIN_CONFIDENCE_PCT)
        if norm_d not in DIRECTION_ANGLES_DEG or (conf * 100.0 + 1e-9) < float(min_pct):
            return
        self._live_angle_deg = float(angle_deg)
        if self._result is None:
            self._result = DirectionResult(direction=norm_d, confidence=conf, reason="", provider="jev")
        else:
            self._result = DirectionResult(
                direction=norm_d,
                confidence=max(conf, self._result.confidence),
                reason=self._result.reason,
                provider=self._result.provider,
                input_tokens=self._result.input_tokens,
                cost_usd=self._result.cost_usd,
            )
        self.update()

    def apply_result(
        self,
        result: Optional[DirectionResult],
        client_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """AI 판단 결과를 반영합니다. NONE 또는 설정된 최소 확률 기준 미만이면 자동으로 숨깁니다."""
        self._result = result
        self._live_angle_deg = None
        min_pct = getattr(self, "_min_confidence_pct", DEFAULT_MIN_CONFIDENCE_PCT)
        if not should_display_direction(result, min_pct):
            if self.isVisible():
                self.hide()
            return

        if not self.isVisible():
            self.show()
        if client_rect is not None:
            self.sync_to_poe_client_rect(*client_rect)
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """궤도 원과 배경 박스 없이 슬림 반투명 셰브론 화살표 하나 + 은은한 방향 텍스트만 그립니다."""
        res = self._result
        min_pct = getattr(self, "_min_confidence_pct", DEFAULT_MIN_CONFIDENCE_PCT)
        if not should_display_direction(res, min_pct):
            return

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        cx = float(self.width()) * 0.5
        cy = float(self.height()) * 0.5
        angle_deg = (
            self._live_angle_deg
            if self._live_angle_deg is not None
            else DIRECTION_ANGLES_DEG[res.direction]
        )
        angle_rad = math.radians(angle_deg)
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)

        # 캐릭터 발밑에서 해당 방향 바깥쪽(반경 ~76px)에 슬림 셰브론 1개만 배치
        radius = 74.0 + 3.5 * pulse
        ax = cx + math.cos(angle_rad) * radius
        ay = cy + math.sin(angle_rad) * radius

        painter.save()
        painter.translate(ax, ay)
        painter.rotate(angle_deg)

        # 외곽 은은한 글로우 셰브론 (원/박스 없음)
        glow_color = QtGui.QColor(56, 189, 248, int(75 + 60 * pulse))
        glow_pen = QtGui.QPen(glow_color, 5.5, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(glow_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

        chevron = QtGui.QPainterPath()
        chevron.moveTo(-9.0, -10.5)
        chevron.lineTo(8.5, 0.0)
        chevron.lineTo(-9.0, 10.5)
        painter.drawPath(chevron)

        # 선명한 슬림 메인 셰브론
        main_color = QtGui.QColor(224, 244, 255, int(195 + 40 * pulse))
        main_pen = QtGui.QPen(main_color, 2.4, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(main_pen)
        painter.drawPath(chevron)
        painter.restore()

        # 아주 작고 은은한 방향 글자 (예: '북동 84%') — 배경 박스 없이 부드러운 텍스트 그림자만 적용
        ko = DIRECTION_KO_LABELS.get(res.direction, res.direction)
        pct = int(round(res.confidence * 100))
        label = f"{ko} {pct}%"

        font = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = float(fm.horizontalAdvance(label))
        th = float(fm.height())

        l_left, l_top, l_right, l_bottom = compute_direction_label_rect(
            cx,
            cy,
            radius,
            angle_deg,
            tw,
            th,
            float(self.width()),
            float(self.height()),
        )
        lx = l_left
        ly = l_top + float(fm.ascent())

        # 그림자
        painter.setPen(QtGui.QColor(5, 10, 18, 185))
        painter.drawText(QtCore.QPointF(lx + 1.0, ly + 1.0), label)
        # 본문 텍스트
        painter.setPen(QtGui.QColor(186, 230, 253, 215))
        painter.drawText(QtCore.QPointF(lx, ly), label)
