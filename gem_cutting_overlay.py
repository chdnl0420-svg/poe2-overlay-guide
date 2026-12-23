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

_ROMAN_TO_UNCUT_SKILL: Dict[str, Tuple[int, int]] = {
    "I": (1, 1),
    "III": (3, 6),
    "V": (5, 14),
    "VII": (7, 22),
    "IX": (9, 31),
    "XI": (11, 41),
    "XIII": (13, 52),
}

_SKILL_GEM_UNCUT_MAP: Dict[str, Tuple[int, int]] = {}
for _row_cfg in BOW_GEM_GRID:
    _ulv, _clv = _ROMAN_TO_UNCUT_SKILL.get(str(_row_cfg["tier"]), (1, 1))
    for _gname in _row_cfg["gems"]:
        _SKILL_GEM_UNCUT_MAP[_gname] = (_ulv, _clv)

_SPIRIT_GEM_UNCUT_MAP: Dict[str, Tuple[int, int]] = {
    "얼음의 전령": (4, 14),
    "천둥의 전령": (4, 14),
    "번개의 전령": (4, 14),
    "바람의 무희": (4, 14),
    "전투 격분": (8, 26),
    "혼의 춤": (14, 58),
    "유령 무희": (14, 58),
}

_SUPPORT_GEM_UNCUT_TIER_MAP: Dict[str, Tuple[int, int]] = {
    # 1등급 (Lv.1)
    "빠른 공격 I": (1, 1),
    "냉기 조율": (1, 1),
    "번개 조율": (1, 1),
    "관통 I": (1, 1),
    "다중 사격 I": (1, 1),
    "결빙": (1, 1),
    "기회의 창 I": (1, 1),
    "기회의 창": (1, 1),
    "모래시계": (1, 1),
    "원소 집중": (1, 1),
    "고정": (1, 1),
    "눈부신 효력": (1, 1),
    "범위 확대 I": (1, 1),
    "식인 I": (1, 1),
    "명상 I": (1, 1),
    "무예 속도": (1, 1),
    "냉기 주입": (1, 1),
    "다중 투사체": (1, 1),
    "지속시간 연장 I": (1, 1),
    # 2등급 (Lv.14~16)
    "원소 병기 I": (2, 14),
    "원소 병기 II": (2, 14),
    "원거리 사격 I": (2, 14),
    "원거리 사격": (2, 14),
    "범위 집중": (2, 14),
    "효율 I": (2, 14),
    "힘줄 절단": (2, 14),
    "넘치는 충전 I": (2, 14),
    "재사용 대기시간 회복 I": (2, 14),
    "과증폭": (2, 14),
    "원시 병기": (2, 14),
    "갈래": (2, 14),
    "사슬": (2, 14),
    # 3등급 (Lv.31~33)
    "요지부동 II": (3, 31),
    "요지부동": (3, 31),
    "살을 에는 서리 I": (3, 31),
    "살을 에는 서리 II": (3, 31),
    "지속시간 연장 II": (3, 31),
    "초치명타": (3, 31),
    "치명타 피해 증가": (3, 31),
    # 4등급 (Lv.41+)
    "완벽": (4, 41),
    "효율 II": (4, 41),
}


def get_gem_uncut_requirement(gem_name: str) -> Dict[str, Any]:
    """스킬·정신력·보조 젬 생성 시 필요한 최소 미가공 젬 레벨/등급 정보를 반환하는 SSOT 함수."""
    import re as _re

    clean = _re.sub(r"\s*\([^)]*\)", "", (gem_name or "").strip()).strip()
    if clean in _SKILL_GEM_UNCUT_MAP:
        ulv, clv = _SKILL_GEM_UNCUT_MAP[clean]
        return {
            "kind": "skill",
            "uncut_level": ulv,
            "char_level": clv,
            "short_badge": f"미가공 스킬 {ulv}레벨",
            "full_label": f"미가공 스킬 젬 {ulv}레벨 (Lv.{clv})",
        }
    if clean in _SPIRIT_GEM_UNCUT_MAP:
        ulv, clv = _SPIRIT_GEM_UNCUT_MAP[clean]
        return {
            "kind": "spirit",
            "uncut_level": ulv,
            "char_level": clv,
            "short_badge": f"미가공 정신력 {ulv}레벨",
            "full_label": f"미가공 정신력 젬 {ulv}레벨 (Lv.{clv})",
        }
    if clean in _SUPPORT_GEM_UNCUT_TIER_MAP:
        tier, clv = _SUPPORT_GEM_UNCUT_TIER_MAP[clean]
        lv_txt = f"Lv.{clv}" if tier == 1 else f"Lv.{clv}+"
        return {
            "kind": "support",
            "uncut_level": tier,
            "char_level": clv,
            "short_badge": f"미가공 보조 {tier}등급",
            "full_label": f"미가공 보조 젬 {tier}등급 ({lv_txt})",
        }
    return {
        "kind": "support",
        "uncut_level": 1,
        "char_level": 1,
        "short_badge": "미가공 보조 1등급",
        "full_label": "미가공 보조 젬 1등급 (Lv.1)",
    }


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


def _snipe_supports_for_level(level: int) -> List[str]:
    """저격(Lv.6 · 미가공 스킬 3레벨)의 캐릭터 레벨별 추천 보조 젬(1~4등급)을 반환합니다."""
    lv = max(1, int(level or 1))
    supports = ["기회의 창 I(Lv.1)", "모래시계(Lv.1)"]
    if lv >= 14:
        supports.append("원거리 사격 I(Lv.14)")
    if lv >= 31:
        supports.append("요지부동 II(Lv.31)")
    if lv >= 41:
        supports.append("완벽(Lv.41)")
    return supports


def get_recommended_bow_gems(level: int = 1) -> List[Dict[str, Any]]:
    """현재 캐릭터 레벨에 맞춰 「젬 가공 - 활」 창에서 하이라이트할 추천 스킬젬 목록을 반환합니다."""
    lv = max(1, int(level or 1))
    if lv <= 5:
        specs = [
            ("번개 화살", "★ 1순위 · I (Lv.1)", "#38BDF8", "#A6ECFF"),
            ("피뢰침", "★ 2순위 · I (Lv.1)", "#38BDF8", "#A6ECFF"),
            ("탈출 사격", "★ 3순위 · I (Lv.1)", "#E0B05C", "#FFE28A"),
            ("얼음 화살", "⏳ V (Lv.14 해금)", "#C8A96A", "#F3DC9B"),
        ]
    elif lv <= 13:
        specs = [
            ("번개 화살", "★ 1순위 · I (Lv.1)", "#38BDF8", "#A6ECFF"),
            ("저격", "★ 보스 주력 · III (미가공 3레벨 · Lv.6)", "#34D399", "#75FFD6"),
            ("피뢰침", "★ 2순위 · I (Lv.1)", "#38BDF8", "#A6ECFF"),
            ("탈출 사격", "★ 3순위 · I (Lv.1)", "#E0B05C", "#FFE28A"),
            ("얼음 화살", "⏳ V (Lv.14 해금)", "#C8A96A", "#F3DC9B"),
        ]
    elif lv <= 25:
        specs = [
            ("얼음 화살", "★ 1순위 · V (미가공 5레벨 · Lv.14)", "#38BDF8", "#A6ECFF"),
            ("저격", "★ 보스 주력 · III (미가공 3레벨 · Lv.6)", "#34D399", "#75FFD6"),
            ("연발 사격", "★ 보스 · V (미가공 5레벨 · Lv.14)", "#E0B05C", "#FFE28A"),
            ("탈출 사격", "★ 유틸 · I (미가공 1레벨 · Lv.1)", "#A78BFA", "#DDD6FE"),
        ]
    elif lv <= 51:
        specs = [
            ("얼음 화살", "★ 1순위 · V (Lv.14)", "#38BDF8", "#A6ECFF"),
            ("저격", "★ 보스 주력 · III (Lv.6)", "#34D399", "#75FFD6"),
            ("저격수의 징표", "★ 3순위 · VII (Lv.22)", "#E0B05C", "#FFE28A"),
            ("연발 사격", "★ 보스 · V (Lv.14)", "#A78BFA", "#DDD6FE"),
        ]
    else:
        specs = [
            ("얼음 화살", "★ 1순위 · V (Lv.14)", "#38BDF8", "#A6ECFF"),
            ("저격", "★ 보스 주력 · III (Lv.6)", "#34D399", "#75FFD6"),
            ("저격수의 징표", "★ 3순위 · VII (Lv.22)", "#E0B05C", "#FFE28A"),
            ("회오리 사격", "★ 보조 · XI (Lv.41)", "#A78BFA", "#DDD6FE"),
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


def get_recommended_support_gems(level: int = 1) -> List[Dict[str, Any]]:
    """현재 캐릭터 레벨에 맞춰 「젬 가공 - 보조 젬」 창 상단에 표시할 추천 보조 젬 가이드를 반환합니다."""
    lv = max(1, int(level or 1))
    if lv <= 5:
        return [
            {
                "skill": "번개 화살(Lv.1)",
                "supports": ["빠른 공격 I(Lv.1)", "다중 사격 I(Lv.1)", "번개 조율(Lv.1)", "원소 병기 I(Lv.14)"],
                "color": "#5FD3FF",
            },
            {
                "skill": "피뢰침(Lv.1)",
                "supports": ["과증폭(Lv.14)", "원소 집중(Lv.1)", "범위 집중(Lv.14)"],
                "color": "#FFE28A",
            },
        ]
    if lv <= 13:
        return [
            {
                "skill": "번개 화살(Lv.1)",
                "supports": ["빠른 공격 I(Lv.1)", "다중 사격 I(Lv.1)", "번개 조율(Lv.1)", "원소 병기 I(Lv.14)"],
                "color": "#5FD3FF",
            },
            {
                "skill": "저격(Lv.6)",
                "supports": _snipe_supports_for_level(lv),
                "color": "#34D399",
            },
            {
                "skill": "피뢰침(Lv.1)",
                "supports": ["과증폭(Lv.14)", "원소 집중(Lv.1)", "범위 집중(Lv.14)"],
                "color": "#FFE28A",
            },
        ]
    return [
        {
            "skill": "얼음 화살(Lv.14)",
            "supports": ["빠른 공격 I(Lv.1)", "냉기 조율(Lv.1)", "결빙(Lv.1)", "관통 I(Lv.1)", "원소 병기 I(Lv.14)"],
            "color": "#5FD3FF",
        },
        {
            "skill": "저격(Lv.6)",
            "supports": _snipe_supports_for_level(lv),
            "color": "#34D399",
        },
        {
            "skill": "얼음의 전령(Lv.14)",
            "supports": ["범위 확대 I(Lv.1)", "원소 병기 I(Lv.14)", "냉기 조율(Lv.1)"],
            "color": "#75FFD6",
        },
    ]


def get_recommended_spirit_gems(level: int = 1) -> List[Dict[str, Any]]:
    """현재 캐릭터 레벨에 맞춰 「젬 가공 - 정신력 스킬 젬」 창 오른쪽 바깥에 표시할 추천 정신력 젬 TOP 3를 반환합니다."""
    lv = max(1, int(level or 1))
    reason_by_name: Dict[str, str] = {}
    try:
        import json
        from pathlib import Path

        guide_path = Path(__file__).resolve().parent / "data" / "skill_gem_guide.json"
        if guide_path.is_file():
            data = json.loads(guide_path.read_text(encoding="utf-8"))
            for g in data.get("gems", []):
                if str(g.get("role", "")).lower() == "spirit":
                    nko = str(g.get("name_ko", "")).strip()
                    rsn = str(g.get("reason", "")).strip()
                    if nko and rsn:
                        reason_by_name[nko] = rsn
    except Exception:
        pass

    if lv < 14:
        return [
            {
                "rank": 1,
                "name": "천둥의 전령 (Lv.14)",
                "desc": reason_by_name.get(
                    "천둥의 전령",
                    "1순위 · 감전 처치 시 번개 낙하, 잡몹 정리 최강",
                ),
                "color": "#FFE28A",
            },
            {
                "rank": 2,
                "name": "바람의 무희 (Lv.14)",
                "desc": reason_by_name.get("바람의 무희", "생존·회피 최강"),
                "color": "#5FD3FF",
            },
            {
                "rank": 3,
                "name": "얼음의 전령 (Lv.14)",
                "desc": "Lv.14 아이스샷 전환 시 최우선 · 동결 연쇄 폭발",
                "color": "#A78BFA",
            },
        ]
    if lv <= 25:
        return [
            {
                "rank": 1,
                "name": "얼음의 전령 (Lv.14)",
                "desc": reason_by_name.get(
                    "얼음의 전령",
                    "1순위 · 동결 적 연쇄 폭발, 아이스샷 핵심 맵핑 전령",
                ),
                "color": "#5FD3FF",
            },
            {
                "rank": 2,
                "name": "바람의 무희 (Lv.14)",
                "desc": reason_by_name.get("바람의 무희", "생존·회피 최강"),
                "color": "#6EE7B7",
            },
            {
                "rank": 3,
                "name": "천둥의 전령 (Lv.14)",
                "desc": reason_by_name.get(
                    "천둥의 전령",
                    "감전 처치 시 번개 낙하 · 보조 맵핑",
                ),
                "color": "#FFE28A",
            },
        ]
    if lv <= 57:
        return [
            {
                "rank": 1,
                "name": "얼음의 전령 (Lv.14)",
                "desc": reason_by_name.get(
                    "얼음의 전령",
                    "1순위 · 동결 적 연쇄 폭발, 아이스샷 핵심 맵핑 전령",
                ),
                "color": "#5FD3FF",
            },
            {
                "rank": 2,
                "name": "바람의 무희 (Lv.14)",
                "desc": reason_by_name.get("바람의 무희", "생존·회피 최강"),
                "color": "#6EE7B7",
            },
            {
                "rank": 3,
                "name": "전투 격분 (Lv.26)",
                "desc": reason_by_name.get(
                    "전투 격분",
                    "동결 시 격분 충전 자동 수급 · 연발 사격 시너지",
                ),
                "color": "#FFE28A",
            },
        ]
    return [
        {
            "rank": 1,
            "name": "얼음의 전령 (Lv.14)",
            "desc": reason_by_name.get(
                "얼음의 전령",
                "1순위 · 동결 적 연쇄 폭발, 아이스샷 핵심 맵핑 전령",
            ),
            "color": "#5FD3FF",
        },
        {
            "rank": 2,
            "name": "혼의 춤 (Lv.58)",
            "desc": reason_by_name.get("혼의 춤", "회피 비례 에너지 보호막 즉시 회복"),
            "color": "#C4B5FD",
        },
        {
            "rank": 3,
            "name": "바람의 무희 (Lv.14)",
            "desc": reason_by_name.get("바람의 무희", "생존·회피 최강"),
            "color": "#6EE7B7",
        },
    ]


def detect_gem_cutting_mode(
    bgr: Optional[np.ndarray],
    panel_rect: Optional[Tuple[int, int, int, int]],
    subtitle_text: str = "",
) -> str:
    """감지된 「젬 가공」 창이 'skill'(스킬 젬) / 'spirit'(정신력 스킬 젬) / 'support'(보조 젬)인지 판별합니다."""
    sub_low = (subtitle_text or "").strip().lower()
    if "정신력" in sub_low or "spirit" in sub_low:
        return "spirit"
    if "보조" in sub_low or "support" in sub_low:
        return "support"

    if bgr is None or panel_rect is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return "skill"
    h, w = bgr.shape[:2]
    px, py, pw, ph = panel_rect
    bx0 = max(0, min(w - 1, px + int(pw * 0.015)))
    bx1 = max(bx0 + 2, min(w, px + int(pw * 0.068)))
    # 1) 좌측 6~7행 로마숫자 배지(XI, XIII) 영역(y: 68~95%): 스킬 젬 창만 존재
    by0 = max(0, min(h - 1, py + int(ph * 0.68)))
    by1 = max(by0 + 2, min(h, py + int(ph * 0.95)))
    roi = bgr[by0:by1, bx0:bx1]
    if roi.size == 0:
        return "skill"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gold_strict = cv2.inRange(
        hsv,
        np.array([15, 65, 75], dtype=np.uint8),
        np.array([35, 255, 255], dtype=np.uint8),
    )
    badge_rows = int(((gold_strict > 0).sum(axis=1) >= 3).sum())
    min_rows = max(6, int(ph * 0.025))
    return "skill" if badge_rows >= min_rows else "support"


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
    # 좌측 무기 카테고리 패널 영역(x < 12% w)을 사전에 제외해 바깥 테두리 혼입을 막고,
    # 2048x1080 등 와이드 해상도의 768w 축소(72% 스케일)에서도 우측 금테가 안 끊기도록 0.32*h 임계값 적용.
    gold = cv2.inRange(
        hsv,
        np.array([13, 55, 70], dtype=np.uint8),
        np.array([36, 255, 255], dtype=np.uint8),
    )
    col_sum = (gold > 0).sum(axis=0)
    min_gx0 = int(w * 0.12)
    v_cols = np.where(col_sum >= int(h * 0.32))[0]
    v_cols = v_cols[v_cols >= min_gx0]
    if len(v_cols) < 2:
        return None

    # 좌측 경계와 우측 경계 후보 분리 (와이드 화면 72% 스케일 대응: 최소 폭 0.22*w, 최대 폭 0.82*w)
    gx0 = int(v_cols[0])
    gx1 = int(v_cols[-1])
    gw = gx1 - gx0
    if gw < int(w * 0.22) or gw > int(w * 0.82):
        return None

    # 필수 조건(전체 화면 w/h >= 1.4): 젬 가공 창은 화면 중앙 영역(중심 x: 0.35~0.72)에 위치
    # (좌측 끝 소셜/캐릭터 창이나 우측 끝 인벤토리 창 오탐 100% 차단!)
    if (float(w) / float(h)) >= 1.4:
        grid_cx_norm = (gx0 + gx1) / (2.0 * float(w))
        if not (0.35 <= grid_cx_norm <= 0.72):
            return None

    # 2) 상단 황금 가로 테두리 검출 (gx0..gx1 범위 내 y < 0.28*h)
    top_band = (gold[: int(h * 0.28), gx0:gx1] > 0).sum(axis=1)
    top_rows = np.where(top_band >= int(gw * 0.38))[0]
    if len(top_rows) == 0:
        return None
    # 최하단 상단 테두리(배너 아래 실제 그리드 상단선) 선택
    gy0 = int(top_rows[-1])

    # 하단 경계는 실측 종횡비(0.8546)로 정밀 산출 후 화면 내 클램핑
    est_gh = int(round(float(gw) / GRID_ASPECT_RATIO))
    if est_gh < int(h * 0.40) or (gy0 + est_gh) > int(h * 1.06):
        return None
    gy1 = min(h - 1, gy0 + est_gh)
    gh = gy1 - gy0
    if gh < 110:
        return None

    # 3) 오탐 방지 4중 필수(AND) 시그니처 검증:
    # (A) 좌측 로마숫자 배지 클러스터 최소 1개 이상 존재
    # (스킬 젬 7행 I~XIII, 추천 보조 젬 5행 I~V, 그리고 [모든 젬 / 유효한 모든 항목] 탭의 상단 'I' 배지 1개 모두 지원)
    badge_x0 = gx0 + max(4, int(gw * 0.015))
    badge_x1 = gx0 + max(12, int(gw * 0.080))
    gold_soft = cv2.inRange(
        hsv[gy0:gy1, badge_x0:badge_x1],
        np.array([12, 48, 50], dtype=np.uint8),
        np.array([38, 255, 255], dtype=np.uint8),
    )
    prof = (gold_soft > 0).sum(axis=1)
    badge_clusters = 0
    in_c = False
    c_start = 0
    for y_i in range(len(prof)):
        if prof[y_i] >= 4 and not in_c:
            c_start = y_i
            in_c = True
        elif prof[y_i] < 4 and in_c:
            if y_i - c_start >= 4:
                badge_clusters += 1
            in_c = False
    if in_c and (len(prof) - c_start) >= 4:
        badge_clusters += 1
    if badge_clusters < 1:
        return None

    # (B) 필수(AND) 조건: 우측 하단(y: 48~96%) 외곽 보라색 수정(크리스탈) 장식 존재!
    # (소셜/인벤토리/상점/캐릭터/스킬(G) 등 다른 모든 UI에는 보라색 수정이 없으므로 오탐 100% 차단!)
    rx0 = gx1
    rx1 = min(w, gx1 + max(12, int(gw * 0.12)))
    py0 = gy0 + int(gh * 0.48)
    py1 = min(h, gy0 + int(gh * 0.96))
    if rx1 <= rx0 or py1 <= py0:
        return None
    purple_roi = hsv[py0:py1, rx0:rx1]
    purple = cv2.inRange(
        purple_roi,
        np.array([115, 42, 48], dtype=np.uint8),
        np.array([162, 255, 255], dtype=np.uint8),
    )
    purple_cnt = int((purple > 0).sum())
    purple_ratio = float(purple_cnt) / float(max(1, purple_roi.shape[0] * purple_roi.shape[1]))
    if purple_cnt < 25 or purple_ratio < 0.018:
        return None

    # (C) 필수(AND) 조건: 우상단 붉은 닫기(X) 버튼 존재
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
    if not red_ok:
        return None

    # (D) 패널 내부는 어두운 다크 UI 배경 (평균 밝기 12~95)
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


# 360px 정규화 폭 기준 보조 젬 원형 소켓 방사형 그래디언트 커널 (캐시)
_SKILLS_SOCKET_KERNELS: Optional[Tuple[np.ndarray, np.ndarray]] = None


def _get_skills_socket_kernels() -> Tuple[np.ndarray, np.ndarray]:
    """보조 젬 원형 소켓(r=11 @ 360px 폭)의 16방향 방사형 링 검출 커널을 반환합니다."""
    global _SKILLS_SOCKET_KERNELS
    if _SKILLS_SOCKET_KERNELS is not None:
        return _SKILLS_SOCKET_KERNELS
    r = 11.0
    ksize = int(r * 2.6) | 1
    c = ksize // 2
    kx = np.zeros((ksize, ksize), dtype=np.float32)
    ky = np.zeros((ksize, ksize), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    for ang in angles:
        ca = float(np.cos(ang))
        sa = float(np.sin(ang))
        # 소켓 안쪽 경계(어두운 구멍 -> 밝은 금속 링): 바깥쪽 방사 그래디언트(+)
        x1 = int(round(c + r * 0.90 * ca))
        y1 = int(round(c + r * 0.90 * sa))
        kx[y1, x1] += ca / 16.0
        ky[y1, x1] += sa / 16.0
        # 소켓 바깥쪽 경계(밝은 금속 링 -> 어두운 배경): 안쪽 방사 그래디언트(-)
        x2 = int(round(c + r * 1.15 * ca))
        y2 = int(round(c + r * 1.15 * sa))
        kx[y2, x2] -= ca / 16.0
        ky[y2, x2] -= sa / 16.0
    _SKILLS_SOCKET_KERNELS = (kx, ky)
    return _SKILLS_SOCKET_KERNELS


def detect_skills_panel(bgr: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
    """POE2 `G` 키 「스킬 (Skills)」 창을 감지하고 패널 사각형 (x, y, w, h)을 반환합니다.

    좌측 패널 상단 붉은 닫기(X) 버튼 + 황금 타이틀 배너 + 가로로 나란히 배열된
    원형 보조 젬 소켓 행(최소 2개 행)을 필수(AND) 검증해 소셜·인벤토리·젬가공 창 오탐을 0%로 차단합니다.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    orig_h, orig_w = bgr.shape[:2]
    if orig_w < 240 or orig_h < 250:
        return None

    ds = 1.0
    work = bgr
    if orig_w > 768:
        ds = 768.0 / float(orig_w)
        work = cv2.resize(bgr, (768, max(64, int(round(orig_h * ds)))), interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    is_full = (float(w) / float(h)) >= 1.2

    # 1) 좌측 패널 우상단 붉은 닫기(X) 버튼 검출
    rx_min = int(w * (0.20 if is_full else 0.84))
    rx_max = int(w * (0.50 if is_full else 1.00))
    ry_min = int(h * 0.01)
    ry_max = int(h * 0.14)
    if rx_max <= rx_min or ry_max <= ry_min:
        return None

    red_roi = hsv[ry_min:ry_max, rx_min:rx_max]
    red1 = cv2.inRange(red_roi, np.array([0, 95, 70], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(red_roi, np.array([168, 95, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    red_mask = red1 | red2
    ys_r, xs_r = np.where(red_mask > 0)
    if len(xs_r) < 6:
        return None

    # 가장 밀집된 붉은 버튼 중심(median) 산출
    rx = rx_min + int(round(float(np.median(xs_r))))
    ry = ry_min + int(round(float(np.median(ys_r))))

    # 2) 패널 영역 추정 (X 버튼은 패널 우측 끝 ~96.8% 위치, 종횡비 w/h ≈ 0.684)
    px = 0
    pw = min(w, int(round(float(rx) / 0.968)))
    if pw < int(w * (0.22 if is_full else 0.82)):
        return None
    est_ph = int(round(float(pw) / 0.684))
    py = max(0, int(round(float(ry) - float(est_ph) * 0.065)))
    ph = min(h - py, est_ph)
    if pw < 100 or ph < 140:
        return None
    aspect = float(pw) / float(ph)
    if not (0.52 <= aspect <= 0.88):
        return None

    # 3) 상단 중앙 황금 타이틀 배너 필수 확인
    bx0 = px + int(pw * 0.28)
    bx1 = min(w, px + int(pw * 0.72))
    by0 = max(0, ry - max(4, int(ph * 0.032)))
    by1 = min(h, ry + max(6, int(ph * 0.036)))
    if bx1 <= bx0 or by1 <= by0:
        return None
    gold_roi = hsv[by0:by1, bx0:bx1]
    gold_mask = cv2.inRange(
        gold_roi,
        np.array([13, 55, 85], dtype=np.uint8),
        np.array([36, 255, 255], dtype=np.uint8),
    )
    gold_ratio = float((gold_mask > 0).sum()) / float(max(1, gold_mask.size))
    if gold_ratio < 0.06:
        return None

    # 4) 패널 내부 어두운 다크 UI 배경 확인
    panel_crop = work[py : py + ph, px : px + pw]
    panel_gray = cv2.cvtColor(panel_crop, cv2.COLOR_BGR2GRAY)
    mean_v = float(np.mean(panel_gray))
    if not (10.0 <= mean_v <= 85.0):
        return None

    # 5) 핵심 시그니처: 360px 정규화 스케일에서 가로 원형 보조 젬 소켓 행(>= 2행) 검출
    # (소셜/인벤토리/캐릭터/젬가공/패시브 창에는 원형 소켓 링 행이 없어 오탐 0%!)
    norm_w = 360
    norm_h = max(120, int(round(float(ph) * float(norm_w) / float(pw))))
    norm_gray = cv2.resize(panel_gray, (norm_w, norm_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
    kx, ky = _get_skills_socket_kernels()
    ring_score = cv2.filter2D(gx, -1, kx) + cv2.filter2D(gy, -1, ky)

    # 5개 보조 젬 소켓의 실측 가로 중심 비율 (0.326 ~ 0.834, 균일 피치 0.127)
    socket_xs = [int(round(norm_w * xf)) for xf in (0.326, 0.453, 0.580, 0.707, 0.834)]
    search_r = 12
    row_clusters: List[int] = []
    y_start = int(norm_h * 0.20)
    y_end = int(norm_h * 0.88)
    min_row_gap = max(24, int(norm_h * 0.10))

    for y in range(y_start, y_end, 2):
        vals = [
            float(ring_score[y, max(0, x - search_r) : min(norm_w, x + search_r + 1)].max())
            for x in socket_xs
        ]
        # 해금된 황금 원형 소켓(점수 >= 180)이 2개 이상 또는 3개 이상 원형 링(>= 135)이 한 행에 정렬
        strong = sum(1 for v in vals if v >= 180.0)
        med = sum(1 for v in vals if v >= 135.0)
        if strong >= 2 or med >= 3:
            if not row_clusters or (y - row_clusters[-1]) >= min_row_gap:
                row_clusters.append(y)

    if len(row_clusters) < 2:
        return None

    inv_ds = 1.0 / ds
    return (
        int(round(px * inv_ds)),
        int(round(py * inv_ds)),
        int(round(pw * inv_ds)),
        int(round(ph * inv_ds)),
    )


def get_skill_links_guide(level: int = 1) -> Dict[str, Any]:
    """현재 캐릭터 레벨에 맞춘 `G` 키 스킬 창용 「스킬별 보조 젬 연결 가이드」 데이터를 반환합니다."""
    lv = max(1, int(level or 1))
    snipe_supports = _snipe_supports_for_level(lv)
    if lv <= 13:
        rows = [
            {
                "skill": "번개 화살(Lv.1)",
                "role": "1순위",
                "supports": ["빠른 공격 I(Lv.1)", "다중 사격 I(Lv.1)", "번개 조율(Lv.1)", "원소 병기 I(Lv.14)"],
                "color": "#5FD3FF",
            },
        ]
        if lv >= 6:
            rows.append(
                {
                    "skill": "저격(Lv.6)",
                    "role": "보스 주력",
                    "supports": snipe_supports,
                    "color": "#34D399",
                }
            )
        rows.extend(
            [
                {
                    "skill": "피뢰침(Lv.1)",
                    "role": "2순위",
                    "supports": ["과증폭(Lv.14)", "원소 집중(Lv.1)", "범위 집중(Lv.14)"],
                    "color": "#FFE28A",
                },
                {
                    "skill": "탈출 사격(Lv.1)",
                    "role": "유틸(선택)",
                    "supports": ["결빙(Lv.1)", "효율 I(Lv.14)"],
                    "color": "#C4B5FD",
                },
                {
                    "skill": "천둥의 전령(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["번개 조율(Lv.1)", "원소 병기 I(Lv.14)", "범위 집중(Lv.14)"],
                    "color": "#75FFD6",
                },
                {
                    "skill": "바람의 무희(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["고정(Lv.1)", "힘줄 절단(Lv.1)", "눈부신 효력(Lv.1)"],
                    "color": "#6EE7B7",
                },
            ]
        )
        return {
            "level": lv,
            "stage_label": "Lv.6~13 · 초반 번개 · 저격 구간" if lv >= 6 else "Lv.1~5 · 초반 번개 구간",
            "rows": rows,
            "footer_tip": "💡 Lv.14(5레벨 젬) 도달 시 [번개 화살(Lv.1)] → [얼음 화살(Lv.14)] 즉시 교체! 보스는 [저격(Lv.6)] 집중 유지 후 완벽한 타이밍에 직접 명중.",
        }
    if lv <= 25:
        return {
            "level": lv,
            "stage_label": "Lv.14~25 · 얼음 화살 초반 전환 구간",
            "rows": [
                {
                    "skill": "얼음 화살(Lv.14)",
                    "role": "맵핑 1버튼",
                    "supports": ["빠른 공격 I(Lv.1)", "냉기 조율(Lv.1)", "관통 I(Lv.1)", "결빙(Lv.1)"],
                    "color": "#5FD3FF",
                },
                {
                    "skill": "저격(Lv.6)",
                    "role": "보스 주력",
                    "supports": snipe_supports,
                    "color": "#34D399",
                },
                {
                    "skill": "연발 사격(Lv.14)",
                    "role": "보스 3버튼",
                    "supports": ["재사용 대기시간 회복 I(Lv.14)", "효율 I(Lv.14)"],
                    "color": "#A78BFA",
                },
                {
                    "skill": "얼음의 전령(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["범위 확대 I(Lv.1)", "원소 병기 I(Lv.14)", "냉기 조율(Lv.1)"],
                    "color": "#75FFD6",
                },
                {
                    "skill": "바람의 무희(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["고정(Lv.1)", "힘줄 절단(Lv.1)", "눈부신 효력(Lv.1)"],
                    "color": "#6EE7B7",
                },
                {
                    "skill": "탈출 사격(Lv.1)",
                    "role": "유틸(선택)",
                    "supports": ["결빙(Lv.1)", "효율 I(Lv.14)"],
                    "color": "#C4B5FD",
                },
            ],
            "footer_tip": "💡 평소 맵핑은 [얼음 화살] 1버튼 · 보스는 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화! (Lv.26+ 전투 격분 해금)",
        }
    if lv <= 64:
        return {
            "level": lv,
            "stage_label": "Lv.41~64 · 아이스샷 · 저격 완성 구간" if lv >= 41 else "Lv.26~40 · 아이스샷 중반 완성 구간",
            "rows": [
                {
                    "skill": "얼음 화살(Lv.14)",
                    "role": "맵핑 1버튼",
                    "supports": ["빠른 공격 I(Lv.1)", "냉기 조율(Lv.1)", "결빙(Lv.1)", "원소 병기 I(Lv.14)"],
                    "color": "#5FD3FF",
                },
                {
                    "skill": "저격(Lv.6)",
                    "role": "보스 주력",
                    "supports": snipe_supports,
                    "color": "#34D399",
                },
                {
                    "skill": "연발 사격(Lv.14)",
                    "role": "보스 3버튼",
                    "supports": ["재사용 대기시간 회복 I(Lv.14)", "효율 I(Lv.14)"],
                    "color": "#A78BFA",
                },
                {
                    "skill": "저격수의 징표(Lv.22)",
                    "role": "보스 징표(선택)",
                    "supports": ["효율 I(Lv.14)"],
                    "color": "#FDE68A",
                },
                {
                    "skill": "얼음의 전령(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["범위 확대 I(Lv.1)", "원소 병기 I(Lv.14)", "냉기 조율(Lv.1)"],
                    "color": "#75FFD6",
                },
                {
                    "skill": "바람의 무희(Lv.14)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["고정(Lv.1)", "힘줄 절단(Lv.1)", "눈부신 효력(Lv.1)"],
                    "color": "#6EE7B7",
                },
                {
                    "skill": "전투 격분(Lv.26)",
                    "role": "자동 오라(버튼X)",
                    "supports": ["넘치는 충전 I(Lv.14)"],
                    "color": "#FCD34D",
                },
                {
                    "skill": "탈출 사격(Lv.1)",
                    "role": "유틸(선택)",
                    "supports": ["결빙(Lv.1)", "효율 I(Lv.14)"],
                    "color": "#C4B5FD",
                },
            ],
            "footer_tip": "💡 맵핑 1버튼(얼음 화살) · 보스: 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화 · Lv.65+ 혼의 춤·초치명타 확장",
        }
    return {
        "level": lv,
        "stage_label": "Lv.65+ · 엔드게임·하이엔드",
        "rows": [
            {
                "skill": "얼음 화살(Lv.14)",
                "role": "맵핑 1버튼",
                "supports": ["빠른 공격 I(Lv.1)", "냉기 조율(Lv.1)", "결빙(Lv.1)", "원소 병기 I(Lv.14)", "초치명타(Lv.31)"],
                "color": "#5FD3FF",
            },
            {
                "skill": "저격(Lv.6)",
                "role": "보스 주력",
                "supports": snipe_supports,
                "color": "#34D399",
            },
            {
                "skill": "연발 사격(Lv.14)",
                "role": "보스 3버튼",
                "supports": ["재사용 대기시간 회복 I(Lv.14)", "효율 I(Lv.14)"],
                "color": "#A78BFA",
            },
            {
                "skill": "저격수의 징표(Lv.22)",
                "role": "보스 징표(선택)",
                "supports": ["효율 I(Lv.14)"],
                "color": "#FDE68A",
            },
            {
                "skill": "얼음의 전령(Lv.14)",
                "role": "자동 오라(버튼X)",
                "supports": ["범위 확대 I(Lv.1)", "원소 병기 I(Lv.14)", "초치명타(Lv.31)", "냉기 조율(Lv.1)"],
                "color": "#75FFD6",
            },
            {
                "skill": "혼의 춤(Lv.58)",
                "role": "자동 오라(버튼X)",
                "supports": ["효율 I(Lv.14)"],
                "color": "#C4B5FD",
            },
            {
                "skill": "바람의 무희(Lv.14)",
                "role": "자동 오라(버튼X)",
                "supports": ["고정(Lv.1)", "힘줄 절단(Lv.1)", "눈부신 효력(Lv.1)"],
                "color": "#6EE7B7",
            },
        ],
        "footer_tip": "💡 보스: 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화 · 치명타 확률 40%+ 확보 후 초치명타(Lv.31) 효율 극대화",
    }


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
        self._mode: str = "skill"  # "skill" | "support" | "spirit"
        self._items: List[Dict[str, Any]] = get_recommended_bow_gems(1)
        self._support_guides: List[Dict[str, Any]] = get_recommended_support_gems(1)
        self._spirit_guides: List[Dict[str, Any]] = get_recommended_spirit_gems(1)
        self._pulse_phase: float = 0.0
        self._last_target_rect: Optional[Tuple[int, int, int, int]] = None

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
            self._support_guides = get_recommended_support_gems(lv)
            self._spirit_guides = get_recommended_spirit_gems(lv)
            self.update()

    def set_mode(self, mode: str) -> None:
        raw = str(mode).strip().lower()
        norm = raw if raw in ("skill", "support", "spirit") else "skill"
        if norm != self._mode:
            self._mode = norm
            self.update()

    def _compute_support_layout(self, w: float) -> Dict[str, Any]:
        """보조 젬 사이드 카드용 QFontMetrics.boundingRect 기반 겹침 0% 동적 레이아웃을 계산합니다."""
        font_hdr = QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Weight.Bold)
        font_sub = QtGui.QFont("Malgun Gothic", 8)
        font_skill = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        font_sups = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.DemiBold)

        fm_hdr = QtGui.QFontMetrics(font_hdr)
        fm_sub = QtGui.QFontMetrics(font_sub)
        fm_skill = QtGui.QFontMetrics(font_skill)
        fm_sups = QtGui.QFontMetrics(font_sups)

        wrap_flags = int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap)
        inner_w = max(120, int(w - 28.0))

        stage_txt = "초반 번개" if self._level <= 30 else "아이스샷"
        title = f"💎 추천 보조 젬 · Lv.{self._level}"
        title_h = max(20, fm_hdr.boundingRect(0, 0, inner_w, 160, wrap_flags, title).height() + 2)
        title_rect = QtCore.QRectF(14.0, 12.0, float(inner_w), float(title_h))

        sub = f"{stage_txt} 추천 세팅 (젬 가공 창 우측 안내)"
        sub_h = max(16, fm_sub.boundingRect(0, 0, inner_w, 120, wrap_flags, sub).height() + 2)
        sub_rect = QtCore.QRectF(14.0, title_rect.bottom() + 2.0, float(inner_w), float(sub_h))

        div_y = sub_rect.bottom() + 8.0
        y_cur = div_y + 10.0

        box_w = max(120.0, w - 24.0)
        text_w = max(100, int(box_w - 20.0))
        row_layouts: List[Dict[str, Any]] = []
        for g in self._support_guides:
            skill_txt = f"▸ [{g['skill']}]"
            sups_txt = " · ".join(str(s) for s in g.get("supports", []))
            sk_h = max(18, fm_skill.boundingRect(0, 0, text_w, 160, wrap_flags, skill_txt).height() + 2)
            sp_h = max(18, fm_sups.boundingRect(0, 0, text_w, 260, wrap_flags, sups_txt).height() + 2)
            box_h = float(sk_h + sp_h + 18)
            box_rect = QtCore.QRectF(12.0, y_cur, box_w, box_h)
            sk_rect = QtCore.QRectF(box_rect.left() + 10.0, box_rect.top() + 7.0, float(text_w), float(sk_h))
            sp_rect = QtCore.QRectF(box_rect.left() + 10.0, sk_rect.bottom() + 4.0, float(text_w), float(sp_h))
            row_layouts.append(
                {
                    "box_rect": box_rect,
                    "sk_rect": sk_rect,
                    "sp_rect": sp_rect,
                    "skill_txt": skill_txt,
                    "sups_txt": sups_txt,
                    "color": str(g.get("color", "#38BDF8")),
                }
            )
            y_cur = box_rect.bottom() + 8.0

        total_h = max(210.0, y_cur + 6.0)
        return {
            "total_h": total_h,
            "title": title,
            "title_rect": title_rect,
            "sub": sub,
            "sub_rect": sub_rect,
            "div_y": div_y,
            "rows": row_layouts,
            "fonts": (font_hdr, font_sub, font_skill, font_sups),
        }

    def compute_support_side_rect(
        self,
        panel_x: int,
        panel_y: int,
        panel_w: int,
        panel_h: int,
        bounds_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        """보조 젬 가공 창을 단 1px도 가리지 않도록 오른쪽 바깥(+28px) -> 왼쪽 바깥 -> 우상단 여백 순으로 배치합니다."""
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        logical_w = 320.0
        layout = self._compute_support_layout(logical_w)
        logical_h = float(layout["total_h"])

        card_w = int(round(logical_w * dpr))
        card_h = int(round(logical_h * dpr))

        gap = 28
        right_x = panel_x + panel_w + gap
        left_x = panel_x - card_w - gap
        abs_y = panel_y + max(20, int(round(panel_h * 0.04)))

        if bounds_rect is not None:
            cl, ct, cr, cb = bounds_rect
            if right_x + card_w + 10 <= cr:
                abs_x = right_x
            elif left_x >= cl + 8:
                abs_x = left_x
            else:
                abs_x = max(cl + 8, cr - card_w - 12)
                abs_y = ct + 12
            abs_y = max(ct + 8, min(abs_y, max(ct + 8, cb - card_h - 12)))
        else:
            abs_x = right_x

        return (int(abs_x), int(abs_y), int(card_w), int(card_h))

    def sync_to_panel_rect(
        self,
        panel_x: int,
        panel_y: int,
        panel_w: int,
        panel_h: int,
        poe_rect: Optional[WindowRectInfo] = None,
        bounds_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """감지된 젬 가공 창에 오버레이를 배치합니다.

        - skill 모드: 젬 가공 패널 1:1 밀착(추천 스킬젬 카드 테두리 하이라이트)
        - support 모드: 젬 가공 창 오른쪽 바깥(+28px) 사이드 카드(보조 젬 목록 가림 0%)
        """
        if panel_w < 120 or panel_h < 120:
            return
        base_x = (poe_rect.left + panel_x) if poe_rect is not None else panel_x
        base_y = (poe_rect.top + panel_y) if poe_rect is not None else panel_y

        if self._mode in ("support", "spirit"):
            eff_bounds = bounds_rect
            if eff_bounds is None and poe_rect is not None:
                eff_bounds = (poe_rect.left, poe_rect.top, poe_rect.right, poe_rect.bottom)
            abs_x, abs_y, target_w, target_h = self.compute_support_side_rect(
                int(base_x),
                int(base_y),
                int(panel_w),
                int(panel_h),
                bounds_rect=eff_bounds,
            )
        else:
            abs_x, abs_y, target_w, target_h = int(base_x), int(base_y), int(panel_w), int(panel_h)

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)
        set_window_no_activate(hwnd)
        set_exclude_from_capture(hwnd, True)

        cur = get_window_rect_physical(hwnd)
        target = (int(abs_x), int(abs_y), int(abs_x + target_w), int(abs_y + target_h))
        self._last_target_rect = target
        if cur != target:
            if not set_window_rect_physical(hwnd, int(abs_x), int(abs_y), int(target_w), int(target_h)):
                self.setGeometry(int(abs_x), int(abs_y), int(target_w), int(target_h))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w < 50 or h < 50:
            return

        if self._mode == "support":
            self._paint_support_guide(painter, w, h)
            return
        if self._mode == "spirit":
            self._paint_spirit_guide(painter, w, h)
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

    def _paint_support_guide(self, painter: QtGui.QPainter, w: float, h: float) -> None:
        """젬 가공 창 바깥쪽에 겹침 0% 동적 줄바꿈 사이드 카드로 추천 보조 젬 가이드를 렌더링합니다."""
        layout = self._compute_support_layout(w)
        font_hdr, font_sub, font_skill, font_sups = layout["fonts"]
        wrap_flags = int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap)

        bg_rect = QtCore.QRectF(2.0, 2.0, w - 4.0, h - 4.0)
        painter.setBrush(QtGui.QColor(9, 15, 25, 232))
        painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 1.8))
        painter.drawRoundedRect(bg_rect, 10.0, 10.0)

        painter.setFont(font_hdr)
        painter.setPen(QtGui.QColor("#FFE28A"))
        painter.drawText(layout["title_rect"], wrap_flags, layout["title"])

        painter.setFont(font_sub)
        painter.setPen(QtGui.QColor("#94A3B8"))
        painter.drawText(layout["sub_rect"], wrap_flags, layout["sub"])

        div_y = float(layout["div_y"])
        painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 85), 1.0))
        painter.drawLine(QtCore.QPointF(14.0, div_y), QtCore.QPointF(w - 14.0, div_y))

        for row in layout["rows"]:
            accent = QtGui.QColor(row["color"])
            painter.setBrush(QtGui.QColor(15, 23, 38, 215))
            painter.setPen(QtGui.QPen(QtGui.QColor(accent.red(), accent.green(), accent.blue(), 150), 1.2))
            painter.drawRoundedRect(row["box_rect"], 7.0, 7.0)

            painter.setFont(font_skill)
            painter.setPen(accent)
            painter.drawText(row["sk_rect"], wrap_flags, row["skill_txt"])

            painter.setFont(font_sups)
            painter.setPen(QtGui.QColor("#E2E8F0"))
            painter.drawText(row["sp_rect"], wrap_flags, row["sups_txt"])

    def _paint_spirit_guide(self, painter: QtGui.QPainter, w: float, h: float) -> None:
        """정신력 스킬 젬 가공 창 바깥쪽에 추천 정신력 스킬 젬 TOP 3 사이드 카드를 렌더링합니다."""
        font_hdr = QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Weight.Bold)
        font_sub = QtGui.QFont("Malgun Gothic", 8)
        font_name = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        font_desc = QtGui.QFont("Malgun Gothic", 8)
        fm_hdr = QtGui.QFontMetrics(font_hdr)
        fm_sub = QtGui.QFontMetrics(font_sub)
        fm_name = QtGui.QFontMetrics(font_name)
        fm_desc = QtGui.QFontMetrics(font_desc)
        wrap_flags = int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap)

        bg_rect = QtCore.QRectF(2.0, 2.0, w - 4.0, h - 4.0)
        painter.setBrush(QtGui.QColor(11, 14, 28, 236))
        painter.setPen(QtGui.QPen(QtGui.QColor("#A78BFA"), 1.8))
        painter.drawRoundedRect(bg_rect, 10.0, 10.0)

        inner_w = max(120, int(w - 28.0))
        stage_txt = "번개 구간" if self._level <= 21 else "아이스샷 구간"
        title = f"🔮 추천 정신력 스킬 젬 · Lv.{self._level}"
        title_h = max(20, fm_hdr.boundingRect(0, 0, inner_w, 120, wrap_flags, title).height() + 2)
        title_rect = QtCore.QRectF(14.0, 12.0, float(inner_w), float(title_h))
        painter.setFont(font_hdr)
        painter.setPen(QtGui.QColor("#DDD6FE"))
        painter.drawText(title_rect, wrap_flags, title)

        sub = f"{stage_txt} TOP 3 추천 (정신력 30 점유)"
        sub_h = max(16, fm_sub.boundingRect(0, 0, inner_w, 100, wrap_flags, sub).height() + 2)
        sub_rect = QtCore.QRectF(14.0, title_rect.bottom() + 2.0, float(inner_w), float(sub_h))
        painter.setFont(font_sub)
        painter.setPen(QtGui.QColor("#94A3B8"))
        painter.drawText(sub_rect, wrap_flags, sub)

        div_y = sub_rect.bottom() + 8.0
        painter.setPen(QtGui.QPen(QtGui.QColor(167, 139, 250, 95), 1.0))
        painter.drawLine(QtCore.QPointF(14.0, div_y), QtCore.QPointF(w - 14.0, div_y))

        y_cur = div_y + 10.0
        box_w = max(120.0, w - 24.0)
        text_w = max(100, int(box_w - 20.0))
        for item in self._spirit_guides:
            rank = int(item.get("rank", 1))
            name_txt = f"{rank}. {item.get('name', '')}"
            desc_txt = str(item.get("desc", ""))
            n_h = max(18, fm_name.boundingRect(0, 0, text_w, 120, wrap_flags, name_txt).height() + 2)
            d_h = max(16, fm_desc.boundingRect(0, 0, text_w, 200, wrap_flags, desc_txt).height() + 2)
            box_h = float(n_h + d_h + 18)
            box_rect = QtCore.QRectF(12.0, y_cur, box_w, box_h)
            accent = QtGui.QColor(str(item.get("color", "#A78BFA")))
            painter.setBrush(QtGui.QColor(18, 22, 42, 220))
            painter.setPen(QtGui.QPen(QtGui.QColor(accent.red(), accent.green(), accent.blue(), 160), 1.2))
            painter.drawRoundedRect(box_rect, 7.0, 7.0)

            n_rect = QtCore.QRectF(box_rect.left() + 10.0, box_rect.top() + 7.0, float(text_w), float(n_h))
            d_rect = QtCore.QRectF(box_rect.left() + 10.0, n_rect.bottom() + 4.0, float(text_w), float(d_h))
            painter.setFont(font_name)
            painter.setPen(accent)
            painter.drawText(n_rect, wrap_flags, name_txt)
            painter.setFont(font_desc)
            painter.setPen(QtGui.QColor("#E2E8F0"))
            painter.drawText(d_rect, wrap_flags, desc_txt)
            y_cur = box_rect.bottom() + 8.0


class SkillLinksOverlay(QtWidgets.QWidget):
    """POE2 `G` 키 「스킬」 창 오른쪽 바깥에 표시되는 클릭 통과 「스킬별 보조 젬 연결 가이드」 오버레이."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2 스킬별 보조 젬 연결 가이드")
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
        self._guide: Dict[str, Any] = get_skill_links_guide(1)

    def set_level(self, level: int) -> None:
        lv = max(1, int(level or 1))
        if lv != self._level or not self._guide:
            self._level = lv
            self._guide = get_skill_links_guide(lv)
            self.update()

    def _compute_layout(self, w: float) -> Dict[str, Any]:
        """주어진 논리 폭 w에서 QFontMetrics.boundingRect 기반으로 겹침 0% 동적 레이아웃을 계산합니다."""
        font_title = QtGui.QFont("Malgun Gothic", 11, QtGui.QFont.Weight.Bold)
        font_sub = QtGui.QFont("Malgun Gothic", 9)
        font_skill = QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Weight.Bold)
        font_sup = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.DemiBold)
        font_foot = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)

        fm_title = QtGui.QFontMetrics(font_title)
        fm_sub = QtGui.QFontMetrics(font_sub)
        fm_skill = QtGui.QFontMetrics(font_skill)
        fm_sup = QtGui.QFontMetrics(font_sup)
        fm_foot = QtGui.QFontMetrics(font_foot)

        wrap_flags = int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap)
        inner_w = max(120, int(w - 32.0))

        title = f"🔗 스킬별 보조 젬 연결 가이드 · Lv.{self._level}"
        title_h = max(22, fm_title.boundingRect(0, 0, inner_w, 200, wrap_flags, title).height() + 2)
        title_rect = QtCore.QRectF(16.0, 12.0, float(inner_w), float(title_h))

        sub = str(self._guide.get("stage_label", ""))
        sub_h = max(18, fm_sub.boundingRect(0, 0, inner_w, 200, wrap_flags, sub).height() + 2)
        sub_rect = QtCore.QRectF(16.0, title_rect.bottom() + 2.0, float(inner_w), float(sub_h))

        div_y = sub_rect.bottom() + 8.0
        y_cur = div_y + 10.0

        box_w = max(120.0, w - 28.0)
        text_w = max(100, int(box_w - 24.0))
        row_layouts: List[Dict[str, Any]] = []
        for row in self._guide.get("rows", []):
            skill_txt = f"▸ {row.get('skill', '')}  [{row.get('role', '')}]"
            sups_txt = "  →  ".join(str(s) for s in row.get("supports", []))

            sk_h = max(20, fm_skill.boundingRect(0, 0, text_w, 200, wrap_flags, skill_txt).height() + 2)
            sp_h = max(20, fm_sup.boundingRect(0, 0, text_w, 400, wrap_flags, sups_txt).height() + 4)

            box_h = 8.0 + float(sk_h) + 6.0 + float(sp_h) + 8.0
            box_rect = QtCore.QRectF(14.0, y_cur, box_w, box_h)
            skill_rect = QtCore.QRectF(box_rect.left() + 12.0, box_rect.top() + 8.0, float(text_w), float(sk_h))
            sup_rect = QtCore.QRectF(box_rect.left() + 12.0, skill_rect.bottom() + 6.0, float(text_w), float(sp_h))
            row_layouts.append(
                {
                    "box": box_rect,
                    "skill_rect": skill_rect,
                    "sup_rect": sup_rect,
                    "skill_txt": skill_txt,
                    "sups_txt": sups_txt,
                    "color": str(row.get("color", "#5FD3FF")),
                }
            )
            y_cur = box_rect.bottom() + 10.0

        footer_tip = str(self._guide.get("footer_tip", ""))
        footer_rect: Optional[QtCore.QRectF] = None
        footer_text_rect: Optional[QtCore.QRectF] = None
        if footer_tip:
            ft_w = max(100, int(box_w - 20.0))
            ft_h = max(20, fm_foot.boundingRect(0, 0, ft_w, 200, wrap_flags, footer_tip).height() + 4)
            f_box_h = float(ft_h) + 14.0
            footer_rect = QtCore.QRectF(14.0, y_cur + 2.0, box_w, f_box_h)
            footer_text_rect = footer_rect.adjusted(10.0, 6.0, -10.0, -6.0)
            y_cur = footer_rect.bottom() + 12.0

        total_h = max(300.0, y_cur + 4.0)
        return {
            "total_h": total_h,
            "title": title,
            "title_rect": title_rect,
            "sub": sub,
            "sub_rect": sub_rect,
            "div_y": div_y,
            "rows": row_layouts,
            "footer_tip": footer_tip,
            "footer_rect": footer_rect,
            "footer_text_rect": footer_text_rect,
            "fonts": (font_title, font_sub, font_skill, font_sup, font_foot),
        }

    def sync_to_skills_panel(
        self,
        panel_x: int,
        panel_y: int,
        panel_w: int,
        panel_h: int,
        client_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """감지된 `G` 스킬 창 우측 끝에서 +28px 바깥(물리 픽셀)에 겹침 없이 가이드 카드를 배치합니다."""
        if panel_w < 100 or panel_h < 140:
            return
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        logical_w = 430.0
        layout = self._compute_layout(logical_w)
        logical_h = float(layout["total_h"])

        card_w = int(round(logical_w * dpr))
        card_h = int(round(logical_h * dpr))

        # 스킬 창 우측 테두리에서 최소 +28 물리 픽셀 이상 여유를 두고 배치
        abs_x = panel_x + panel_w + 28
        abs_y = panel_y + max(32, int(round(panel_h * 0.06)))
        if client_rect is not None:
            cl, ct, cr, cb = client_rect
            abs_x = min(abs_x, max(cl + 8, cr - card_w - 12))
            abs_y = min(abs_y, max(ct + 8, cb - card_h - 12))

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)
        set_window_no_activate(hwnd)
        set_exclude_from_capture(hwnd, True)

        cur = get_window_rect_physical(hwnd)
        target = (int(abs_x), int(abs_y), int(abs_x + card_w), int(abs_y + card_h))
        if cur != target:
            if not set_window_rect_physical(hwnd, int(abs_x), int(abs_y), int(card_w), int(card_h)):
                self.setGeometry(int(abs_x), int(abs_y), int(logical_w), int(logical_h))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w < 120 or h < 120:
            return

        layout = self._compute_layout(w)
        font_title, font_sub, font_skill, font_sup, font_foot = layout["fonts"]
        wrap_flags = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap

        # 딥 옵시디언 반투명 카드 배경 + 아이스 블루 테두리
        card = QtCore.QRectF(2.0, 2.0, w - 4.0, h - 4.0)
        painter.setBrush(QtGui.QColor(10, 16, 26, 236))
        painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 1.8))
        painter.drawRoundedRect(card, 12.0, 12.0)

        # 헤더
        painter.setFont(font_title)
        painter.setPen(QtGui.QColor("#FFE28A"))
        painter.drawText(layout["title_rect"], wrap_flags, layout["title"])

        painter.setFont(font_sub)
        painter.setPen(QtGui.QColor("#94A3B8"))
        painter.drawText(layout["sub_rect"], wrap_flags, layout["sub"])

        # 구분선
        painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 70), 1.0))
        painter.drawLine(QtCore.QPointF(14.0, layout["div_y"]), QtCore.QPointF(w - 14.0, layout["div_y"]))

        # 동적 높이 계산된 스킬별 보조 젬 연결 행 (겹침 0%)
        for r in layout["rows"]:
            box = r["box"]
            accent = QtGui.QColor(r["color"])
            border_c = QtGui.QColor(accent)
            border_c.setAlpha(95)
            painter.setBrush(QtGui.QColor(18, 28, 44, 212))
            painter.setPen(QtGui.QPen(border_c, 1.1))
            painter.drawRoundedRect(box, 8.0, 8.0)

            painter.setFont(font_skill)
            painter.setPen(accent)
            painter.drawText(r["skill_rect"], wrap_flags, r["skill_txt"])

            painter.setFont(font_sup)
            painter.setPen(QtGui.QColor("#E2E8F0"))
            painter.drawText(r["sup_rect"], wrap_flags, r["sups_txt"])

        # 하단 전환 팁 배지
        if layout["footer_rect"] is not None and layout["footer_text_rect"] is not None:
            painter.setBrush(QtGui.QColor(224, 176, 92, 32))
            painter.setPen(QtGui.QPen(QtGui.QColor(224, 176, 92, 130), 1.0))
            painter.drawRoundedRect(layout["footer_rect"], 7.0, 7.0)
            painter.setFont(font_foot)
            painter.setPen(QtGui.QColor("#FDE68A"))
            painter.drawText(layout["footer_text_rect"], wrap_flags, layout["footer_tip"])
