"""실제 POE2 인게임 UI와 동일한 다크·황금 석판 테마의 인앱 시각 위젯 3종.

- InAppPassiveTreeWidget: 앱 내 인터랙티브 패시브 스킬트리 (드래그 패닝 · 휠 줌 · 클릭 체크 · 순서 번호 · 공식 한글 툴팁)
- InAppSkillGuideWidget: 실제 POE2 스킬(G) 5소켓 행 + 젬 가공(활) 7행 23개 카드 그리드 + 정신력 스킬 젬 TOP 3
- InAppEquipmentPaperdollWidget: 실제 POE2 소지품창 10슬롯 2D 종이인형(Paperdoll) 장비 추천/장착 현황
"""
from __future__ import annotations

from collections import deque
import difflib
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
import urllib.parse
import urllib.request
import webbrowser

from PySide6 import QtCore, QtGui, QtWidgets
from trade_price import DEFAULT_LEAGUE as _TRADE_DEFAULT_LEAGUE, TRADE_BASE as _KAKAO_TRADE_BASE
from win_utils import open_trade_url_single_tab

from gem_cutting_overlay import (
    BOW_GEM_GRID,
    get_gem_uncut_requirement,
    get_recommended_bow_gems,
    get_recommended_spirit_gems,
    get_skill_links_guide,
)
from data_loader import GuideDataStore
from passive_canvas import compute_unallocated_node_order
from poe2_full_tree import (
    FRAME_KEYS_BY_KIND,
    load_full_passive_tree,
    resolve_tree_asset_path,
)


def _resolve_data_file(filename: str) -> Path:
    candidates = [
        Path(__file__).resolve().parent / "data" / filename,
        Path(sys.executable).resolve().parent / "data" / filename,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "data" / filename)
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def _resolve_data_subdir(subdir: str) -> Path:
    candidates = [
        Path(__file__).resolve().parent / "data" / subdir,
        Path(sys.executable).resolve().parent / "data" / subdir,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "data" / subdir)
    for p in candidates:
        if p.is_dir():
            return p
    return candidates[0]


_GEM_ICON_INDEX: Optional[Dict[str, str]] = None
_ITEM_ICON_INDEX: Optional[Dict[str, str]] = None
_GEM_PM_CACHE: Dict[str, QtGui.QPixmap] = {}
_ITEM_PM_CACHE: Dict[str, QtGui.QPixmap] = {}


_GEM_ALIAS_TO_CANONICAL: Dict[str, str] = {
    "토네이도": "회오리 사격",
    "토네이도 샷": "회오리 사격",
    "회오리사격": "회오리 사격",
    "tornado": "회오리 사격",
    "tornado shot": "회오리 사격",
    "스나이프": "저격",
    "snipe": "저격",
    "얼음화살": "얼음 화살",
    "아이스샷": "얼음 화살",
    "ice shot": "얼음 화살",
}

_DEFAULT_STAGE_LEVEL_BOUNDS: Dict[str, Tuple[int, int]] = {
    "stage1_act1_2_lightning": (1, 13),
    "stage2_act3_iceshot_swap": (14, 40),
    "stage3_act4_6_freeze_complete": (41, 64),
    "stage4_early_mapping_noncrit": (65, 79),
    "stage5_endgame_crit_hybrid_swap": (80, 89),
    "stage6_highend_onebutton": (90, 100),
}

_LATE_CRIT_SUPPORT_NAMES: frozenset[str] = frozenset({"초치명타", "치명타 피해 증가"})


def nonoverlap_stage_bounds(level: int) -> Tuple[int, int, str]:
    lv = max(1, int(level or 1))
    if lv <= 13:
        return (1, 13, "Lv.1~13")
    if lv <= 40:
        return (14, 40, "Lv.14~40")
    if lv <= 64:
        return (41, 64, "Lv.41~64")
    if lv <= 79:
        return (65, 79, "Lv.65~79")
    if lv <= 89:
        return (80, 89, "Lv.80~89")
    return (90, 100, "Lv.90+")


def match_passive_stage_for_level(stages: Iterable[Dict[str, Any]], level: int) -> Dict[str, Any]:
    stage_list = [s for s in stages if isinstance(s, dict)]
    if not stage_list:
        return {}
    lv = max(1, int(level or 1))
    resolved: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, st in enumerate(stage_list):
        sid = str(st.get("id", "") or "")
        if sid in _DEFAULT_STAGE_LEVEL_BOUNDS:
            lo, hi = _DEFAULT_STAGE_LEVEL_BOUNDS[sid]
        else:
            lo = int(st.get("level_min", 1) or 1)
            hi = int(st.get("level_max", 100) or 100)
            if idx + 1 < len(stage_list):
                nxt = stage_list[idx + 1]
                nxt_sid = str(nxt.get("id", "") or "")
                nxt_lo = (
                    _DEFAULT_STAGE_LEVEL_BOUNDS[nxt_sid][0]
                    if nxt_sid in _DEFAULT_STAGE_LEVEL_BOUNDS
                    else int(nxt.get("level_min", 100) or 100)
                )
                if hi >= nxt_lo:
                    hi = max(lo, nxt_lo - 1)
        resolved.append((lo, hi, st))
    for lo, hi, st in resolved:
        if lo <= lv <= hi:
            return st
    if lv < resolved[0][0]:
        return resolved[0][2]
    return resolved[-1][2]


def _load_skill_gem_guide_from_store(store: Optional[GuideDataStore]) -> Dict[str, Any]:
    if store is not None:
        cached = getattr(store, "skill_gem_guide", None)
        if isinstance(cached, dict) and cached.get("gems"):
            return cached
        p = Path(store.data_dir) / "skill_gem_guide.json"
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
    fallback_p = _resolve_data_file("skill_gem_guide.json")
    if fallback_p.is_file():
        try:
            raw = json.loads(fallback_p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {"stages": [], "gems": []}


def _find_store_gem(guide: Dict[str, Any], gem_id: str, names: Tuple[str, ...]) -> Dict[str, Any]:
    norm_targets = {n.strip().lower() for n in names if n}
    for g in guide.get("gems") or ():
        if not isinstance(g, dict):
            continue
        if str(g.get("id", "")).strip().lower() == gem_id.lower():
            return g
        cands = [str(g.get("name_ko", "")), str(g.get("name_en", ""))] + [
            str(a) for a in (g.get("aliases") or ())
        ]
        if any(c.strip().lower() in norm_targets for c in cands if c):
            return g
    return {}


def _format_support_with_level(name: str) -> str:
    clean = str(name or "").strip()
    if not clean:
        return ""
    if "(Lv." in clean:
        return clean
    req = get_gem_uncut_requirement(clean)
    return f"{clean}(Lv.{req['char_level']})"


def derive_default_deadeye_skills(
    level: int,
    store: Optional[GuideDataStore] = None,
) -> Dict[str, Any]:
    lv = max(1, int(level or 1))
    lo, hi, range_label = nonoverlap_stage_bounds(lv)
    guide = _load_skill_gem_guide_from_store(store)

    ice_entry = _find_store_gem(guide, "ice_shot", ("얼음 화살", "ice shot", "아이스샷"))
    snipe_entry = _find_store_gem(guide, "snipe", ("저격", "snipe", "스나이프"))
    tornado_entry = _find_store_gem(
        guide,
        "tornado_shot",
        ("회오리 사격", "토네이도", "토네이도 샷", "tornado shot"),
    )

    ice_name = str(ice_entry.get("name_ko") or "얼음 화살").strip()
    ice_lv = int(ice_entry.get("min_level", 14) or 14)

    snipe_name = str(snipe_entry.get("name_ko") or "저격").strip()
    snipe_lv = int(snipe_entry.get("min_level", 6) or 6)

    tornado_name = str(tornado_entry.get("name_ko") or "회오리 사격").strip()
    raw_tornado_lv = int(tornado_entry.get("min_level", 41) or 41)
    tornado_lv = min(raw_tornado_lv, 41) if raw_tornado_lv > 0 else 41
    tornado_dex = int(tornado_entry.get("req_dex", tornado_entry.get("dex", 74)) or 74)
    tornado_uncut = int(tornado_entry.get("uncut_level", 11) or 11)
    raw_tornado_sups = list(tornado_entry.get("recommended_supports") or ["빠른 공격 I", "효율 I"])
    roman_tier_order = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
    family_order: List[str] = []
    family_entries: Dict[str, List[Dict[str, Any]]] = {}
    for sup in raw_tornado_sups:
        raw_text = str(sup or "").strip()
        base_sup = _clean_gem_lookup_name(raw_text)
        if not base_sup:
            continue
        if lv < 80 and base_sup in _LATE_CRIT_SUPPORT_NAMES:
            continue
        formatted = _format_support_with_level(raw_text)
        if not formatted:
            continue
        m_tier = re.match(r"^(.*?)\s+([IV]+)$", base_sup)
        if m_tier and m_tier.group(2) in roman_tier_order:
            family = m_tier.group(1).strip()
            tier_num = roman_tier_order[m_tier.group(2)]
        else:
            family = base_sup
            tier_num = 0
        req_char_lv = int(get_gem_uncut_requirement(base_sup).get("char_level", 1) or 1)
        if family not in family_entries:
            family_order.append(family)
            family_entries[family] = []
        if not any(item["base_sup"] == base_sup for item in family_entries[family]):
            family_entries[family].append(
                {
                    "base_sup": base_sup,
                    "formatted": formatted,
                    "tier_num": tier_num,
                    "char_level": req_char_lv,
                }
            )

    tornado_sups: List[str] = []
    tornado_support_notes: Dict[str, str] = {}
    for family in family_order:
        entries = family_entries[family]
        if len(entries) == 1:
            winner = entries[0]
        else:
            available = [item for item in entries if item["char_level"] <= lv]
            if available:
                winner = max(available, key=lambda item: (item["tier_num"], item["char_level"]))
            else:
                winner = min(entries, key=lambda item: (item["char_level"], item["tier_num"]))
            replaced = [
                item["base_sup"]
                for item in entries
                if item["base_sup"] != winner["base_sup"]
                and (item["tier_num"], item["char_level"]) < (winner["tier_num"], winner["char_level"])
            ]
            if replaced:
                tornado_support_notes[winner["formatted"]] = (
                    f"{winner['base_sup']} 확보 전에는 {', '.join(replaced)} 임시 사용 후 교체합니다."
                )
        if winner["formatted"] not in tornado_sups:
            tornado_sups.append(winner["formatted"])
    if not tornado_sups:
        tornado_sups = ["빠른 공격 I(Lv.1)", "효율 I(Lv.14)"]

    active_core: List[Dict[str, Any]] = []
    if lv >= ice_lv:
        active_core.append(
            {
                "id": "ice_shot",
                "name_ko": ice_name,
                "min_level": ice_lv,
                "uncut_level": 5,
                "role": "맵핑 주력",
            }
        )
    if lv >= snipe_lv:
        active_core.append(
            {
                "id": "snipe",
                "name_ko": snipe_name,
                "min_level": snipe_lv,
                "uncut_level": 3,
                "role": "보스 주력",
            }
        )
    if lv >= tornado_lv:
        active_core.append(
            {
                "id": "tornado_shot",
                "name_ko": tornado_name,
                "min_level": tornado_lv,
                "req_dex": tornado_dex,
                "uncut_level": tornado_uncut,
                "role": f"보스 보조 (민첩 {tornado_dex})",
                "supports": tornado_sups,
                "support_notes": dict(tornado_support_notes),
            }
        )

    if lv <= 13:
        stage_title = f"{range_label} 초반 번개 육성 구간"
        combo_guide = (
            "초반 운용: 번개 화살과 피뢰침으로 진행하며 Lv.6부터 저격으로 보스를 마무리하고 "
            "Lv.14 도달 시 얼음 화살로 전환합니다."
        )
        short_summary = f"{range_label} 핵심 스킬: 번개 화살, {snipe_name}(Lv.{snipe_lv} 보스 주력)"
    elif lv <= 40:
        stage_title = f"{range_label} 얼음 화살과 저격 전환 구간"
        combo_guide = (
            f"보스 운용: {ice_name}로 동결 후 {snipe_name} 집중 유지, 완벽한 타이밍에 직접 명중해 "
            f"동결 소모로 폭발 강화합니다. Lv.{tornado_lv} 민첩 {tornado_dex} 미가공 스킬 {tornado_uncut}레벨 도달 시 "
            f"{tornado_name}을 추가합니다."
        )
        short_summary = (
            f"{range_label} 핵심 스킬: {ice_name}(Lv.{ice_lv}), {snipe_name}(Lv.{snipe_lv} 보스 주력) | "
            f"Lv.{tornado_lv}에 {tornado_name}(민첩 {tornado_dex}, 미가공 스킬 {tornado_uncut}레벨) 해금"
        )
    elif lv <= 64:
        stage_title = f"{range_label} 얼음 화살, 저격, 회오리 사격 완성 구간"
        combo_guide = (
            f"보스 운용: 보스 근처에 회오리 1개를 세우고 {ice_name}을 회오리에 쏴 파편과 동결을 쌓은 뒤 "
            f"사선을 비켜 동결된 보스를 {snipe_name}으로 완벽한 타이밍에 직접 명중해 동결 소모 폭발로 마무리합니다."
        )
        short_summary = (
            f"{range_label} 3스킬 구성: {ice_name}(Lv.{ice_lv}), {snipe_name}(Lv.{snipe_lv} 보스 주력), "
            f"{tornado_name}(Lv.{tornado_lv} 민첩 {tornado_dex} 미가공 스킬 {tornado_uncut}레벨) | "
            "보스 근처 회오리 1개에 얼음 화살 사격 후 사선을 비켜 동결된 보스를 저격으로 직접 명중"
        )
    elif lv <= 79:
        stage_title = f"{range_label} 초반 맵핑 비치명타 안정화 구간"
        combo_guide = (
            f"보스 운용: 보스 근처에 회오리 1개를 세우고 {ice_name}을 회오리에 쏴 동결을 쌓은 뒤 "
            f"사선을 비켜 동결된 보스를 {snipe_name}으로 완벽한 타이밍에 직접 명중해 동결 소모 폭발로 마무리합니다."
        )
        short_summary = (
            f"{range_label} 3스킬 구성: {ice_name}(Lv.{ice_lv}), {snipe_name}(Lv.{snipe_lv} 보스 주력), "
            f"{tornado_name}(Lv.{tornado_lv} 민첩 {tornado_dex} 미가공 스킬 {tornado_uncut}레벨)"
        )
    elif lv <= 89:
        stage_title = f"{range_label} 엔드게임 치명타와 회피/ES 전환 구간"
        combo_guide = (
            f"보스 운용: 보스 근처에 회오리 1개를 세우고 {ice_name}을 회오리에 쏴 동결을 쌓은 뒤 "
            f"사선을 비켜 동결된 보스를 {snipe_name}으로 완벽한 타이밍에 직접 명중해 동결 소모 폭발로 마무리합니다."
        )
        short_summary = (
            f"{range_label} 3스킬 구성: {ice_name}(Lv.{ice_lv}), {snipe_name}(Lv.{snipe_lv} 보스 주력), "
            f"{tornado_name}(Lv.{tornado_lv} 민첩 {tornado_dex} 미가공 스킬 {tornado_uncut}레벨)"
        )
    else:
        stage_title = f"{range_label} 하이엔드 최종 세팅 구간"
        combo_guide = (
            f"보스 운용: 보스 근처에 회오리 1개를 세우고 {ice_name}을 회오리에 쏴 동결을 쌓은 뒤 "
            f"사선을 비켜 동결된 보스를 {snipe_name}으로 완벽한 타이밍에 직접 명중해 동결 소모 폭발로 마무리합니다."
        )
        short_summary = (
            f"{range_label} 3스킬 구성: {ice_name}(Lv.{ice_lv}), {snipe_name}(Lv.{snipe_lv} 보스 주력), "
            f"{tornado_name}(Lv.{tornado_lv} 민첩 {tornado_dex} 미가공 스킬 {tornado_uncut}레벨)"
        )

    return {
        "level": lv,
        "stage_min": lo,
        "stage_max": hi,
        "stage_range": range_label,
        "stage_label": stage_title,
        "active_core": active_core,
        "tornado_meta": {
            "name_ko": tornado_name,
            "min_level": tornado_lv,
            "req_dex": tornado_dex,
            "uncut_level": tornado_uncut,
            "supports": tornado_sups,
            "support_notes": dict(tornado_support_notes),
        },
        "combo_guide": combo_guide,
        "short_summary": short_summary,
    }


def _clean_gem_lookup_name(raw: str) -> str:
    s = str(raw or "").strip()
    if "·" in s:
        s = s.split("·", 1)[0].strip()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    return _GEM_ALIAS_TO_CANONICAL.get(s.lower(), s)


def resolve_gem_icon_pixmap(gem_name: str) -> Optional[QtGui.QPixmap]:
    """실제 POE2 젬 아이콘(data/gem_icons/*.webp)을 QPixmap으로 로드·캐시해 반환합니다."""
    global _GEM_ICON_INDEX
    gem_dir = _resolve_data_subdir("gem_icons")
    if _GEM_ICON_INDEX is None:
        idx_path = gem_dir / "index.json"
        try:
            _GEM_ICON_INDEX = json.loads(idx_path.read_text(encoding="utf-8-sig")) if idx_path.is_file() else {}
        except Exception:
            _GEM_ICON_INDEX = {}

    key = _clean_gem_lookup_name(gem_name)
    if not key:
        return None
    if key in _GEM_PM_CACHE:
        return _GEM_PM_CACHE[key]

    fname = _GEM_ICON_INDEX.get(key)
    if not fname:
        # 부분 매칭 (예: "빠른 공격" -> "빠른 공격 I", "살을 에는 서리" -> "살을 에는 서리 I")
        for k, v in _GEM_ICON_INDEX.items():
            if k == key or k.startswith(key) or key.startswith(k):
                fname = v
                break
    if not fname:
        return None
    p = gem_dir / fname
    if not p.is_file():
        return None
    pm = QtGui.QPixmap(str(p))
    if pm.isNull():
        return None
    _GEM_PM_CACHE[key] = pm
    return pm


def resolve_item_icon_pixmap(item_name: str = "", slot_key: str = "") -> Optional[QtGui.QPixmap]:
    """실제 POE2 아이템 이미지(data/item_icons/*.webp)를 QPixmap으로 로드·캐시해 반환합니다."""
    global _ITEM_ICON_INDEX
    item_dir = _resolve_data_subdir("item_icons")
    if _ITEM_ICON_INDEX is None:
        idx_path = item_dir / "index.json"
        try:
            _ITEM_ICON_INDEX = json.loads(idx_path.read_text(encoding="utf-8-sig")) if idx_path.is_file() else {}
        except Exception:
            _ITEM_ICON_INDEX = {}

    clean_name = str(item_name or "").strip()
    cache_key = f"{clean_name}|{slot_key}"
    if cache_key in _ITEM_PM_CACHE:
        return _ITEM_PM_CACHE[cache_key]

    fname = _ITEM_ICON_INDEX.get(clean_name)
    if not fname and clean_name:
        for k, v in _ITEM_ICON_INDEX.items():
            if not k.startswith("_slot_") and (k in clean_name or clean_name in k):
                fname = v
                break
    if not fname and slot_key:
        slot_norm = "ring" if slot_key in ("ring1", "ring2") else slot_key
        fname = _ITEM_ICON_INDEX.get(f"_slot_{slot_norm}")
    if not fname:
        return None
    p = item_dir / fname
    if not p.is_file():
        return None
    pm = QtGui.QPixmap(str(p))
    if pm.isNull():
        return None
    _ITEM_PM_CACHE[cache_key] = pm
    return pm


# Lv.1~13 초반 번개 화살 전용 노드 7개 + 아래쪽 번개 클러스터 막다른 이동 길목 6개
# (Lv.14+ 얼음 화살 전환 시 추천 제외, 이미 찍었으면 리스펙 반환 대상)
_EARLY_LIGHTNING_ONLY_IDS: frozenset[str] = frozenset(
    {
        "27875",
        "42065",
        "30372",
        "31345",
        "55400",
        "54176",
        "55463",
        "6772",
        "60505",
        "28050",
        "63888",
        "35901",
        "41096",
    }
)

_WIDOWHAIL_ICESHOT_BOOST_IDS: frozenset[str] = frozenset(
    {
        # 살을 에는 서리 (Biting Frost) 최단 경로
        "14658",
        "12253",
        "35696",
        "10267",
        "8456",
        "38329",
        # 폭풍 팽창 (Storm Swell, 냉기 관통 +15%) 최단 경로
        "32183",
        "4806",
        "336",
        # 감싼 화살통 (Wrapped Quiver, 화살통 보너스 +32%) 최단 경로
        "1020",
        "54631",
        "30132",
    }
)

# 깊은 동결(16142) 7칸 빈 이동 길목은 후반(Lv.41+)으로 연기
_DEEP_FREEZE_DEFERRED_IDS: frozenset[str] = frozenset(
    {"41017", "14262", "15671", "48773", "27705", "20787", "5390", "16142"}
)

# 얼음 화살과 무관한 중독(Stacking Toxins) 클러스터 영구 제외
_POISON_UNRELATED_IDS: frozenset[str] = frozenset({"6951", "23608", "24401", "63759"})

_NOTABLE_REASON_MAP: Dict[str, str] = {
    "12611": "얼음 화살(냉각·동결) + 원소 피해로 상태 이상 2~3종 유발 시 피해 +40~60% 핵심 딜 노드",
    "49220": "스킬 속도 +8%로 얼음 화살 연사력·기동력 대폭 상승",
    "42781": "투사체 관통 + 피해 증가로 얼음 화살 몹 무리 정리 속도 극대화",
    "62984": "회피 + 에너지 보호막 동시 상승으로 초반 생존력 보강",
    "38329": "살을 에는 서리 — 동결된 적에게 치명타·냉기 화력 대폭 증폭, 얼음 화살 보스 폭딜 핵심 노드",
    "336": "폭풍 팽창 — 냉기 관통 +15%로 저항 높은 액트·맵 보스에게 얼음 화살 실질 딜 대폭 상승",
    "30132": "감싼 화살통: 장착 화살통 보너스 +32%로 화살통 공격 고정 피해와 공격 속도, 스킬 레벨 효율을 높이는 핵심 노드",
}


def _is_attribute_node(nd: Dict[str, Any]) -> bool:
    name_low = str(nd.get("name", "") or "").strip().lower()
    if name_low == "attribute" or "능력치" in str(nd.get("name_ko", "") or ""):
        return True
    stats_txt = " ".join(str(s) for s in (nd.get("stats") or ())).lower()
    return ("아무 능력치" in stats_txt) or ("choose an attribute" in stats_txt)


def _prune_dead_end_travel_nodes(
    target_ids: Iterable[str],
    nodes_dict: Dict[str, Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
    origin_id: str,
    prune_lightning: bool = True,
) -> Set[str]:
    """target_ids 서브그래프에서 origin_id가 아닌 막다른 normal 리프(Attribute / 번개 전용)를 반복 가지치기합니다."""
    remaining: Set[str] = {str(x) for x in target_ids if str(x) in nodes_dict}
    if not remaining:
        return remaining

    adj: Dict[str, Set[str]] = {nid: set() for nid in remaining}
    for e in edges:
        if not isinstance(e, dict):
            continue
        u = str(e.get("u", ""))
        v = str(e.get("v", ""))
        if u in adj and v in adj and u != v:
            adj[u].add(v)
            adj[v].add(u)

    origin = str(origin_id)
    while True:
        to_remove: List[str] = []
        for nid in list(remaining):
            if nid == origin:
                continue
            if len(adj.get(nid, ())) > 1:
                continue
            nd = nodes_dict.get(nid) or {}
            kind = str(nd.get("kind", "normal") or "normal").lower()
            if kind != "normal":
                continue
            stats_txt = " ".join(str(s) for s in (nd.get("stats") or ())).lower()
            name_txt = f"{nd.get('name_ko', '')} {nd.get('name', '')}".lower()
            combined = f"{name_txt} {stats_txt}"
            is_attr = _is_attribute_node(nd)
            is_light_only = prune_lightning and (
                any(k in combined for k in ("감전", "번개", "lightning", "shock"))
                and not any(k in combined for k in ("냉기", "얼음", "원소", "cold", "elemental"))
            )
            if is_attr or is_light_only:
                to_remove.append(nid)
        if not to_remove:
            break
        for nid in to_remove:
            remaining.discard(nid)
            for nb in list(adj.get(nid, ())):
                adj[nb].discard(nid)
            adj.pop(nid, None)

    # origin_id로부터 1-hop 도달 가능한 연결 컴포넌트만 유지해 연기/제외된 분기 너머 고립 섬 노드 제거
    if origin in remaining:
        reachable: Set[str] = {origin}
        q_conn: deque[str] = deque([origin])
        while q_conn:
            cur = q_conn.popleft()
            for nb in adj.get(cur, ()):
                if nb in remaining and nb not in reachable:
                    reachable.add(nb)
                    q_conn.append(nb)
        remaining = reachable
    return remaining


def build_passive_node_reason(
    node_id: str,
    nd: Dict[str, Any],
    target_ids: Set[str],
    allocated_ids: Set[str],
    remove_ids: Set[str],
    nodes_dict: Dict[str, Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
) -> str:
    """얼음 화살 레인저 빌드 관점에서 모든 패시브 노드의 구체적인 한국어 추천/선택 이유를 생성합니다."""
    nid = str(node_id)
    if nid in remove_ids:
        return "Lv.14+ 얼음 화살 전환 후 불필요한 초반 번개/이동 노드 — 반환 권장"
    if nid in _NOTABLE_REASON_MAP:
        return _NOTABLE_REASON_MAP[nid]

    kind = str(nd.get("kind", "normal") or "normal").lower()
    if kind in ("class_start", "start", "origin"):
        return "레인저 패시브 스킬트리 시작점 (모든 추천 경로의 출발 노드)"
    if kind in ("socket", "jewel"):
        return "주얼 소켓 — 화살통·냉기·공격 속도·생존 옵션을 챙기는 핵심 확장 슬롯"

    stats_list = [str(s) for s in (nd.get("stats") or ())]
    stats_txt = " ".join(stats_list).lower()
    name_ko = str(nd.get("name_ko") or nd.get("name", "") or "").strip()

    # Attribute 이동 길목 노드: target_ids 안에서 BFS로 가장 가까운 추천 주요/핵심 패시브 탐색
    if _is_attribute_node(nd):
        if nid in target_ids:
            adj: Dict[str, List[str]] = {}
            for e in edges:
                if not isinstance(e, dict):
                    continue
                u, v = str(e.get("u", "")), str(e.get("v", ""))
                if u in target_ids and v in target_ids:
                    adj.setdefault(u, []).append(v)
                    adj.setdefault(v, []).append(u)
            visited: Set[str] = {nid}
            q: deque[str] = deque([nid])
            nearest_notable: Optional[str] = None
            while q:
                cur = q.popleft()
                if cur != nid:
                    cnd = nodes_dict.get(cur) or {}
                    ck = str(cnd.get("kind", "normal") or "normal").lower()
                    if ck in ("notable", "keystone"):
                        nearest_notable = str(cnd.get("name_ko") or cnd.get("name", "") or cur).strip()
                        break
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            if nearest_notable:
                return f"'{nearest_notable}' 주요 패시브로 가는 최단 이동 길목 (+5 능력치로 젬·장비 요구치 보충)"
        return "다음 패시브 클러스터로 이동하며 젬·장비 요구 능력치(+5)를 보충하는 길목 노드"

    # 스탯 키워드 기반 맞춤형 이유 생성 (얼음 화살 레인저 기준)
    if any(k in stats_txt for k in ("화살통", "quiver")):
        return "화살통 보너스 증폭으로 활 빌드 최상위 화력·공속 효율을 끌어올리는 핵심 노드"
    if any(k in stats_txt for k in ("냉기", "동결", "냉각", "cold", "freeze", "chill")):
        return "얼음 화살의 냉기 피해·동결 축적을 직접 강화해 보스 제어력과 딜을 동시에 상승"
    if any(k in stats_txt for k in ("원소", "상태 이상", "elemental", "ailment")):
        return "얼음 화살의 원소 피해·상태 이상 효율을 올려 전체 화력을 안정적으로 강화"
    if any(k in stats_txt for k in ("번개 저항", "번개 피해", "lightning")):
        return "초반(Lv.1~13) 번개 화살 육성 구간 전용 보조 노드 (Lv.14+ 얼음 화살 전환 시 제외)"
    if any(k in stats_txt for k in ("관통", "갈라짐", "연쇄", "pierce", "fork", "chain")) and "저항" not in stats_txt:
        return "얼음 화살 투사체 관통·전파를 강화해 몹 무리 정리 속도를 크게 향상"
    if any(k in stats_txt for k in ("치명타", "critical", "crit")):
        return "얼음 화살 치명타 확률·피해 보너스를 높여 중후반 폭딜과 동결 발동률 강화"
    if any(k in stats_txt for k in ("공격 속도", "스킬 속도", "attack speed", "skill speed")):
        return "얼음 화살 연사 속도와 회피 반응성을 함께 끌어올리는 고효율 속도 노드"
    if any(k in stats_txt for k in ("투사체", "활", "projectile", "bow")):
        return "활·투사체 기본 피해를 직접 증폭해 얼음 화살과 보조 스킬 화력을 함께 강화"
    if any(k in stats_txt for k in ("이동 속도", "movement speed")):
        return "이동 속도 상승으로 맵핑 템포와 보스 패턴 회피력을 동시에 개선"
    if any(k in stats_txt for k in ("회피", "에너지 보호막", "생명력", "저항", "evasion", "energy shield", "life")):
        return "회피·보호막·생존력을 보강해 액트 및 맵핑 구간 급사를 방지"
    if any(k in stats_txt for k in ("마나", "mana")):
        return "얼음 화살 연속 사용 시 마나 유지력을 안정화해 끊김 없는 사냥 지원"
    if any(k in stats_txt for k in ("감전", "번개", "lightning", "shock")):
        return "초반 Lv.1~13 번개 화살 육성 구간 화력 보강 노드 (Lv.14+ 얼음 화살 전환 후 반환 가능)"

    if kind in ("notable", "keystone"):
        return f"'{name_ko}' 주요 패시브 — 얼음 화살 레인저 빌드의 화력·기동력·생존 밸런스 보강"
    if nid in target_ids:
        return "얼음 화살 레인저 추천 경로의 핵심 주요 패시브로 이어지는 시너지 노드"
    return "빌드 상황에 따라 공격·생존 스탯을 선택적으로 보강할 수 있는 보조 패시브 노드"


# ── 1. 인앱 패시브 스킬트리 (POE2 1.0 전체 4,481+ 노드 + 실제 게임 스프라이트·아크) ──
class _TreeSpriteAtlas:
    """실제 POE2 1.0 스프라이트 시트(skills/frame/group-background/background-ranger) 프로세스 공용 캐시."""

    _loaded: bool = False
    skills_pm: Optional[QtGui.QPixmap] = None
    frame_pm: Optional[QtGui.QPixmap] = None
    group_bg_pm: Optional[QtGui.QPixmap] = None
    ranger_bg_pm: Optional[QtGui.QPixmap] = None
    _circle_icon_cache: Dict[str, QtGui.QPixmap] = {}
    _frame_crop_cache: Dict[str, QtGui.QPixmap] = {}

    @classmethod
    def ensure_loaded(cls) -> None:
        if cls._loaded:
            return
        cls._loaded = True
        for attr, fname in (
            ("skills_pm", "skills.webp"),
            ("frame_pm", "frame.webp"),
            ("group_bg_pm", "group-background.webp"),
            ("ranger_bg_pm", "background-ranger.webp"),
        ):
            p = resolve_tree_asset_path(fname)
            if p.is_file():
                pm = QtGui.QPixmap(str(p))
                if not pm.isNull():
                    setattr(cls, attr, pm)

    @classmethod
    def get_circle_icon(cls, icon_key: str, uv_map: Dict[str, List[int]]) -> Optional[QtGui.QPixmap]:
        if not icon_key or cls.skills_pm is None:
            return None
        cached = cls._circle_icon_cache.get(icon_key)
        if cached is not None:
            return cached
        uv = uv_map.get(icon_key)
        if not uv or len(uv) < 4:
            return None
        x, y, w, h = int(uv[0]), int(uv[1]), int(uv[2]), int(uv[3])
        if w <= 0 or h <= 0:
            return None
        raw = cls.skills_pm.copy(x, y, w, h)
        circ = QtGui.QPixmap(w, h)
        circ.fill(QtCore.Qt.GlobalColor.transparent)
        p = QtGui.QPainter(circ)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        path = QtGui.QPainterPath()
        path.addEllipse(QtCore.QRectF(1.0, 1.0, w - 2.0, h - 2.0))
        p.setClipPath(path)
        p.drawPixmap(0, 0, raw)
        p.end()
        cls._circle_icon_cache[icon_key] = circ
        return circ

    @classmethod
    def get_frame_pixmap(cls, frame_key: str, uv_map: Dict[str, List[int]]) -> Optional[QtGui.QPixmap]:
        if not frame_key or cls.frame_pm is None:
            return None
        cached = cls._frame_crop_cache.get(frame_key)
        if cached is not None:
            return cached
        uv = uv_map.get(frame_key)
        if not uv or len(uv) < 4:
            return None
        x, y, w, h = int(uv[0]), int(uv[1]), int(uv[2]), int(uv[3])
        if w <= 0 or h <= 0:
            return None
        crop = cls.frame_pm.copy(x, y, w, h)
        cls._frame_crop_cache[frame_key] = crop
        return crop


class _PassiveTreeCanvas(QtWidgets.QWidget):
    """POE2 1.0 전체 패시브 트리(4,481+ 노드 · 곡선 아크 · 실제 스프라이트 · 60fps 뷰포트 컬링) 캔버스."""

    node_clicked = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(420)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

        self.nodes_dict: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self._edge_pairs: List[Tuple[str, str]] = []
        self.group_circles: List[List[Any]] = []
        self.sprites: Dict[str, Dict[str, List[int]]] = {}
        self.ranger_build_ids: Set[str] = set()
        self.origin_id: str = "50459"

        self.allocated_ids: Set[str] = set()
        self.forecast_ids: Set[str] = set()
        self.forecast_remove_ids: Set[str] = set()
        self.target_ids: Set[str] = set()
        self.remove_ids: Set[str] = set()
        self.unallocated_order: Dict[str, int] = {}
        self.search_match_ids: Set[str] = set()

        self.zoom: float = 0.08
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0

        self._dragging: bool = False
        self._drag_moved: bool = False
        self._press_pos: QtCore.QPointF = QtCore.QPointF()
        self._last_pos: QtCore.QPointF = QtCore.QPointF()
        self._hovered_id: Optional[str] = None
        self._hover_pos: QtCore.QPointF = QtCore.QPointF()
        self._focused_node_id: Optional[str] = None

        _TreeSpriteAtlas.ensure_loaded()

    def load_full_tree(self, tree_data: Dict[str, Any]) -> None:
        self.nodes_dict = {
            str(k): dict(v) for k, v in (tree_data.get("nodes") or {}).items() if isinstance(v, dict)
        }
        self.edges = list(tree_data.get("edges") or ())
        self._edge_pairs = [(e["u"], e["v"]) for e in self.edges if isinstance(e, dict)]
        self.group_circles = list(tree_data.get("group_circles") or ())
        self.sprites = dict(tree_data.get("sprites") or {})
        self.ranger_build_ids = set(str(x) for x in (tree_data.get("ranger_build_ids") or ()))
        self.origin_id = str(tree_data.get("origin_node_id", "50459"))
        if self.origin_id in self.nodes_dict:
            self._origin_x = float(self.nodes_dict[self.origin_id].get("x", 0.0))
            self._origin_y = float(self.nodes_dict[self.origin_id].get("y", 0.0))
        self.fit_to_tree()

    def _world_to_screen(self, wx: float, wy: float) -> Tuple[float, float]:
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        sx = cx + (wx - self._origin_x) * self.zoom + self.pan_x
        sy = cy + (wy - self._origin_y) * self.zoom + self.pan_y
        return sx, sy

    def _screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        z = max(1e-5, self.zoom)
        wx = (sx - cx - self.pan_x) / z + self._origin_x
        wy = (sy - cy - self.pan_y) / z + self._origin_y
        return wx, wy

    def _fit_node_subset(self, node_ids: Iterable[str], min_zoom: float = 0.015, max_zoom: float = 0.24) -> None:
        pts = [self.nodes_dict[nid] for nid in node_ids if nid in self.nodes_dict]
        if not pts:
            pts = list(self.nodes_dict.values())
        if not pts:
            return
        xs = [float(n.get("x", 0.0)) for n in pts]
        ys = [float(n.get("y", 0.0)) for n in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(200.0, max_x - min_x)
        span_y = max(200.0, max_y - min_y)
        w = max(320.0, float(self.width() or 760))
        h = max(320.0, float(self.height() or 480))
        self.zoom = max(min_zoom, min(max_zoom, min((w - 80.0) / span_x, (h - 80.0) / span_y)))
        mid_x = (min_x + max_x) * 0.5
        mid_y = (min_y + max_y) * 0.5
        self.pan_x = -(mid_x - self._origin_x) * self.zoom
        self.pan_y = -(mid_y - self._origin_y) * self.zoom
        self.update()

    def fit_to_tree(self) -> None:
        """레인저 시작점 + 추천 빌드 구간에 딱 맞게 카메라를 맞춥니다."""
        subset = self.target_ids if len(self.target_ids) >= 3 else (self.ranger_build_ids or self.nodes_dict.keys())
        self._fit_node_subset(subset, min_zoom=0.055, max_zoom=0.22)

    def fit_full_tree(self) -> None:
        """POE2 전체 수천 개 패시브 트리가 한눈에 보이도록 카메라를 축소합니다."""
        self._fit_node_subset(self.nodes_dict.keys(), min_zoom=0.012, max_zoom=0.08)

    def focus_node(self, node_id: str, min_zoom: float = 0.22) -> None:
        nd = self.nodes_dict.get(node_id)
        if not nd:
            return
        wx = float(nd.get("x", 0.0))
        wy = float(nd.get("y", 0.0))
        self.zoom = max(self.zoom, float(min_zoom))
        self.pan_x = -(wx - self._origin_x) * self.zoom
        self.pan_y = -(wy - self._origin_y) * self.zoom
        self._focused_node_id = str(node_id)
        self.update()

    def _node_world_radius(self, kind: str) -> float:
        k = (kind or "normal").lower()
        if k in ("class_start", "start", "origin"):
            return 64.0
        if k == "keystone":
            return 68.0
        if k == "notable":
            return 50.0
        if k in ("socket", "jewel"):
            return 44.0
        return 33.0

    def _hit_test(self, pos: QtCore.QPointF) -> Optional[str]:
        wx, wy = self._screen_to_world(pos.x(), pos.y())
        best_id: Optional[str] = None
        best_dist = max(85.0, 22.0 / max(1e-4, self.zoom))
        for nid, nd in self.nodes_dict.items():
            nx = float(nd.get("x", 0.0))
            ny = float(nd.get("y", 0.0))
            if abs(nx - wx) > best_dist or abs(ny - wy) > best_dist:
                continue
            r = self._node_world_radius(str(nd.get("kind", "normal"))) * 1.25
            d = math.hypot(wx - nx, wy - ny)
            if d <= max(r, 14.0 / max(1e-4, self.zoom)) and d < best_dist:
                best_dist = d
                best_id = nid
        return best_id

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        old_zoom = self.zoom
        new_zoom = max(0.012, min(0.55, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        pos = event.position()
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        rel_x = pos.x() - cx - self.pan_x
        rel_y = pos.y() - cy - self.pan_y
        ratio = new_zoom / old_zoom
        self.pan_x = pos.x() - cx - rel_x * ratio
        self.pan_y = pos.y() - cy - rel_y * ratio
        self.zoom = new_zoom
        event.accept()
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            self._press_pos = event.position()
            self._last_pos = event.position()
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        self._hover_pos = pos
        if self._dragging:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if math.hypot(pos.x() - self._press_pos.x(), pos.y() - self._press_pos.y()) > 5.0:
                self._drag_moved = True
            self.pan_x += dx
            self.pan_y += dy
            self._last_pos = pos
            self.update()
            event.accept()
            return
        hit = self._hit_test(pos)
        if hit != self._hovered_id:
            self._hovered_id = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.OpenHandCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            if not self._drag_moved:
                hit = self._hit_test(event.position())
                if hit is not None and hit != self.origin_id:
                    self.node_clicked.emit(hit)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.rect()
        # 1) 깊은 어두운 별자리 배경
        grad = QtGui.QRadialGradient(rect.center(), max(rect.width(), rect.height()) * 0.75)
        grad.setColorAt(0.0, QtGui.QColor("#0B101A"))
        grad.setColorAt(1.0, QtGui.QColor("#06090F"))
        painter.fillRect(rect, grad)
        painter.setPen(QtGui.QPen(QtGui.QColor("#8C6D38"), 1.5))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 8, 8)

        if not self.nodes_dict:
            painter.setPen(QtGui.QColor("#94A3B8"))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, "패시브 트리 데이터를 불러오는 중...")
            return

        # 60fps 뷰포트 월드 사각형 컬링
        wx0, wy0 = self._screen_to_world(-60.0, -60.0)
        wx1, wy1 = self._screen_to_world(rect.width() + 60.0, rect.height() + 60.0)
        v_min_x, v_max_x = min(wx0, wx1) - 350.0, max(wx0, wx1) + 350.0
        v_min_y, v_max_y = min(wy0, wy1) - 350.0, max(wy0, wy1) + 350.0
        z = self.zoom
        cx_scr = self.width() * 0.5
        cy_scr = self.height() * 0.5
        ox, oy = self._origin_x, self._origin_y
        px_off, py_off = self.pan_x, self.pan_y

        # 2) 중앙 레인저 원형 엠블럼 (background-ranger.webp -> classRanger:Class0)
        if _TreeSpriteAtlas.ranger_bg_pm is not None:
            ruv = self.sprites.get("background_ranger", {}).get("classRanger:Class0")
            if ruv and (-1200.0 <= v_max_x and 1200.0 >= v_min_x and -1200.0 <= v_max_y and 1200.0 >= v_min_y):
                rsx = cx_scr + (0.0 - ox) * z + px_off
                rsy = cy_scr + (0.0 - oy) * z + py_off
                rr = 1480.0 * z
                painter.save()
                painter.setOpacity(0.82)
                painter.drawPixmap(
                    QtCore.QRectF(rsx - rr, rsy - rr, rr * 2.0, rr * 2.0),
                    _TreeSpriteAtlas.ranger_bg_pm,
                    QtCore.QRectF(ruv[0], ruv[1], ruv[2], ruv[3]),
                )
                painter.restore()

        # 3) 클러스터 원형 배경 (group-background.webp -> BGTree)
        if z >= 0.04 and _TreeSpriteAtlas.group_bg_pm is not None:
            guv = self.sprites.get("group_background", {}).get("BGTree")
            if guv:
                src_g = QtCore.QRectF(guv[0], guv[1], guv[2], guv[3])
                painter.save()
                painter.setOpacity(0.24)
                for gcx, gcy, gr in self.group_circles:
                    if gcx + gr < v_min_x or gcx - gr > v_max_x or gcy + gr < v_min_y or gcy - gr > v_max_y:
                        continue
                    gsx = cx_scr + (gcx - ox) * z + px_off
                    gsy = cy_scr + (gcy - oy) * z + py_off
                    gsr = gr * z
                    painter.drawPixmap(QtCore.QRectF(gsx - gsr, gsy - gsr, gsr * 2.0, gsr * 2.0), _TreeSpriteAtlas.group_bg_pm, src_g)
                painter.restore()

        # 4) 연결선 (같은 궤도 = QPainterPath.arcTo 곡선 아크, 나머지 = 직선)
        alloc_or_origin = self.allocated_ids | {self.origin_id}
        planned = alloc_or_origin | self.forecast_ids
        pen_prior = QtGui.QPen(QtGui.QColor("#79B69B"), max(1.8, 12.0 * z))
        pen_unalloc = QtGui.QPen(QtGui.QColor("#3D3428"), max(1.0, 8.0 * z))
        pen_path = QtGui.QPen(QtGui.QColor(56, 189, 248, 165), max(1.8, 12.0 * z))
        pen_alloc_glow = QtGui.QPen(QtGui.QColor(245, 210, 122, 85), max(4.2, 24.0 * z), QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
        pen_alloc = QtGui.QPen(QtGui.QColor("#F5D27A"), max(2.2, 13.0 * z), QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)

        for e in self.edges:
            u, v = e["u"], e["v"]
            nu = self.nodes_dict.get(u)
            nv = self.nodes_dict.get(v)
            if nu is None or nv is None:
                continue
            ux, uy = nu["x"], nu["y"]
            vx, vy = nv["x"], nv["y"]
            if (ux < v_min_x and vx < v_min_x) or (ux > v_max_x and vx > v_max_x):
                continue
            if (uy < v_min_y and vy < v_min_y) or (uy > v_max_y and vy > v_max_y):
                continue

            is_alloc_edge = u in alloc_or_origin and v in alloc_or_origin
            route_pen = pen_prior if u in planned and v in planned else pen_path
            is_path_edge = (not is_alloc_edge) and (
                (u in self.target_ids or u in alloc_or_origin) and (v in self.target_ids or v in alloc_or_origin)
            )

            if e.get("arc") and e.get("r", 0.0) > 1.0:
                acx = cx_scr + (e["cx"] - ox) * z + px_off
                acy = cy_scr + (e["cy"] - oy) * z + py_off
                ar = e["r"] * z
                arc_rect = QtCore.QRectF(acx - ar, acy - ar, ar * 2.0, ar * 2.0)
                path = QtGui.QPainterPath()
                path.arcMoveTo(arc_rect, e["start_deg"])
                path.arcTo(arc_rect, e["start_deg"], e["span_deg"])
                if is_alloc_edge:
                    painter.setPen(pen_alloc_glow)
                    painter.drawPath(path)
                    painter.setPen(pen_alloc)
                    painter.drawPath(path)
                elif is_path_edge:
                    painter.setPen(route_pen)
                    painter.drawPath(path)
                else:
                    painter.setPen(pen_unalloc)
                    painter.drawPath(path)
            else:
                x1 = cx_scr + (ux - ox) * z + px_off
                y1 = cy_scr + (uy - oy) * z + py_off
                x2 = cx_scr + (vx - ox) * z + px_off
                y2 = cy_scr + (vy - oy) * z + py_off
                if is_alloc_edge:
                    painter.setPen(pen_alloc_glow)
                    painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                    painter.setPen(pen_alloc)
                    painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                elif is_path_edge:
                    painter.setPen(route_pen)
                    painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                else:
                    painter.setPen(pen_unalloc)
                    painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))

        # 5) 노드 아이콘(skills.webp) + 실제 게임 프레임(frame.webp) 렌더링
        skills_uv = self.sprites.get("skills", {})
        frame_uv = self.sprites.get("frame", {})
        font_badge = QtGui.QFont("Arial", 7, QtGui.QFont.Weight.Bold)
        font_label = QtGui.QFont("Malgun Gothic", 8, QtGui.QFont.Weight.Bold)
        detailed = z >= 0.042

        for nid, nd in self.nodes_dict.items():
            nx, ny = nd["x"], nd["y"]
            if nx < v_min_x or nx > v_max_x or ny < v_min_y or ny > v_max_y:
                continue
            sx = cx_scr + (nx - ox) * z + px_off
            sy = cy_scr + (ny - oy) * z + py_off
            kind = str(nd.get("kind", "normal")).lower()
            r_scr = max(2.2, self._node_world_radius(kind) * z)
            is_alloc = nid in self.allocated_ids
            is_remove = nid in self.remove_ids or nid in self.forecast_remove_ids
            order_num = self.unallocated_order.get(nid)
            is_search = nid in self.search_match_ids

            if is_search:
                painter.setPen(QtGui.QPen(QtGui.QColor("#FBBF24"), 3.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr + 6.0, r_scr + 6.0)

            if self._focused_node_id and nid == self._focused_node_id:
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor("#22D3EE"), 3.2))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr + 9.0, r_scr + 9.0)
                painter.setPen(QtGui.QPen(QtGui.QColor("#FDE047"), 2.2))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr + 4.5, r_scr + 4.5)

            if not detailed:
                # 전체 트리 광역 조망(60fps 경량 모드)
                if is_alloc:
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor("#F5D27A"))
                elif order_num is not None:
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor("#38BDF8"))
                elif kind in ("keystone", "notable"):
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor("#8C6D38"))
                else:
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor("#475569"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), max(1.8, r_scr * 0.9), max(1.8, r_scr * 0.9))
                continue

            # 추천 경로 / 할당 / 리스펙 외곽 링 (아이콘을 가리지 않도록 프레임 바깥에 그림!)
            if is_alloc:
                painter.setPen(QtGui.QPen(QtGui.QColor(245, 210, 122, 130), 3.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr * 1.25, r_scr * 1.25)
            elif is_remove:
                painter.setPen(QtGui.QPen(QtGui.QColor("#F87171"), 2.6))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr * 1.28, r_scr * 1.28)
            elif order_num is not None or nid in self.forecast_ids:
                color = "#79B69B" if nid in self.forecast_ids else "#38BDF8"
                painter.setPen(QtGui.QPen(QtGui.QColor(color), 2.4))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr * 1.28, r_scr * 1.28)

            # 실제 게임 아이콘 (skills.webp 원형 클리핑)
            icon_pm = _TreeSpriteAtlas.get_circle_icon(nd.get("icon", ""), skills_uv)
            if icon_pm is not None:
                icon_r = r_scr * 0.92
                painter.drawPixmap(QtCore.QRectF(sx - icon_r, sy - icon_r, icon_r * 2.0, icon_r * 2.0), icon_pm, QtCore.QRectF(icon_pm.rect()))
            else:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QColor("#1A2230"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r_scr * 0.9, r_scr * 0.9)

            # 실제 게임 테두리 프레임 (frame.webp)
            state_key = "alloc" if is_alloc else ("path" if order_num is not None else "unalloc")
            fkey = FRAME_KEYS_BY_KIND.get(kind, FRAME_KEYS_BY_KIND["normal"]).get(state_key, "PSSkillFrame")
            frame_pm = _TreeSpriteAtlas.get_frame_pixmap(fkey, frame_uv)
            if frame_pm is not None:
                fr = r_scr * 1.32
                painter.drawPixmap(QtCore.QRectF(sx - fr, sy - fr, fr * 2.0, fr * 2.0), frame_pm, QtCore.QRectF(frame_pm.rect()))

            # 미할당 추천 노드 우측 상단 작은 순서 번호 배지 (충분히 확대 시 표시해 아이콘 100% 보존!)
            if order_num is not None and order_num <= 99 and z >= 0.075:
                bx = sx + r_scr * 0.92
                by = sy - r_scr * 0.92
                br = max(7.0, min(10.0, r_scr * 0.48))
                painter.setPen(QtGui.QPen(QtGui.QColor("#7DD3FC"), 1.2))
                painter.setBrush(QtGui.QColor("#0B253C"))
                painter.drawEllipse(QtCore.QPointF(bx, by), br, br)
                painter.setFont(font_badge)
                painter.setPen(QtGui.QColor("#F0F9FF"))
                painter.drawText(QtCore.QRectF(bx - br, by - br, br * 2.0, br * 2.0), QtCore.Qt.AlignmentFlag.AlignCenter, str(order_num))
            elif is_remove:
                bx = sx + r_scr * 0.85
                by = sy - r_scr * 0.85
                br = 8.0
                painter.setPen(QtGui.QPen(QtGui.QColor("#FCA5A5"), 1.2))
                painter.setBrush(QtGui.QColor("#7F1D1D"))
                painter.drawEllipse(QtCore.QPointF(bx, by), br, br)
                painter.setFont(font_badge)
                painter.setPen(QtGui.QColor("#FFFFFF"))
                painter.drawText(QtCore.QRectF(bx - br, by - br, br * 2.0, br * 2.0), QtCore.Qt.AlignmentFlag.AlignCenter, "✕")

            # 주요/핵심 노드 이름 (충분히 확대 시 또는 검색 일치 시)
            if kind in ("notable", "keystone", "socket") and (z >= 0.13 or is_search):
                painter.setFont(font_label)
                lbl = str(nd.get("name_ko") or nd.get("name", ""))
                painter.setPen(QtGui.QColor("#FDE68A") if is_alloc else QtGui.QColor("#E2E8F0"))
                painter.drawText(
                    QtCore.QRectF(sx - 68, sy + r_scr * 1.25, 136, 16),
                    QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop,
                    lbl,
                )

        # 6) 호버 시 실제 게임 스타일 황금 테두리 툴팁 (공식 한글명 + 실제 stats 효과)
        if self._hovered_id and self._hovered_id in self.nodes_dict:
            nd = self.nodes_dict[self._hovered_id]
            name_ko = str(nd.get("name_ko") or nd.get("name", ""))
            kind_ko = {
                "notable": "주요 패시브",
                "keystone": "핵심 패시브",
                "socket": "주얼 소켓",
                "class_start": "클래스 시작점",
            }.get(str(nd.get("kind", "normal")).lower(), "소형 패시브")
            if self._hovered_id in self.allocated_ids:
                status_txt = "✅ 찍음 (클릭 시 해제)"
            elif self._hovered_id in self.remove_ids:
                status_txt = "✕ 리스펙 제거 대상"
            elif self._hovered_id in self.forecast_remove_ids:
                status_txt = "이전 구간 계획에서 제외·교체"
            elif self._hovered_id in self.forecast_ids:
                status_txt = "이전 구간 계획 (클릭 시 찍음 표시)"
            elif self._hovered_id in self.unallocated_order:
                status_txt = f"추천 순서 #{self.unallocated_order[self._hovered_id]} (클릭 시 찍음 표시)"
            else:
                status_txt = "클릭 시 찍음 토글"

            stats = list(nd.get("stats") or ())[:5]
            reason_txt = build_passive_node_reason(
                self._hovered_id,
                nd,
                self.target_ids,
                self.allocated_ids,
                self.remove_ids,
                self.nodes_dict,
                self.edges,
            )
            reason_line = f"📌 이유: {reason_txt}"
            tip_w = 340
            font_title = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
            font_body = QtGui.QFont("Malgun Gothic", 8)
            fm_body = QtGui.QFontMetrics(font_body)
            wrap_w = tip_w - 22
            stat_heights: List[int] = []
            for st in stats:
                br = fm_body.boundingRect(0, 0, wrap_w, 200, int(QtCore.Qt.TextFlag.TextWordWrap), f"• {st}")
                stat_heights.append(max(16, br.height() + 2))
            reason_br = fm_body.boundingRect(0, 0, wrap_w, 220, int(QtCore.Qt.TextFlag.TextWordWrap), reason_line)
            reason_h = max(18, reason_br.height() + 4)
            tip_h = 54 + sum(stat_heights) + (6 if stats else 0) + reason_h + 6
            tx = min(rect.width() - tip_w - 10, max(10, int(self._hover_pos.x()) + 16))
            ty = min(rect.height() - tip_h - 10, max(10, int(self._hover_pos.y()) - tip_h - 8))
            tip_rect = QtCore.QRectF(tx, ty, tip_w, tip_h)
            painter.setPen(QtGui.QPen(QtGui.QColor("#C99846"), 1.6))
            painter.setBrush(QtGui.QColor(10, 14, 21, 245))
            painter.drawRoundedRect(tip_rect, 6, 6)
            painter.setFont(font_title)
            painter.setPen(QtGui.QColor("#FDE68A"))
            painter.drawText(QtCore.QRectF(tx + 10, ty + 6, tip_w - 20, 18), QtCore.Qt.AlignmentFlag.AlignLeft, f"{name_ko}  [{kind_ko}]")
            painter.setFont(font_body)
            painter.setPen(QtGui.QColor("#7DD3FC"))
            painter.drawText(QtCore.QRectF(tx + 10, ty + 26, tip_w - 20, 16), QtCore.Qt.AlignmentFlag.AlignLeft, status_txt)
            sy_t = ty + 46
            if stats:
                painter.setPen(QtGui.QColor("#CBD5E1"))
                for st, sh in zip(stats, stat_heights):
                    painter.drawText(
                        QtCore.QRectF(tx + 10, sy_t, wrap_w, sh),
                        QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap,
                        f"• {st}",
                    )
                    sy_t += sh
                sy_t += 4
            painter.setPen(QtGui.QColor("#34D399"))
            painter.drawText(
                QtCore.QRectF(tx + 10, sy_t, wrap_w, reason_h),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap,
                reason_line,
            )


DEADEYE_ASCENDANCY_STEPS: List[Dict[str, Any]] = [
    {
        "step": 1,
        "points": 2,
        "badge": "1차 (2pt)",
        "trial_short": "액트2 세케마",
        "unlock": "액트 2 세케마의 시련 (권장 Lv.22+)",
        "name_ko": "몰려드는 바람",
        "name_en": "Gathering Winds",
        "short_effect": "순풍(이속·공속·회피 대폭 상승)",
        "effect": "스킬 사용 시 순풍(Tailwind) 획득 — 이동 속도·공격/스킬 속도·회피 대폭 상승",
        "reason": "캠페인~맵핑 속도와 회피 생존력을 한 번에 끌어올리는 1순위 필수 전직 노드",
        "min_level": 1,
        "max_level": 37,
    },
    {
        "step": 2,
        "points": 4,
        "badge": "2차 (4pt)",
        "trial_short": "액트3 혼돈",
        "unlock": "액트 3 혼돈의 시련 (권장 Lv.38+)",
        "name_ko": "끝없는 탄약",
        "name_en": "Endless Munitions",
        "short_effect": "스킬 투사체 +1개 추가 발사",
        "effect": "스킬이 투사체 +1개 추가 발사",
        "reason": "얼음 화살 맵핑 범위와 보스 동결·화력이 체감 2배로 뛰는 데드아이 핵심 노드",
        "min_level": 38,
        "max_level": 64,
    },
    {
        "step": 3,
        "points": 6,
        "badge": "3차 (6pt)",
        "trial_short": "엔드게임 3차",
        "unlock": "엔드게임 3차 시련 (권장 Lv.65+)",
        "name_ko": "장거리 / 근접 사격",
        "name_en": "Projectile Proximity Specialisation",
        "short_effect": "투사체 명중 피해 최대 +20% 증폭",
        "effect": "거리별 투사체 명중 피해 최대 20% 증폭 (원거리 카이팅=장거리 사격, 근접 보스딜=근접 사격)",
        "reason": "얼음 화살·저격 최종 피해를 곱연산 20% 증폭해 보스 화력 극대화",
        "min_level": 65,
        "max_level": 79,
    },
    {
        "step": 4,
        "points": 8,
        "badge": "4차 (8pt)",
        "trial_short": "엔드게임 4차",
        "unlock": "엔드게임 4차 시련 (권장 Lv.80+)",
        "name_ko": "짜릿한 추격",
        "name_en": "Thrilling Chase",
        "short_effect": "50% 확률 격분 소모 효과 2배 (생존 시 바람 수호)",
        "effect": "50% 확률로 격분 충전 소모 효과 2배 (전투 격분 + 연발 사격 보스 폭딜 2배, 생존 필요 시 바람 수호 선택)",
        "reason": "전투 격분으로 쌓은 격분 충전을 연발 사격에 쏟아부을 때 보스 극딜 완성",
        "min_level": 80,
        "max_level": 100,
    },
]


def get_ascendancy_guide(level: int = 1, ascendancy: str = "데드아이") -> Dict[str, Any]:
    """현재 레벨에 맞는 데드아이 1~4차 전직 패시브 가이드와 강조 단계 인덱스를 반환합니다."""
    lv = max(1, int(level or 1))
    if lv <= 37:
        active_idx = 0
    elif lv <= 64:
        active_idx = 1
    elif lv <= 79:
        active_idx = 2
    else:
        active_idx = 3
    return {
        "ascendancy": (ascendancy or "데드아이").strip() or "데드아이",
        "level": lv,
        "active_index": active_idx,
        "steps": [dict(s) for s in DEADEYE_ASCENDANCY_STEPS],
    }


class InAppPassiveTreeWidget(QtWidgets.QWidget):
    """🌳 패시브 추천 탭용 POE2 1.0 전체 패시브 스킬트리 인터랙티브 위젯."""

    def __init__(
        self,
        on_allocated_changed: Optional[Callable[[Set[str]], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
        store: Optional[GuideDataStore] = None,
    ) -> None:
        super().__init__(parent)
        self._store = store or GuideDataStore()
        self.setMinimumHeight(460)
        self._on_allocated_changed = on_allocated_changed
        self._level: int = 1
        self._stage_summary: str = ""
        self._active_stage_id: str = ""
        self._custom_profile: Optional[Dict[str, Any]] = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # 상단 미니 툴바
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(6)
        self.lbl_summary = QtWidgets.QLabel("🌳 POE2 전체 패시브 트리 준비 완료")
        self.lbl_summary.setStyleSheet("color: #FDE68A; font-weight: bold; font-size: 12px;")
        bar.addWidget(self.lbl_summary, 1)

        self.txt_search = QtWidgets.QLineEdit()
        self.txt_search.setPlaceholderText("🔍 한글/영문 패시브 검색 (예: 화살 장인)")
        self.txt_search.setFixedWidth(200)
        self.txt_search.textChanged.connect(self.search_nodes)
        bar.addWidget(self.txt_search)

        self.btn_focus_next = QtWidgets.QPushButton("🎯 다음 노드(1번)")
        self.btn_focus_next.clicked.connect(self.focus_next_node)
        bar.addWidget(self.btn_focus_next)

        self.btn_fit = QtWidgets.QPushButton("🎯 추천 경로 맞춤")
        self.btn_fit.clicked.connect(self.fit_to_tree)
        bar.addWidget(self.btn_fit)

        self.btn_fit_all = QtWidgets.QPushButton("🌍 전체 트리 보기")
        self.btn_fit_all.clicked.connect(self.fit_full_tree)
        bar.addWidget(self.btn_fit_all)

        self.btn_reset_alloc = QtWidgets.QPushButton("🔄 체크 초기화")
        self.btn_reset_alloc.clicked.connect(self.reset_allocated)
        bar.addWidget(self.btn_reset_alloc)
        lay.addLayout(bar)

        # 전직 패시브 가이드 패널 (데드아이 1~4차 8pt 컴팩트 4카드 바)
        self.ascendancy_bar = QtWidgets.QFrame(self)
        self.ascendancy_bar.setMaximumHeight(86)
        self.ascendancy_bar.setStyleSheet(
            "QFrame { background-color: #0D1522; border: 1px solid #334A66; border-radius: 8px; }"
        )
        asc_outer = QtWidgets.QVBoxLayout(self.ascendancy_bar)
        asc_outer.setContentsMargins(8, 5, 8, 5)
        asc_outer.setSpacing(4)

        lbl_asc_hdr = QtWidgets.QLabel("👑 전직 패시브 (데드아이 · 1~4차 8pt)")
        lbl_asc_hdr.setStyleSheet("color: #FDE68A; font-weight: bold; font-size: 11px; border: none;")
        asc_outer.addWidget(lbl_asc_hdr)

        asc_row = QtWidgets.QHBoxLayout()
        asc_row.setContentsMargins(0, 0, 0, 0)
        asc_row.setSpacing(4)
        self.ascendancy_cards: List[QtWidgets.QFrame] = []
        for idx, step_info in enumerate(DEADEYE_ASCENDANCY_STEPS):
            if idx > 0:
                arrow_lbl = QtWidgets.QLabel("→")
                arrow_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                arrow_lbl.setFixedWidth(14)
                arrow_lbl.setStyleSheet("color: #64748B; font-weight: bold; font-size: 12px; border: none;")
                asc_row.addWidget(arrow_lbl)

            card = QtWidgets.QFrame(self.ascendancy_bar)
            card.setProperty("active_step", False)
            c_lay = QtWidgets.QVBoxLayout(card)
            c_lay.setContentsMargins(7, 4, 7, 4)
            c_lay.setSpacing(1)

            lbl_step = QtWidgets.QLabel(f"{step_info['badge']} · {step_info['trial_short']}")
            lbl_step.setStyleSheet("color: #93C5FD; font-size: 9px; font-weight: bold; border: none;")
            c_lay.addWidget(lbl_step)

            lbl_name = QtWidgets.QLabel(step_info["name_ko"])
            lbl_name.setStyleSheet("color: #F8FAFC; font-size: 11px; font-weight: bold; border: none;")
            c_lay.addWidget(lbl_name)

            lbl_eff = QtWidgets.QLabel(step_info["short_effect"])
            lbl_eff.setStyleSheet("color: #94A3B8; font-size: 9px; border: none;")
            c_lay.addWidget(lbl_eff)

            tip_txt = (
                f"👑 {step_info['badge']} — {step_info['name_ko']} ({step_info['name_en']})\n"
                f"• 해금 조건: {step_info['unlock']}\n"
                f"• 효과: {step_info['effect']}\n"
                f"• 📌 찍는 이유: {step_info['reason']}"
            )
            card.setToolTip(tip_txt)
            asc_row.addWidget(card, 1)
            self.ascendancy_cards.append(card)

        asc_outer.addLayout(asc_row)
        lay.addWidget(self.ascendancy_bar)

        self.lbl_active_skills_guide = QtWidgets.QLabel("")
        self.lbl_active_skills_guide.setWordWrap(True)
        self.lbl_active_skills_guide.setStyleSheet(
            "background-color: #0E1B2B; color: #BAE6FD; border: 1px solid #2A4B6C; "
            "border-radius: 7px; padding: 6px 10px; font-size: 11px; font-weight: bold;"
        )
        lay.addWidget(self.lbl_active_skills_guide)

        self.canvas = _PassiveTreeCanvas(self)
        self.canvas.node_clicked.connect(self.toggle_node_allocated)
        lay.addWidget(self.canvas, 1)

        # 범례 바
        legend = QtWidgets.QLabel(
            "🟡 황금 프레임=내가 찍은 노드   🔵 하늘 링+번호=추천 순서   🔴 ✕=리스펙 제거   |   좌클릭=찍음/해제 · 드래그=이동 · 휠=확대/축소"
        )
        legend.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(legend)
        self._legend = legend
        self._default_legend = legend.text()

        self._imported_targets: Optional[Set[str]] = None
        self._load_default_layout()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self.focus_next_node)

    def focus_next_node(self, zoom: float = 0.22) -> Optional[str]:
        """지금 찍어야 할 1번 추천 노드(없으면 리스펙 노드 -> 시작점)로 확대 포커싱합니다."""
        target_id: Optional[str] = None
        if self.canvas.unallocated_order:
            target_id = min(self.canvas.unallocated_order.items(), key=lambda kv: kv[1])[0]
        elif self.canvas.remove_ids:
            target_id = sorted(self.canvas.remove_ids)[0]
        elif self.canvas.origin_id in self.canvas.nodes_dict:
            target_id = self.canvas.origin_id
        if target_id:
            self.canvas.focus_node(target_id, min_zoom=zoom)
        return target_id

    @property
    def nodes_dict(self) -> Dict[str, Dict[str, Any]]:
        return self.canvas.nodes_dict

    @property
    def allocated_ids(self) -> Set[str]:
        return self.canvas.allocated_ids

    @property
    def unallocated_order(self) -> Dict[str, int]:
        return self.canvas.unallocated_order

    def _load_default_layout(self) -> None:
        try:
            tree = load_full_passive_tree()
            self.canvas.load_full_tree(tree)
        except Exception:
            pass
        layout_path = Path(self._store.data_dir) / "passive_tree_layout.json"
        if layout_path.is_file():
            try:
                layout_data = json.loads(layout_path.read_text(encoding="utf-8-sig"))
                if isinstance(layout_data, dict):
                    self._apply_layout_stage_ids(layout_data)
            except Exception:
                pass
        self.set_build_state(level=1, allocated_ids=set())

    def _apply_layout_stage_ids(self, layout_data: Dict[str, Any]) -> Set[str]:
        new_origin = str(layout_data.get("origin_node_id", "") or "").strip()
        if new_origin and new_origin in self.canvas.nodes_dict:
            self.canvas.origin_id = new_origin
            self.canvas._origin_x = float(self.canvas.nodes_dict[new_origin].get("x", 0.0))
            self.canvas._origin_y = float(self.canvas.nodes_dict[new_origin].get("y", 0.0))

        nodes_list = layout_data.get("nodes") or []
        valid_entries = [
            n for n in nodes_list if isinstance(n, dict) and str(n.get("id", "") or "") in self.canvas.nodes_dict
        ]
        if valid_entries:
            for nd in self.canvas.nodes_dict.values():
                nd["stage_id"] = ""

        new_targets: Set[str] = set()
        for n in valid_entries:
            nid = str(n.get("id", "") or "")
            new_targets.add(nid)
            stg = str(n.get("stage_id", "") or "")
            if stg:
                self.canvas.nodes_dict[nid]["stage_id"] = stg

        if self.canvas.origin_id in self.canvas.nodes_dict:
            new_targets.add(self.canvas.origin_id)
        if new_targets:
            self.canvas.ranger_build_ids = set(new_targets)
        return new_targets

    def set_custom_build_profile(self, profile: Optional[Dict[str, Any]]) -> None:
        if isinstance(profile, dict) and not profile.get("is_default", False):
            self._custom_profile = dict(profile)
        else:
            self._custom_profile = None
        is_non_deadeye = bool(
            self._custom_profile
            and str(self._custom_profile.get("ascendancy", "")).strip().lower() not in ("", "deadeye", "데드아이")
        )
        if hasattr(self, "ascendancy_bar"):
            self.ascendancy_bar.setVisible(not is_non_deadeye)
        self._refresh_active_skills_guide()

    def _refresh_active_skills_guide(self) -> None:
        if not hasattr(self, "lbl_active_skills_guide"):
            return
        if self._custom_profile is not None:
            bname = str(self._custom_profile.get("build_name", "커스텀 빌드")).strip()
            skill_names = [
                str(s.get("skill", "")).strip()
                for s in (self._custom_profile.get("skills") or [])
                if isinstance(s, dict) and str(s.get("skill", "")).strip()
            ]
            if skill_names:
                self.lbl_active_skills_guide.setText(f"{bname} 핵심 스킬: {', '.join(skill_names[:4])}")
            else:
                self.lbl_active_skills_guide.setText(f"{bname} 커스텀 패시브 경로 적용 중")
            return
        if self._imported_targets is not None:
            self.lbl_active_skills_guide.setText("가져온 커스텀 패시브 경로 적용 중")
            return
        derived = derive_default_deadeye_skills(self._level, self._store)
        self.lbl_active_skills_guide.setText(derived["short_summary"])

    def _recompute_order(self) -> None:
        prior = self.canvas.forecast_ids - self.canvas.allocated_ids
        self._legend.setText(
            f"🟡 실제 찍음   <span style='color:#79B69B'>◎ 이전 구간 계획 {len(prior)}개</span>"
            "   🔵 번호=이번 구간 추천   🔴 ✕=제거·교체   |   좌클릭=찍음/해제 · 드래그=이동 · 휠=확대/축소"
            if self.canvas.forecast_ids or self.canvas.forecast_remove_ids else self._default_legend
        )
        self.canvas.unallocated_order = compute_unallocated_node_order(
            target_ids=self.canvas.target_ids,
            allocated_ids=self.canvas.allocated_ids | prior,
            nodes_dict=self.canvas.nodes_dict,
            edges=self.canvas.edges,
            remove_ids=self.canvas.remove_ids,
            start_node_id=self.canvas.origin_id,
        )
        n_alloc = len(self.canvas.allocated_ids)
        n_rem = len(self.canvas.unallocated_order)
        prefix = f"Lv.{self._level}"
        if self._stage_summary:
            prefix = f"{prefix} · {self._stage_summary}"
        self.lbl_summary.setText(f"🌳 {prefix}  |  전체 {len(self.canvas.nodes_dict):,}노드 · 찍음 {n_alloc}개 · 남은 추천 {n_rem}개")
        self.canvas.update()

    def set_build_state(
        self,
        level: int = 1,
        allocated_ids: Optional[Iterable[str]] = None,
        stage_summary: str = "",
        target_ids: Optional[Iterable[str]] = None,
        remove_ids: Optional[Iterable[str]] = None,
        preview_stage_id: Optional[str] = None,
    ) -> None:
        self._level = max(1, int(level or 1))
        stages = self._store.get_passive_stages()
        preview = next((s for s in stages if s.get("id") == preview_stage_id), None)
        selected = preview or match_passive_stage_for_level(stages, self._level) or self._store.match_passive_stage(self._level)
        self._active_stage_id = str(selected.get("id", ""))
        rank = stages.index(selected) + 1 if selected in stages else 1
        title = stage_summary or selected.get("title", "")
        self._stage_summary = f"미리보기 · {title}" if preview else title
        if allocated_ids is not None:
            self.canvas.allocated_ids = {str(x) for x in allocated_ids if str(x) in self.canvas.nodes_dict}
        if remove_ids is not None:
            base_remove = {str(x) for x in remove_ids if str(x) in self.canvas.nodes_dict}
        else:
            base_remove = set()

        def stage_route(rank: int) -> Set[str]:
            allowed_stages = {s["id"] for s in stages[:rank]}
            tset = {
                nid
                for nid, nd in self.canvas.nodes_dict.items()
                if str(nd.get("stage_id", "")) in allowed_stages or nid == self.canvas.origin_id
            }
            if len(tset) <= 1:
                tset = set(self.canvas.ranger_build_ids) | {self.canvas.origin_id}

            # 2단계부터 얼음 화살로 전환하고 3단계부터 심층 동결 경로를 연다.
            if rank >= 2:
                tset -= _EARLY_LIGHTNING_ONLY_IDS
                tset |= {nid for nid in _WIDOWHAIL_ICESHOT_BOOST_IDS if nid in self.canvas.nodes_dict}
                tset -= _POISON_UNRELATED_IDS
                if rank < 3:
                    tset -= _DEEP_FREEZE_DEFERRED_IDS

            return _prune_dead_end_travel_nodes(
                tset,
                self.canvas.nodes_dict,
                self.canvas.edges,
                self.canvas.origin_id,
                prune_lightning=(rank >= 2),
            )

        if target_ids is None:
            target_ids = self._imported_targets
        if target_ids is not None:
            tset = {str(x) for x in target_ids if str(x) in self.canvas.nodes_dict}
        else:
            tset = stage_route(rank)
            if rank >= 2:
                base_remove |= self.canvas.allocated_ids & _EARLY_LIGHTNING_ONLY_IDS

        previous = stage_route(rank - 1) - {self.canvas.origin_id} if target_ids is None and preview and rank > 1 else set()
        self.canvas.forecast_ids = (previous & tset) - base_remove
        self.canvas.forecast_remove_ids = previous - tset
        self.canvas.target_ids = tset
        self.canvas.remove_ids = base_remove
        self._refresh_ascendancy_highlight()
        self._refresh_active_skills_guide()
        self._recompute_order()

    def _refresh_ascendancy_highlight(self) -> None:
        """현재 레벨에 해당하는 다음 전직 단계 카드를 황금/시안 테두리로 강조합니다."""
        if not hasattr(self, "ascendancy_cards") or not self.ascendancy_cards:
            return
        active_idx = int(get_ascendancy_guide(self._level)["active_index"])
        for idx, card in enumerate(self.ascendancy_cards):
            is_active = idx == active_idx
            card.setProperty("active_step", is_active)
            if is_active:
                card.setStyleSheet(
                    "QFrame { background-color: #1A2538; border: 1.8px solid #FBBF24; border-radius: 6px; }"
                )
            else:
                card.setStyleSheet(
                    "QFrame { background-color: #101826; border: 1px solid #26364D; border-radius: 6px; }"
                )

    def toggle_node_allocated(self, node_id: str) -> None:
        nid = str(node_id)
        if nid not in self.canvas.nodes_dict or nid == self.canvas.origin_id:
            return
        if nid in self.canvas.allocated_ids:
            self.canvas.allocated_ids.remove(nid)
        else:
            self.canvas.allocated_ids.add(nid)
        self._recompute_order()
        if self._on_allocated_changed is not None:
            self._on_allocated_changed(set(self.canvas.allocated_ids))

    def reset_allocated(self) -> None:
        self.canvas.allocated_ids.clear()
        self.canvas.forecast_ids.clear()
        self.canvas.forecast_remove_ids.clear()
        self._recompute_order()
        if self._on_allocated_changed is not None:
            self._on_allocated_changed(set())

    def fit_to_tree(self) -> None:
        self.canvas.fit_to_tree()

    def fit_full_tree(self) -> None:
        self.canvas.fit_full_tree()

    def reload_from_layout(
        self,
        layout_data: Optional[Dict[str, Any]],
        level: Optional[int] = None,
        is_default: Optional[bool] = None,
    ) -> None:
        if not isinstance(layout_data, dict):
            return
        new_targets = self._apply_layout_stage_ids(layout_data)
        if is_default is None:
            src = str(layout_data.get("source", "") or "").strip()
            stage_ids_present = {
                str(n.get("stage_id", "") or "")
                for n in (layout_data.get("nodes") or [])
                if isinstance(n, dict) and n.get("stage_id")
            }
            default_overlap = stage_ids_present & set(_DEFAULT_STAGE_LEVEL_BOUNDS.keys())
            is_default = src.startswith("PathOfBuildingCommunity/PathOfBuilding-PoE2") or (
                len(default_overlap) >= 2 and not src.lower().startswith("http")
            )
        self._imported_targets = None if is_default else new_targets
        self.set_build_state(level=self._level if level is None else int(level))
        self.fit_to_tree()

    def search_nodes(self, query: str) -> None:
        q = (query or "").strip().lower()
        if not q:
            self.canvas.search_match_ids.clear()
            self.canvas.update()
            return
        matches = {
            nid
            for nid, nd in self.canvas.nodes_dict.items()
            if q in str(nd.get("name_ko", "")).lower() or q in str(nd.get("name_en", "")).lower()
        }
        self.canvas.search_match_ids = matches
        if matches:
            self.canvas.focus_node(next(iter(matches)))
        else:
            self.canvas.update()


# ── 2. 인앱 스킬 추천 (스킬 G창 + 젬 가공 활 7행 + 정신력 젬) ──────────────
EMPTY_SOCKET_TOOLTIP = "빈 소켓\n하급/상급/완벽한 쥬얼러의 오브로 보조 젬 슬롯을 개방할 수 있습니다."

_GEM_TOOLTIP_DB: Dict[str, Tuple[str, str]] = {
    # ── 액티브 · 활 스킬 젬 ──
    "얼음 화살": (
        "물리 피해를 냉기 피해로 전환하고 적중 시 원뿔형 냉기 파편을 방출해 광역 빙결·처치를 수행합니다.",
        "메인 주력 맵핑·보스전 딜링 스킬",
    ),
    "얼어붙는 포화": (
        "시간에 따라 충전되는 얼음 화살을 한꺼번에 발사하는 냉기 활 스킬입니다.",
        "현재 빌드 미사용 (보스 주력은 저격 사용)",
    ),
    "저격": (
        "얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화.",
        "보스 주력 스킬 (미가공 스킬 3레벨 · Lv.6)",
    ),
    "탈출 사격": (
        "뒤로 도약하며 지면에 냉기 폭발 화살을 쏘아 적을 감속·빙결시키고 위험에서 즉시 벗어납니다.",
        "생존 회피기 + 긴급 빙결 유틸리티",
    ),
    "번개 화살": (
        "적중 시 주변 적에게 번개 줄기를 연쇄시켜 초반 액트 1~2 구간 빠른 광역 사냥을 담당합니다.",
        "Lv.1~13 초반 레벨링 주력 스킬",
    ),
    "피뢰침": (
        "지면에 피뢰침 화살을 꽂아 번개 화살과 연계 시 강력한 연쇄 폭발 피해를 발생시킵니다.",
        "Lv.1~13 초반 보스전 콤보 스킬",
    ),
    "연발 사격": (
        "다음 활 공격의 투사체를 여러 발 연속 발사하도록 강화해 순간 화력을 극대화합니다.",
        "보스전 순간 폭딜 버프 스킬",
    ),
    "독성 성장": (
        "지면에 폭발성 독 포자를 심어 중독과 범위 지속 피해를 주는 독 빌드용 스킬입니다.",
        "독 활 빌드 전용 (아이스샷 빌드 미사용)",
    ),
    "회오리 사격": (
        "보스 근처에 회오리 1개를 세우고 얼음 화살을 회오리에 쏴 파편과 동결을 쌓은 뒤 사선을 비켜 동결된 보스를 저격으로 직접 명중하도록 돕습니다.",
        "보스 보조 스킬 (Lv.41, 민첩 74, 미가공 스킬 11레벨)",
    ),
    "서리 쐐기": (
        "지면에 얼음 결정을 생성해 냉기 스킬로 파괴 시 추가 폭발을 일으킵니다.",
        "냉기 콤보 보조 스킬",
    ),
    # ── 정신력 · 오라 젬 ──
    "얼음의 전령": (
        "빙결된 적을 처치하면 주변에 강력한 냉기 산산조각 폭발을 일으켜 무리 전체를 연쇄 정리합니다.",
        "필수 1순위 정신력 오라 · 맵핑 속도 핵심",
    ),
    "바람의 무희": (
        "시간이 지날수록 회피 중첩을 쌓고, 근접 피격 시 중첩을 소모해 주변 적을 밀쳐내며 피해를 줍니다.",
        "생존 핵심 정신력 오라 · 회피 극대화",
    ),
    "전투 격분": (
        "적을 빙결·감전·고정시킬 때 격분 충전을 자동 획득해 공격 속도와 스킬 화력을 끌어올립니다.",
        "격분 충전 자동 수급 정신력 오라",
    ),
    "번개의 전령": (
        "감전된 적 처치 시 주변에 번개 낙뢰를 떨어뜨려 광역 정리력을 높입니다.",
        "초반 번개 구간 또는 이중 전령 세팅",
    ),
    "유령 무희": (
        "피격 시 유령 장막을 소모해 회피 수치에 비례한 에너지 보호막을 즉시 회복합니다.",
        "후반 회피+에너지 보호막 하이브리드 생존기",
    ),
    # ── 보조 젬 ──
    "빠른 공격 I": (
        "보조 대상 스킬의 공격 속도를 크게 높여 사냥 템포와 빙결 축적 속도를 향상합니다.",
        "메인 스킬 DPS·조작감 최우선 보조 젬",
    ),
    "빠른 공격 II": (
        "공격 속도를 더욱 크게 증폭해 후반 공속 스케일링을 극대화합니다.",
        "후반 메인 스킬 상위 공격 속도 보조 젬",
    ),
    "냉기 조율": (
        "스킬 피해의 일정 비율을 추가 냉기 피해로 획득해 빙결 축적과 총 화력을 끌어올립니다.",
        "모든 냉기 스킬·얼음의 전령 핵심 증폭 보조 젬",
    ),
    "관통 I": (
        "투사체가 적을 관통해 뒤쪽 무리까지 동시에 타격·빙결시킬 수 있게 합니다.",
        "얼음 화살 광역 맵핑 필수 보조 젬",
    ),
    "관통 II": (
        "더 많은 적을 안정적으로 관통해 밀집된 맵에서 정리 속도를 극대화합니다.",
        "후반 광역 맵핑 강화 관통 보조 젬",
    ),
    "결빙": (
        "스킬의 빙결 축적량을 크게 증가시켜 희귀 몬스터와 보스를 훨씬 빠르게 얼립니다.",
        "얼음 화살 빙결·안정성 강화 보조 젬",
    ),
    "기회의 창 I": (
        "완벽한 타이밍에 발사한 저격의 피해를 크게 증폭합니다.",
        "저격 보스 주력 1등급 핵심 보조 젬",
    ),
    "모래시계": (
        "재사용 대기시간이 추가되는 대신 스킬의 최종 피해를 대폭 증폭합니다.",
        "저격 보스 주력 1등급 핵심 보조 젬",
    ),
    "원거리 사격 I": (
        "투사체가 멀리 이동할수록 적에게 주는 피해를 크게 증폭합니다.",
        "저격 보스 주력 2등급 핵심 보조 젬",
    ),
    "요지부동 II": (
        "집중 유지 중 안정성을 강화해 저격 차징 중 끊김을 줄여줍니다.",
        "저격 보스 주력 3등급 핵심 보조 젬",
    ),
    "완벽": (
        "완벽한 타이밍에 직접 명중하는 저격의 폭발 화력을 한층 끌어올립니다.",
        "저격 보스 주력 4등급 핵심 보조 젬",
    ),
    "원소 병기 I": (
        "공격 스킬의 원소 피해(냉기·번개·화염)를 곱연산으로 크게 증폭합니다.",
        "주력 공격·보스전 스킬 범용 최상위 딜 보조 젬",
    ),
    "원소 병기 II": (
        "원소 공격 피해를 한층 더 높여 엔드게임 화력을 끌어올립니다.",
        "후반 원소 공격 핵심 증폭 보조 젬",
    ),
    "범위 집중": (
        "효과 범위가 줄어드는 대신 범위 피해량을 크게 증폭합니다.",
        "범위 스킬 폭딜 강화 보조 젬",
    ),
    "살을 에는 서리 I": (
        "빙결된 적을 타격할 때 빙결을 소모하는 대신 막대한 추가 피해를 입힙니다.",
        "저격·보스 마무리 한 방 폭딜 핵심 보조 젬",
    ),
    "살을 에는 서리 II": (
        "빙결된 적 대상 마무리 피해를 더욱 극대화합니다.",
        "후반 보스전 마무리 특화 보조 젬",
    ),
    "원소 집중": (
        "원소 상태 이상을 유발하지 않는 대신 스킬의 원소 피해를 크게 증폭합니다.",
        "이미 얼어붙은 적을 마무리하는 보스전 폭딜 보조 젬",
    ),
    "효율 I": (
        "스킬의 마나 소모량 및 자원 부담을 줄여 안정적인 전투 유지를 돕습니다.",
        "액티브·유틸 스킬 마나 효율 보조 젬 (정신력 점유 오라에는 장착 불가)",
    ),
    "고정": (
        "피격 반격(바람의 무희) 등 물리 타격으로 적을 제자리에 고정해 근접 돌진 몹의 추가 공격을 끊어냅니다. (정신력 추가 점유 0)",
        "바람의 무희 1순위 생존·제어 보조 젬 (여유 정신력 시 식인 I·명상 I도 고려)",
    ),
    "힘줄 절단": (
        "타격 시 적에게 힘줄 절단을 유발해 이동 속도를 늦추고 받는 물리 피해를 증가시킵니다. (정신력 추가 점유 0)",
        "바람의 무희 근접 견제·슬로우 보조 젬",
    ),
    "눈부신 효력": (
        "타격 시 주변 적에게 실명을 부여해 적의 명중률을 낮추고 회피 생존력을 크게 끌어올립니다. (정신력 추가 점유 0)",
        "바람의 무희 회피 시너지 핵심 보조 젬",
    ),
    "넘치는 충전 I": (
        "충전(격분 충전 등)을 획득할 때 일정 확률로 최대치까지 추가 충전을 얻어 버프 가동률을 극대화합니다.",
        "전투 격분 핵심 보조 젬 · 동결/감전 시 격분 충전 대량 수급",
    ),
    "범위 확대 I": (
        "스킬의 효과 범위를 크게 넓혀 얼음의 전령 산산조각 연쇄 폭발이 화면 전체로 퍼지게 합니다.",
        "얼음의 전령 1순위 맵핑 범위 극대화 보조 젬",
    ),
    "재사용 대기시간 회복 I": (
        "스킬의 재사용 대기시간 회복 속도를 높여 연발 사격을 보스전에서 더 자주 사용할 수 있게 합니다.",
        "연발 사격 1순위 쿨다운 단축 보조 젬",
    ),
    "식인 I": (
        "정신력 오라 활성화 중 적 처치 시 생명력을 회복해 맵핑 유지력을 높입니다. (여유 정신력 필요)",
        "바람의 무희 여유 정신력 시 생명력 회복 유틸 보조 젬",
    ),
    "명상 I": (
        "정신력 오라 활성화 중 마나 회복 속도를 높여 스킬 연속 사용 시 마나 부담을 줄입니다. (여유 정신력 필요)",
        "바람의 무희 여유 정신력 시 마나 유지력 보조 젬",
    ),
    "효율 II": (
        "마나 소모 감소를 더욱 강화해 고레벨 스킬 유지력을 높입니다.",
        "후반 마나 관리 보조 젬",
    ),
    "지속시간 연장 I": (
        "회오리 사격의 지속 시간을 늘려 보스전에서 회오리를 더 오래 유지합니다.",
        "회오리 사격 지속 시간 보강 보조 젬",
    ),
    "지속시간 연장 II": (
        "회오리 사격의 지속 시간을 한층 더 늘려 보스전 유지 효율을 높입니다. 지속시간 연장 II 확보 전에는 지속시간 연장 I 임시 사용 후 교체합니다.",
        "회오리 사격 상위 지속 시간 보조 젬",
    ),
    "무예 속도": (
        "공격 속도를 대폭 증가시켜 스킬 시전 반응성과 초당 타격 횟수를 끌어올립니다.",
        "공격 스킬 속도 핵심 보조 젬",
    ),
    "원시 병기": (
        "공격의 원소 피해를 크게 증폭합니다.",
        "원소 활 공격 딜 증폭 보조 젬",
    ),
    "냉기 주입": (
        "스킬에 추가 냉기 피해를 부여해 빙결 및 냉기 화력을 강화합니다.",
        "냉기 딜·빙결 보강 보조 젬",
    ),
    "갈래": (
        "적중 시 투사체가 양옆으로 갈라져 화면 전체 광역 정리력을 높입니다.",
        "후반 얼음 화살 맵핑 극대화 보조 젬",
    ),
    "사슬": (
        "투사체가 적중 후 주변의 다른 적으로 연쇄 튕겨 광역 커버력을 넓힙니다.",
        "광역 연쇄 타격 보조 젬",
    ),
    "치명타 피해 증가": (
        "치명타 적중 시 치명타 피해 배율을 크게 높입니다.",
        "후반 치명타 전환 구간 핵심 딜 보조 젬",
    ),
    "다중 투사체": (
        "발사하는 투사체 개수를 늘려 넓은 범위를 한 번에 타격합니다.",
        "광역 커버력 확장 보조 젬",
    ),
}


def build_gem_tooltip(gem_label: str, role: str = "", extra_desc: str = "") -> str:
    """스킬·보조·정신력 젬 마우스 오버 툴팁(한글명 · 요구 레벨 · 효과 설명 · 빌드 역할)을 생성합니다."""
    raw = (gem_label or "").strip()
    if not raw or raw == "빈 소켓":
        return EMPTY_SOCKET_TOOLTIP
    m_lv = re.search(r"\((Lv\.?\s*\d+[^)]*)\)", raw, re.IGNORECASE)
    req_lv = m_lv.group(1).strip() if m_lv else ""
    clean_name = _clean_gem_lookup_name(raw) or raw
    entry = _GEM_TOOLTIP_DB.get(clean_name)
    if entry is None:
        # 로마 숫자 접미사(I/II/III) 제거 후 2차 조회
        base_no_tier = re.sub(r"\s+[IVX]+$", "", clean_name).strip()
        entry = _GEM_TOOLTIP_DB.get(base_no_tier)

    header = f"💎 {clean_name}"
    if req_lv:
        header += f" ({req_lv})"
    lines = [header]
    uncut_req = get_gem_uncut_requirement(clean_name)
    if uncut_req and uncut_req.get("full_label"):
        lines.append(f"💎 생성 요구: {uncut_req['full_label']}")
    if clean_name == "회오리 사격":
        lines.append("• 요구 조건: Lv.41, 민첩 74, 미가공 스킬 젬 11레벨")
    if entry is not None:
        effect_desc, build_role = entry
        lines.append(f"• 효과: {effect_desc}")
        lines.append(f"• 역할: {role or build_role}")
    else:
        fallback_eff = (extra_desc or "").strip() or f"{clean_name} 젬 효과를 스킬에 적용해 화력·유틸을 보강합니다."
        lines.append(f"• 효과: {fallback_eff}")
        lines.append(f"• 역할: {role or '추천 빌드 구성 젬'}")
    if extra_desc and entry is not None and extra_desc.strip() not in "\n".join(lines):
        lines.append(f"• 참고: {extra_desc.strip()}")
    return "\n".join(lines)


class InAppSkillGuideWidget(QtWidgets.QWidget):
    """⚔️ 스킬 추천 탭용 실제 POE2 스킬(G) + 젬 가공(활) + 정신력 젬 UI 위젯."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        store: Optional[GuideDataStore] = None,
    ) -> None:
        super().__init__(parent)
        self._store = store or GuideDataStore()
        self._level: int = 1
        self._custom_profile: Optional[Dict[str, Any]] = None
        self._recommended_bow_map: Dict[str, Dict[str, Any]] = {}
        self.skill_rows: List[QtWidgets.QFrame] = []
        self.bow_gem_cards: Dict[str, QtWidgets.QFrame] = {}
        self.spirit_cards: List[QtWidgets.QFrame] = []

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        self._content = QtWidgets.QWidget()
        self._lay = QtWidgets.QVBoxLayout(self._content)
        self._lay.setContentsMargins(16, 14, 16, 16)
        self._lay.setSpacing(12)
        scroll.setWidget(self._content)
        outer.addWidget(scroll)

        # 1) 상단: 실제 POE2 '스킬 (G)' 창 동일 헤더 + 소켓 행 컨테이너
        self._skills_panel = QtWidgets.QFrame()
        self._skills_panel.setStyleSheet(
            "QFrame { background-color: #0B1018; border: 1px solid #8C6D38; border-radius: 10px; }"
        )
        sp_lay = QtWidgets.QVBoxLayout(self._skills_panel)
        sp_lay.setContentsMargins(14, 12, 14, 12)
        sp_lay.setSpacing(8)

        self.lbl_skills_banner = QtWidgets.QLabel("⚔️ 스킬 (G) — 레벨별 보조 젬 연결")
        self.lbl_skills_banner.setStyleSheet(
            "background-color: #2A2010; color: #FDE68A; border: 1px solid #C99846; border-radius: 6px; "
            "padding: 6px 12px; font-size: 13px; font-weight: bold;"
        )
        sp_lay.addWidget(self.lbl_skills_banner)

        self._skill_rows_box = QtWidgets.QVBoxLayout()
        self._skill_rows_box.setSpacing(6)
        sp_lay.addLayout(self._skill_rows_box)

        self.lbl_skills_footer = QtWidgets.QLabel("")
        self.lbl_skills_footer.setWordWrap(True)
        self.lbl_skills_footer.setStyleSheet("color: #93C5FD; font-size: 11px; border: none;")
        sp_lay.addWidget(self.lbl_skills_footer)
        self._lay.addWidget(self._skills_panel)

        # 2) 중단: 실제 POE2 '젬 가공 - 활' 7행 카드 그리드
        self._bow_panel = QtWidgets.QFrame()
        self._bow_panel.setStyleSheet(
            "QFrame { background-color: #090D14; border: 1px solid #7C6235; border-radius: 10px; }"
        )
        bp_lay = QtWidgets.QVBoxLayout(self._bow_panel)
        bp_lay.setContentsMargins(14, 12, 14, 12)
        bp_lay.setSpacing(8)

        lbl_bow_hdr = QtWidgets.QLabel("💎 젬 가공 — 활 스킬 젬 (실제 인게임 7행 배치)")
        lbl_bow_hdr.setStyleSheet(
            "background-color: #241C0F; color: #FDE68A; border: 1px solid #B88A3E; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        bp_lay.addWidget(lbl_bow_hdr)

        self._bow_grid_box = QtWidgets.QVBoxLayout()
        self._bow_grid_box.setSpacing(6)
        bp_lay.addLayout(self._bow_grid_box)
        self._lay.addWidget(self._bow_panel)

        # 3) 하단: 정신력 스킬 젬 추천 TOP 3
        self._spirit_panel = QtWidgets.QFrame()
        self._spirit_panel.setStyleSheet(
            "QFrame { background-color: #0B121C; border: 1px solid #3B5B78; border-radius: 10px; }"
        )
        stp_lay = QtWidgets.QVBoxLayout(self._spirit_panel)
        stp_lay.setContentsMargins(14, 12, 14, 12)
        stp_lay.setSpacing(8)

        lbl_spirit_hdr = QtWidgets.QLabel("✨ 정신력 스킬 젬 추천 TOP 3")
        lbl_spirit_hdr.setStyleSheet(
            "background-color: #132234; color: #7DD3FC; border: 1px solid #38BDF8; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        stp_lay.addWidget(lbl_spirit_hdr)

        self._spirit_cards_row = QtWidgets.QHBoxLayout()
        self._spirit_cards_row.setSpacing(8)
        stp_lay.addLayout(self._spirit_cards_row)
        self._lay.addWidget(self._spirit_panel)
        self._lay.addStretch(1)

        self.set_level(1)

    @staticmethod
    def _clear_layout(layout: QtWidgets.QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                InAppSkillGuideWidget._clear_layout(item.layout())

    def is_bow_gem_recommended(self, gem_name: str) -> bool:
        return gem_name in self._recommended_bow_map

    def set_level(self, level: int) -> None:
        self._level = max(1, int(level or 1))
        self._rebuild_skill_rows()
        self._rebuild_bow_grid()
        self._rebuild_spirit_cards()

    def set_custom_build_profile(self, profile: Optional[Dict[str, Any]]) -> None:
        if isinstance(profile, dict) and not profile.get("is_default", False):
            self._custom_profile = dict(profile)
        else:
            self._custom_profile = None
        is_non_bow = bool(
            self._custom_profile
            and str(self._custom_profile.get("weapon_type", "") or "").strip().lower() not in ("", "bow")
        )
        self._bow_panel.setVisible(not is_non_bow)
        self._rebuild_skill_rows()
        self._rebuild_bow_grid()
        self._rebuild_spirit_cards()

    def _default_skill_rows_data(self) -> Tuple[str, str, List[Dict[str, Any]]]:
        derived = derive_default_deadeye_skills(self._level, self._store)
        guide = get_skill_links_guide(self._level)
        rows_data: List[Dict[str, Any]] = []
        has_tornado = False
        for row in guide.get("rows", []):
            base_name = _clean_gem_lookup_name(str(row.get("skill", "")))
            if base_name == "얼어붙는 포화":
                continue
            r_copy = dict(row)
            sups = list(r_copy.get("supports") or [])
            if self._level < 80:
                sups = [s for s in sups if _clean_gem_lookup_name(str(s)) not in _LATE_CRIT_SUPPORT_NAMES]
            r_copy["supports"] = sups
            if base_name == "회오리 사격":
                has_tornado = True
            rows_data.append(r_copy)

        tmeta = derived["tornado_meta"]
        if self._level >= int(tmeta["min_level"]) and not has_tornado:
            tornado_row = {
                "skill": f"{tmeta['name_ko']}(Lv.{tmeta['min_level']})",
                "role": f"보스 보조 (민첩 {tmeta['req_dex']})",
                "supports": list(tmeta["supports"]),
                "support_notes": dict(tmeta.get("support_notes") or {}),
                "color": "#A78BFA",
            }
            snipe_idx = next(
                (i for i, r in enumerate(rows_data) if _clean_gem_lookup_name(str(r.get("skill", ""))) == "저격"),
                -1,
            )
            insert_at = snipe_idx + 1 if snipe_idx >= 0 else len(rows_data)
            rows_data.insert(insert_at, tornado_row)

        banner = f"⚔️ 스킬 (G) | {derived['stage_label']}"
        footer = derived["combo_guide"]
        return banner, footer, rows_data

    def _rebuild_skill_rows(self) -> None:
        self._clear_layout(self._skill_rows_box)
        self.skill_rows.clear()
        if self._custom_profile and self._custom_profile.get("skills"):
            bname = str(self._custom_profile.get("build_name", "커스텀 빌드"))
            asc = str(self._custom_profile.get("ascendancy", ""))
            tag = f"{bname} ({asc})" if asc else bname
            self.lbl_skills_banner.setText(f"⚔️ 스킬 (G) | {tag}")
            self.lbl_skills_footer.setText("URL에서 자동 추출된 커스텀 빌드 스킬과 보조 젬 구성입니다.")
            rows_data = list(self._custom_profile.get("skills") or [])
        else:
            banner, footer, rows_data = self._default_skill_rows_data()
            self.lbl_skills_banner.setText(banner)
            self.lbl_skills_footer.setText(footer)

        for row_data in rows_data:
            row_frame = QtWidgets.QFrame()
            row_frame.setStyleSheet(
                "QFrame { background-color: #101826; border: 1px solid #26364D; border-radius: 8px; }"
            )
            r_lay = QtWidgets.QHBoxLayout(row_frame)
            r_lay.setContentsMargins(10, 8, 10, 8)
            r_lay.setSpacing(10)

            accent = str(row_data.get("color", "#5FD3FF"))
            role = str(row_data.get("role", "스킬"))
            skill_name = str(row_data.get("skill", ""))

            # 좌측: 실제 POE2 스킬 젬 아이콘(36x36) + 이름
            gem_dot = QtWidgets.QLabel()
            gem_dot.setFixedSize(40, 40)
            gem_dot.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            sk_pm = resolve_gem_icon_pixmap(skill_name)
            if sk_pm is not None:
                gem_dot.setPixmap(sk_pm.scaled(34, 34, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
                gem_dot.setStyleSheet(f"background-color: #101A28; border: 2px solid {accent}; border-radius: 20px;")
            else:
                gem_dot.setText(role[:2])
                gem_dot.setStyleSheet(
                    f"background-color: #162336; color: {accent}; border: 2px solid {accent}; "
                    "border-radius: 20px; font-weight: bold; font-size: 11px;"
                )
            skill_tip = build_gem_tooltip(skill_name, role=role)
            gem_dot.setToolTip(skill_tip)
            r_lay.addWidget(gem_dot)

            sk_uncut = get_gem_uncut_requirement(skill_name)
            sk_info_w = QtWidgets.QWidget()
            sk_info_w.setMinimumWidth(185)
            sk_info_w.setStyleSheet("background: transparent; border: none;")
            sk_info_w.setToolTip(skill_tip)
            sk_v = QtWidgets.QVBoxLayout(sk_info_w)
            sk_v.setContentsMargins(0, 0, 0, 0)
            sk_v.setSpacing(2)

            lbl_sk = QtWidgets.QLabel(skill_name)
            lbl_sk.setWordWrap(True)
            lbl_sk.setStyleSheet(f"color: {accent}; font-weight: bold; font-size: 12px; border: none;")
            lbl_sk.setToolTip(skill_tip)
            sk_v.addWidget(lbl_sk)

            lbl_sk_meta = QtWidgets.QLabel(f"[{role}] 💎 {sk_uncut['short_badge']}")
            lbl_sk_meta.setWordWrap(True)
            lbl_sk_meta.setStyleSheet("color: #93C5FD; font-size: 10px; font-weight: bold; border: none;")
            lbl_sk_meta.setToolTip(skill_tip)
            sk_v.addWidget(lbl_sk_meta)
            r_lay.addWidget(sk_info_w)

            # 우측: 실제 게임처럼 5개 원형 보조 젬 소켓 슬롯 (실제 보조 젬 아이콘 30x30 + 마우스 오버 툴팁)
            supports = list(row_data.get("supports", []))
            support_notes = row_data.get("support_notes") or {}
            for idx in range(5):
                has_sup = idx < len(supports)
                sup_label = supports[idx] if has_sup else "빈 소켓"
                sup_note = (
                    str(support_notes.get(sup_label) or support_notes.get(_clean_gem_lookup_name(sup_label)) or "")
                    if has_sup
                    else ""
                )
                sup_tip = (
                    build_gem_tooltip(sup_label, role="보조 젬", extra_desc=sup_note)
                    if has_sup
                    else EMPTY_SOCKET_TOOLTIP
                )

                slot_w = QtWidgets.QWidget()
                slot_w.setStyleSheet("background: transparent; border: none;")
                slot_w.setToolTip(sup_tip)
                slot_box = QtWidgets.QVBoxLayout(slot_w)
                slot_box.setContentsMargins(0, 0, 0, 0)
                slot_box.setSpacing(2)
                slot_box.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

                circle = QtWidgets.QLabel()
                circle.setFixedSize(34, 34)
                circle.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                circle.setToolTip(sup_tip)
                if has_sup:
                    sup_pm = resolve_gem_icon_pixmap(supports[idx])
                    if sup_pm is not None:
                        circle.setPixmap(sup_pm.scaled(28, 28, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
                        circle.setStyleSheet("background-color: #122033; border: 2px solid #60A5FA; border-radius: 17px;")
                    else:
                        circle.setText(str(idx + 1))
                        circle.setStyleSheet(
                            "background-color: #1A2F48; color: #E0F2FE; border: 2px solid #60A5FA; "
                            "border-radius: 17px; font-weight: bold; font-size: 10px;"
                        )
                else:
                    circle.setStyleSheet(
                        "background-color: #090E16; color: #334155; border: 1px dashed #334155; "
                        "border-radius: 17px;"
                    )
                slot_box.addWidget(circle, 0, QtCore.Qt.AlignmentFlag.AlignCenter)

                lbl_sup = QtWidgets.QLabel(sup_label)
                lbl_sup.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                lbl_sup.setWordWrap(True)
                lbl_sup.setFixedWidth(96)
                lbl_sup.setToolTip(sup_tip)
                lbl_sup.setStyleSheet(
                    "color: #E2E8F0; font-size: 10px; border: none;"
                    if has_sup
                    else "color: #475569; font-size: 9px; border: none;"
                )
                slot_box.addWidget(lbl_sup)
                if has_sup:
                    sup_req = get_gem_uncut_requirement(sup_label)
                    lbl_sup_tier = QtWidgets.QLabel(sup_req["short_badge"])
                    lbl_sup_tier.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                    lbl_sup_tier.setFixedWidth(96)
                    lbl_sup_tier.setToolTip(sup_tip)
                    lbl_sup_tier.setStyleSheet("color: #7DD3FC; font-size: 9px; border: none;")
                    slot_box.addWidget(lbl_sup_tier)
                r_lay.addWidget(slot_w)

            r_lay.addStretch(1)
            self._skill_rows_box.addWidget(row_frame)
            self.skill_rows.append(row_frame)

    def _rebuild_bow_grid(self) -> None:
        self._clear_layout(self._bow_grid_box)
        self.bow_gem_cards.clear()
        if self._custom_profile and self._custom_profile.get("skills"):
            custom_rows = list(self._custom_profile.get("skills") or [])
            supports_by_skill: Dict[str, List[str]] = {}
            self._recommended_bow_map = {}
            for r in custom_rows:
                sname = _clean_gem_lookup_name(str(r.get("skill", "")))
                if sname:
                    supports_by_skill[sname] = [str(s) for s in (r.get("supports") or ())]
                    self._recommended_bow_map[sname] = {
                        "name": sname,
                        "badge": f"★ {r.get('role', '추천')}",
                        "border_color": str(r.get("color", "#38BDF8")),
                        "text_color": "#E0F2FE",
                    }
        else:
            derived = derive_default_deadeye_skills(self._level, self._store)
            tmeta = derived["tornado_meta"]
            recs = [
                r for r in get_recommended_bow_gems(self._level)
                if str(r.get("name", "")) != "얼어붙는 포화"
            ]
            self._recommended_bow_map = {str(r["name"]): r for r in recs}
            if self._level >= int(tmeta["min_level"]):
                tname = str(tmeta["name_ko"])
                self._recommended_bow_map[tname] = {
                    "name": tname,
                    "badge": f"★ 보스 보조 XI (Lv.{tmeta['min_level']} 민첩 {tmeta['req_dex']})",
                    "border_color": "#A78BFA",
                    "text_color": "#DDD6FE",
                }
            supports_by_skill = {}
            _, _, derived_rows = self._default_skill_rows_data()
            for r in derived_rows:
                sname = _clean_gem_lookup_name(str(r.get("skill", "")))
                if sname:
                    supports_by_skill[sname] = [str(s) for s in (r.get("supports") or ())]

        for row_cfg in BOW_GEM_GRID:
            tier = str(row_cfg["tier"])
            gems = list(row_cfg["gems"])
            row_h = QtWidgets.QHBoxLayout()
            row_h.setSpacing(8)

            first_req = get_gem_uncut_requirement(gems[0]) if gems else {"uncut_level": 1}
            lbl_tier = QtWidgets.QLabel(f"{tier}\n{first_req['uncut_level']}레벨")
            lbl_tier.setFixedSize(44, 36)
            lbl_tier.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            lbl_tier.setStyleSheet(
                "background-color: #21190D; color: #E0B05C; border: 1px solid #8C6D38; "
                "border-radius: 10px; font-weight: bold; font-size: 10px;"
            )
            lbl_tier.setToolTip(f"미가공 스킬 젬 최소 {first_req['uncut_level']}레벨 필요")
            row_h.addWidget(lbl_tier)
            row_h.addStretch(1)

            for gname in gems:
                rec = self._recommended_bow_map.get(gname)
                sup_list = supports_by_skill.get(gname, [])
                card = QtWidgets.QFrame()
                card.setFixedSize(184, 70 if (rec is not None and sup_list) else 58)
                card.setProperty("gem_name", gname)
                if rec is not None:
                    bcol = str(rec.get("border_color", "#38BDF8"))
                    tcol = str(rec.get("text_color", "#E0F2FE"))
                    card.setStyleSheet(
                        f"QFrame {{ background-color: #132234; border: 2px solid {bcol}; border-radius: 7px; }}"
                    )
                    badge_txt = str(rec.get("badge", "★ 추천"))
                else:
                    tcol = "#94A3B8"
                    card.setStyleSheet(
                        "QFrame { background-color: #101620; border: 1px solid #263244; border-radius: 7px; }"
                    )
                    badge_txt = ""

                base_tip = build_gem_tooltip(gname, role=badge_txt or "활 스킬 젬")
                if sup_list:
                    clean_sups = [_clean_gem_lookup_name(s) for s in sup_list]
                    card.setToolTip(base_tip + f"\n\n[{gname}] 추천 보조 젬:\n• " + "\n• ".join(sup_list))
                else:
                    clean_sups = []
                    card.setToolTip(base_tip)

                c_lay = QtWidgets.QHBoxLayout(card)
                c_lay.setContentsMargins(6, 4, 6, 4)
                c_lay.setSpacing(6)
                bpm = resolve_gem_icon_pixmap(gname)
                if bpm is not None:
                    lbl_ic = QtWidgets.QLabel()
                    lbl_ic.setFixedSize(36, 36)
                    lbl_ic.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                    lbl_ic.setStyleSheet("border: none; background: transparent;")
                    lbl_ic.setPixmap(bpm.scaled(34, 34, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
                    c_lay.addWidget(lbl_ic)

                txt_v = QtWidgets.QVBoxLayout()
                txt_v.setContentsMargins(0, 0, 0, 0)
                txt_v.setSpacing(1)
                lbl_n = QtWidgets.QLabel(gname)
                lbl_n.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
                lbl_n.setStyleSheet(f"color: {tcol}; font-weight: bold; font-size: 11px; border: none;")
                txt_v.addWidget(lbl_n)
                if badge_txt:
                    lbl_b = QtWidgets.QLabel(badge_txt)
                    lbl_b.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
                    lbl_b.setStyleSheet("color: #FDE68A; font-size: 9px; font-weight: bold; border: none;")
                    txt_v.addWidget(lbl_b)
                if rec is not None and clean_sups:
                    lbl_sup_s = QtWidgets.QLabel("보조: " + ", ".join(clean_sups[:3]))
                    lbl_sup_s.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
                    lbl_sup_s.setStyleSheet("color: #93C5FD; font-size: 9px; border: none;")
                    txt_v.addWidget(lbl_sup_s)
                c_lay.addLayout(txt_v, 1)

                row_h.addWidget(card)
                self.bow_gem_cards[gname] = card

            row_h.addStretch(1)
            self._bow_grid_box.addLayout(row_h)

    def _rebuild_spirit_cards(self) -> None:
        self._clear_layout(self._spirit_cards_row)
        self.spirit_cards.clear()
        items = (
            list(self._custom_profile.get("spirit_gems") or [])
            if (self._custom_profile and self._custom_profile.get("spirit_gems"))
            else get_recommended_spirit_gems(self._level)
        )
        for sp in items:
            card = QtWidgets.QFrame()
            col = str(sp.get("color", "#5FD3FF"))
            gname = str(sp.get("name", ""))
            card.setProperty("gem_name", gname)
            card.setToolTip(
                build_gem_tooltip(
                    gname,
                    role=f"정신력 오라 · {sp.get('rank', 1)}순위",
                    extra_desc=str(sp.get("desc", "")),
                )
            )
            card.setStyleSheet(
                f"QFrame {{ background-color: #101C2B; border: 1.5px solid {col}; border-radius: 8px; }}"
            )
            c_lay = QtWidgets.QHBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(8)
            spm = resolve_gem_icon_pixmap(gname)
            if spm is not None:
                lbl_sp_ic = QtWidgets.QLabel()
                lbl_sp_ic.setFixedSize(38, 38)
                lbl_sp_ic.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                lbl_sp_ic.setStyleSheet("border: none; background: transparent;")
                lbl_sp_ic.setPixmap(spm.scaled(36, 36, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation))
                c_lay.addWidget(lbl_sp_ic, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            sp_txt = QtWidgets.QVBoxLayout()
            sp_txt.setContentsMargins(0, 0, 0, 0)
            sp_txt.setSpacing(4)
            lbl_t = QtWidgets.QLabel(f"★ {sp.get('rank', 1)}순위 · {gname}")
            lbl_t.setStyleSheet(f"color: {col}; font-weight: bold; font-size: 12px; border: none;")
            sp_txt.addWidget(lbl_t)
            sp_req = get_gem_uncut_requirement(gname)
            lbl_sp_req = QtWidgets.QLabel(f"💎 {sp_req['short_badge']} (Lv.{sp_req['char_level']})")
            lbl_sp_req.setStyleSheet("color: #7DD3FC; font-size: 10px; font-weight: bold; border: none;")
            sp_txt.addWidget(lbl_sp_req)
            lbl_d = QtWidgets.QLabel(str(sp.get("desc", "")))
            lbl_d.setWordWrap(True)
            lbl_d.setStyleSheet("color: #CBD5E1; font-size: 11px; border: none;")
            sp_txt.addWidget(lbl_d)
            c_lay.addLayout(sp_txt, 1)
            self._spirit_cards_row.addWidget(card, 1)
            self.spirit_cards.append(card)


# ── 3. 인앱 아이템 추천 (소지품창 10슬롯 2D 종이인형) ────────────────────
_PAPERDOLL_SLOT_META: Dict[str, Dict[str, Any]] = {
    "helmet": {
        "label": "투구",
        "eq_keys": ("helmet",),
        "core_stats": "최대 생명력 + 원소 저항 + 회피/에너지 보호막",
        "uniques": [
            (1, "금테", "모든 원소 저항 +25~35% · 캠페인 저항 해결 1순위"),
            (27, "전율강철", "상시 맹공(공속·이속 +15%) · 레벨링 속도 최강"),
        ],
    },
    "amulet": {
        "label": "목걸이",
        "eq_keys": ("amulet",),
        "core_stats": "투사체 스킬 레벨 + / 정신력(Spirit) / 생명력·힘·지능",
        "uniques": [],
    },
    "bow": {
        "label": "활",
        "eq_keys": ("bow",),
        "core_stats": "플랫 냉기/물리 피해 + 물리 피해 % + 공격 속도 + 추가 화살",
        "uniques": [
            (1, "과부우박", "화살통 옵션 최대 250% 증폭 · 캠페인 종결급 유니크 활"),
        ],
    },
    "body": {
        "label": "갑옷",
        "eq_keys": ("body", "body_armour"),
        "core_stats": "높은 회피(후반 회피+ES) + 최대 생명력 + 원소 저항 + 정신력",
        "uniques": [
            (1, "여우 그림자", "최대 생명력 시 이동 속도 +10% · 초반 회피 갑옷"),
            (11, "유령의 몸서리", "생명력 50%→에너지 보호막 전환 · 생존력 최강"),
        ],
    },
    "quiver": {
        "label": "화살통",
        "eq_keys": ("quiver",),
        "core_stats": "플랫 냉기 피해 + 활 스킬 피해 + 공격 속도 + 투사체 스킬 레벨",
        "uniques": [],
    },
    "gloves": {
        "label": "장갑",
        "eq_keys": ("gloves",),
        "core_stats": "공격 속도 + 플랫 냉기 피해 + 최대 생명력 + 원소 저항",
        "uniques": [
            (16, "록토니얼의 손길", "공격 속도 +15% · 처치 시 생명력/마나 회복"),
        ],
    },
    "ring1": {
        "label": "반지 1",
        "eq_keys": ("ring", "ring1"),
        "core_stats": "플랫 냉기 피해 + 최대 생명력 + 원소 저항 + 힘/지능",
        "uniques": [
            (1, "검은 심장", "초반 플랫 피해 · 위협 효과로 딜 보강"),
        ],
    },
    "belt": {
        "label": "허리띠",
        "eq_keys": ("belt",),
        "core_stats": "최대 생명력 + 원소 저항 + 힘 + 추가 호부 슬롯",
        "uniques": [],
    },
    "ring2": {
        "label": "반지 2",
        "eq_keys": ("ring2",),
        "core_stats": "원소 저항 + 플랫 냉기 피해 + 마나 수급 + 부족 능력치",
        "uniques": [],
    },
    "boots": {
        "label": "장화",
        "eq_keys": ("boots",),
        "core_stats": "이동 속도 20~35% (필수) + 최대 생명력 + 원소 저항",
        "uniques": [
            (1, "방랑벽", "이동 속도 +20% · 감속 면역 · 액트 필수 장화"),
        ],
    },
}


_SLOT_TO_POE2_TRADE_CATEGORY: Dict[str, str] = {
    "bow": "weapon.bow",
    "활": "weapon.bow",
    "quiver": "armour.quiver",
    "화살통": "armour.quiver",
    "helmet": "armour.helmet",
    "투구": "armour.helmet",
    "body": "armour.chest",
    "body_armour": "armour.chest",
    "갑옷": "armour.chest",
    "gloves": "armour.gloves",
    "장갑": "armour.gloves",
    "boots": "armour.boots",
    "장화": "armour.boots",
    "amulet": "accessory.amulet",
    "목걸이": "accessory.amulet",
    "ring": "accessory.ring",
    "ring1": "accessory.ring",
    "ring2": "accessory.ring",
    "반지": "accessory.ring",
    "반지 1": "accessory.ring",
    "반지 2": "accessory.ring",
    "belt": "accessory.belt",
    "허리띠": "accessory.belt",
}


_KAKAO_TRADE_API_SEARCH_BASE = "https://poe2.kakaogames.com/api/trade/search/poe2"

_SLOT_TO_API_CATEGORY: Dict[str, str] = {
    "bow": "weapon.bow",
    "활": "weapon.bow",
    "quiver": "armour.quiver",
    "화살통": "armour.quiver",
    "helmet": "armour.helmet",
    "투구": "armour.helmet",
    "body": "armour.chest",
    "갑옷": "armour.chest",
    "gloves": "armour.gloves",
    "장갑": "armour.gloves",
    "boots": "armour.boots",
    "장화": "armour.boots",
    "amulet": "accessory.amulet",
    "목걸이": "accessory.amulet",
    "belt": "accessory.belt",
    "허리띠": "accessory.belt",
    "ring": "accessory.ring",
    "ring1": "accessory.ring",
    "ring2": "accessory.ring",
    "반지": "accessory.ring",
    "반지 1": "accessory.ring",
    "반지 2": "accessory.ring",
}


def build_slot_trade_payload(
    slot_key: str,
    level: int = 1,
    recommended_unique: str = "",
    include_stats: bool = True,
) -> Dict[str, Any]:
    """카카오 POE2 거래소 POST API(/api/trade/search/poe2/{league})용 슬롯별 실제 필터 페이로드를 생성합니다."""
    clean_unique = (recommended_unique or "").strip()
    if clean_unique:
        return {
            "query": {
                "name": clean_unique,
                "status": {"option": "securable"},
            },
            "sort": {"price": "asc"},
        }

    sk_raw = (slot_key or "").strip()
    sk_low = sk_raw.lower()
    cat = _SLOT_TO_API_CATEGORY.get(sk_low) or _SLOT_TO_API_CATEGORY.get(sk_raw) or "armour"
    lv = max(1, int(level or 1))

    query_obj: Dict[str, Any] = {
        "status": {"option": "securable"},
        "filters": {
            "type_filters": {"filters": {"category": {"option": cat}}},
            "req_filters": {"filters": {"lvl": {"max": lv}}},
            "trade_filters": {"filters": {"price": {"option": "exalted", "max": 5}}},
        },
    }

    if include_stats:
        stat_filters: List[Dict[str, Any]] = []
        if sk_low in ("quiver", "화살통"):
            stat_filters = [
                {"id": "explicit.stat_1202301673", "value": {"min": 1}},
                {"id": "explicit.stat_1368271171", "value": {"min": 3}},
            ]
        elif sk_low in ("amulet", "목걸이"):
            stat_filters = [
                {"id": "explicit.stat_3981240776", "value": {"min": 30 if lv >= 24 else 15}},
            ]
        elif sk_low in ("gloves", "장갑"):
            stat_filters = [
                {"id": "explicit.stat_3299347043", "value": {"min": 20}},
                {"id": "explicit.stat_681332047", "value": {"min": 5}},
            ]
        elif sk_low in ("ring", "ring1", "ring2", "반지", "반지 1", "반지 2"):
            stat_filters = [
                {"id": "explicit.stat_3299347043", "value": {"min": 20}},
            ]
        if stat_filters:
            query_obj["stats"] = [{"type": "and", "filters": stat_filters}]

    return {"query": query_obj, "sort": {"price": "asc"}}


def resolve_slot_trade_url(
    slot_key: str,
    level: int = 1,
    recommended_unique: str = "",
    league: str = "",
    timeout: float = 6.0,
) -> str:
    """카카오 POE2 거래소 POST API로 실제 H4sI 검색 ID를 발급받아 필터가 채워진 거래소 URL을 반환합니다."""
    lg = (league or "").strip() or _TRADE_DEFAULT_LEAGUE
    lq = urllib.parse.quote(lg, safe="")
    api_url = f"{_KAKAO_TRADE_API_SEARCH_BASE}/{lq}"

    def _post(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Poe2GuideOverlay/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None

    primary = build_slot_trade_payload(
        slot_key,
        level=level,
        recommended_unique=recommended_unique,
        include_stats=True,
    )
    has_stats = bool((primary.get("query") or {}).get("stats"))
    primary_id = ""
    try:
        res1 = _post(primary)
        if res1 is not None:
            sid1 = str(res1.get("id") or "").strip()
            tot1 = int(res1.get("total") or 0)
            if sid1 and (tot1 > 0 or not has_stats):
                return f"{_KAKAO_TRADE_BASE}/{lq}/{sid1}"
            primary_id = sid1
    except Exception:
        pass

    if has_stats:
        try:
            fallback_payload = build_slot_trade_payload(
                slot_key,
                level=level,
                recommended_unique=recommended_unique,
                include_stats=False,
            )
            res2 = _post(fallback_payload)
            if res2 is not None:
                sid2 = str(res2.get("id") or "").strip()
                if sid2:
                    return f"{_KAKAO_TRADE_BASE}/{lq}/{sid2}"
        except Exception:
            pass

    if primary_id:
        return f"{_KAKAO_TRADE_BASE}/{lq}/{primary_id}"
    return build_slot_trade_url(slot_key, item_name=recommended_unique, level=level, league=lg)


def build_slot_trade_url(
    slot: str,
    item_name: str = "",
    level: int = 1,
    league: str = "",
) -> str:
    """장비 슬롯 및 추천 아이템명으로 즉시 검색되는 카카오 POE2 거래소 URL을 생성합니다."""
    lg = (league or "").strip() or _TRADE_DEFAULT_LEAGUE
    clean_name = (item_name or "").strip()
    if clean_name:
        payload: Dict[str, Any] = {
            "query": {
                "status": {"option": "online"},
                "name": clean_name,
            },
            "sort": {"price": "asc"},
        }
    else:
        cat = _SLOT_TO_POE2_TRADE_CATEGORY.get((slot or "").strip().lower(), "") or _SLOT_TO_POE2_TRADE_CATEGORY.get(
            (slot or "").strip(), "armour"
        )
        type_filters: Dict[str, Any] = {
            "category": {"option": cat},
            "rarity": {"option": "rare"},
        }
        payload = {
            "query": {
                "status": {"option": "online"},
                "filters": {
                    "type_filters": {"filters": type_filters},
                    "req_filters": {"filters": {"lvl": {"max": max(1, int(level or 1))}}},
                },
            },
            "sort": {"price": "asc"},
        }

    q_str = urllib.parse.quote(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return f"{_KAKAO_TRADE_BASE}/{urllib.parse.quote(lg)}?q={q_str}"


class InAppEquipmentPaperdollWidget(QtWidgets.QWidget):
    """🛡️ 아이템 추천 탭용 실제 POE2 소지품창 10슬롯 2D 종이인형(Paperdoll) 위젯."""

    _trade_url_resolved = QtCore.Signal(str, str)

    def __init__(
        self,
        on_open_trade_url: Optional[Callable[[str], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
        store: Optional[GuideDataStore] = None,
    ) -> None:
        super().__init__(parent)
        self._trade_url_resolved.connect(self._on_trade_url_resolved)
        self._store = store or GuideDataStore()
        self._level: int = 1
        self._league: str = ""
        self._on_open_trade_url: Callable[[str], None] = on_open_trade_url or (lambda u: open_trade_url_single_tab(u))
        self._custom_profile: Optional[Dict[str, Any]] = None
        self._equipped_items: Dict[str, Any] = {}
        self.slot_widgets: Dict[str, QtWidgets.QToolButton] = {}
        self._selected_slot: str = "bow"

        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Minimum)
        self.setMinimumHeight(520)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        frame = QtWidgets.QFrame()
        frame.setStyleSheet(
            "QFrame { background-color: #090D14; border: 1.5px solid #8C6D38; border-radius: 10px; }"
        )
        f_lay = QtWidgets.QVBoxLayout(frame)
        f_lay.setContentsMargins(14, 12, 14, 12)
        f_lay.setSpacing(12)

        self.lbl_header = QtWidgets.QLabel("🛡️ 소지품창 장비 추천 (실제 인게임 10슬롯 배치 · 슬롯 클릭 시 상세 팁)")
        self.lbl_header.setStyleSheet(
            "background-color: #261D0F; color: #FDE68A; border: 1px solid #C99846; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        f_lay.addWidget(self.lbl_header)

        # 실제 POE2 소지품창 2D 3행 6열 그리드 (고정 행 높이 + 충분한 간격으로 0px 겹침 보장)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(12)

        layout_specs = [
            # (slot_key, row, col, row_span, col_span, fixed_h, icon_w, icon_h)
            ("helmet", 0, 2, 1, 2, 112, 48, 48),
            ("amulet", 0, 4, 1, 2, 112, 48, 48),
            ("bow", 1, 0, 1, 2, 168, 68, 104),
            ("body", 1, 2, 1, 2, 168, 72, 96),
            ("quiver", 1, 4, 1, 2, 168, 68, 104),
            ("gloves", 2, 0, 1, 1, 112, 46, 46),
            ("ring1", 2, 1, 1, 1, 112, 46, 46),
            ("belt", 2, 2, 1, 2, 112, 46, 46),
            ("ring2", 2, 4, 1, 1, 112, 46, 46),
            ("boots", 2, 5, 1, 1, 112, 46, 46),
        ]
        self._slot_icon_sizes: Dict[str, Tuple[int, int]] = {}
        for skey, r, c, rs, cs, fixed_h, iw, ih in layout_specs:
            btn = QtWidgets.QToolButton()
            btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setFixedHeight(fixed_h)
            btn.setIconSize(QtCore.QSize(iw, ih))
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setToolTip("클릭 시 카카오 POE2 거래소 바로 열기")
            btn.clicked.connect(lambda _=False, k=skey: self.on_slot_clicked(k))
            grid.addWidget(btn, r, c, rs, cs)
            self.slot_widgets[skey] = btn
            self._slot_icon_sizes[skey] = (iw, ih)

        f_lay.addLayout(grid)

        self.lbl_slot_detail = QtWidgets.QLabel("슬롯을 클릭하면 추천 옵션과 유니크 구매 팁을 보여줍니다.")
        self.lbl_slot_detail.setWordWrap(True)
        self.lbl_slot_detail.setMinimumHeight(64)
        self.lbl_slot_detail.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Minimum)
        self.lbl_slot_detail.setStyleSheet(
            "background-color: #101A28; color: #E2E8F0; border: 1px solid #334E68; "
            "border-radius: 7px; padding: 8px 12px; font-size: 12px;"
        )
        f_lay.addWidget(self.lbl_slot_detail)
        outer.addWidget(frame)

        self.update_gear(level=1, equipped_items={})

    def set_custom_build_profile(self, profile: Optional[Dict[str, Any]]) -> None:
        """커스텀 빌드 URL 프로필을 장비 추천 슬롯에 즉시 반영합니다. None 또는 기본 빌드면 아이스샷으로 원복."""
        if isinstance(profile, dict) and not profile.get("is_default", False):
            self._custom_profile = dict(profile)
        else:
            self._custom_profile = None
        self.update_gear(level=self._level, equipped_items=self._equipped_items)

    def _slot_core_stats_text(self, slot_key: str) -> str:
        if self._custom_profile:
            custom_map = self._custom_profile.get("slot_core_stats") or {}
            if slot_key in custom_map and str(custom_map[slot_key]).strip():
                return str(custom_map[slot_key]).strip()
        if self._level < 80:
            grounded_map = {
                "bow": "높은 물리 DPS (얼음 화살 80% 냉기 전환), 물리 피해 증가, 공격 고정 피해, 공격 속도, 투사체 스킬 레벨",
                "quiver": "공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨",
                "helmet": "최대 생명력, 회피, 부족한 원소 저항",
                "body": "높은 회피, 최대 생명력, 부족한 원소 저항, 정신력",
                "gloves": "공격 속도, 공격 고정 피해, 최대 생명력, 부족한 원소 저항",
                "boots": "이동 속도, 최대 생명력, 회피, 부족한 원소 저항",
                "amulet": "투사체 스킬 레벨, 정신력, 최대 생명력, 부족한 능력치와 저항",
                "ring1": "공격 고정 피해, 최대 생명력, 부족한 원소 저항, 마나 수급",
                "ring2": "부족한 원소 저항, 공격 고정 피해, 최대 생명력, 마나 수급",
                "belt": "최대 생명력, 부족한 원소 저항, 힘, 호부 슬롯",
            }
            if slot_key in grounded_map:
                return grounded_map[slot_key]
        endgame_map = {
            "bow": "높은 물리 DPS (80% 냉기 전환), 물리 피해 증가, 공격 고정 피해, 공격 속도, 치명타 확률, 투사체 스킬 레벨",
            "quiver": "공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨, 치명타",
            "helmet": "에너지 보호막, 최대 생명력, 회피, 원소와 카오스 저항",
            "body": "높은 회피, 에너지 보호막, 최대 생명력, 원소 저항, 정신력",
            "gloves": "공격 속도, 공격 고정 피해, 최대 생명력, 원소 저항",
            "boots": "이동 속도 30% 이상, 최대 생명력, 회피, 원소와 카오스 저항",
            "amulet": "투사체 스킬 레벨, 정신력, 치명타, 최대 생명력과 저항",
            "ring1": "공격 고정 피해, 최대 생명력, 원소와 카오스 저항, 마나 수급",
            "ring2": "원소와 카오스 저항, 공격 고정 피해, 최대 생명력, 마나 수급",
            "belt": "최대 생명력, 원소와 카오스 저항, 힘, 호부 슬롯",
        }
        return endgame_map.get(slot_key, str(_PAPERDOLL_SLOT_META[slot_key]["core_stats"]))

    def _slot_uniques_list(self, slot_key: str) -> List[Tuple[int, str, str]]:
        if self._custom_profile:
            custom_u = (self._custom_profile.get("recommended_uniques") or {}).get(slot_key)
            if isinstance(custom_u, list):
                return [(int(u[0]), str(u[1]), str(u[2])) for u in custom_u if len(u) >= 3]
            return []
        if self._level > 40:
            return []
        return list(_PAPERDOLL_SLOT_META[slot_key]["uniques"])

    def _find_equipped_for_slot(self, slot_key: str) -> Optional[Dict[str, Any]]:
        meta = _PAPERDOLL_SLOT_META[slot_key]
        for ek in meta["eq_keys"]:
            rec = self._equipped_items.get(ek)
            if isinstance(rec, dict) and rec.get("name"):
                return rec
        return None

    def _recommended_unique_for_slot(self, slot_key: str) -> Optional[Tuple[int, str, str]]:
        uniques = self._slot_uniques_list(slot_key)
        elig = [u for u in uniques if self._level >= u[0]]
        if elig:
            return elig[-1]
        return uniques[0] if uniques else None

    def update_gear(self, level: int = 1, equipped_items: Optional[Dict[str, Any]] = None) -> None:
        self._level = max(1, int(level or 1))
        self._equipped_items = dict(equipped_items or {})
        if self._custom_profile:
            bname = str(self._custom_profile.get("build_name", "커스텀 빌드"))
            self.lbl_header.setText(f"🛡️ 소지품창 장비 추천 | {bname} (Lv.{self._level}, 클릭 시 거래소 열기)")
        else:
            _, _, rng_lbl = nonoverlap_stage_bounds(self._level)
            self.lbl_header.setText(f"🛡️ 소지품창 장비 추천 (Lv.{self._level} {rng_lbl}, 클릭 시 거래소 열기)")

        for skey, btn in self.slot_widgets.items():
            meta = _PAPERDOLL_SLOT_META[skey]
            label = meta["label"]
            eq = self._find_equipped_for_slot(skey)
            rec_u = self._recommended_unique_for_slot(skey)
            if eq is not None:
                ename = str(eq.get("name", "장착 중"))
                grade = str(eq.get("grade", ""))
                score = eq.get("score", "")
                extra = f" ({grade}/{score}점)" if grade else ""
                btn.setText(f"[{label}]\n✅ {ename}{extra}")
                ipm = resolve_item_icon_pixmap(ename, slot_key=skey)
                if ipm is not None:
                    iw, ih = self._slot_icon_sizes.get(skey, (48, 48))
                    btn.setIcon(QtGui.QIcon(ipm.scaled(iw, ih, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)))
                btn.setStyleSheet(
                    "QToolButton { background-color: #0D2920; color: #A7F3D0; border: 1.5px solid #34D399; "
                    "border-radius: 7px; padding: 6px; font-weight: bold; font-size: 11px; }"
                    "QToolButton:hover { background-color: #133B2E; }"
                )
            elif rec_u is not None:
                min_lv, uname, _note = rec_u
                lv_tag = f"Lv.{min_lv}+" if min_lv > 1 else "Lv.1+"
                btn.setText(f"[{label}]\n🛒 {uname} ({lv_tag})")
                ipm = resolve_item_icon_pixmap(uname, slot_key=skey)
                if ipm is not None:
                    iw, ih = self._slot_icon_sizes.get(skey, (48, 48))
                    btn.setIcon(QtGui.QIcon(ipm.scaled(iw, ih, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)))
                btn.setStyleSheet(
                    "QToolButton { background-color: #211A0E; color: #FDE68A; border: 1.5px solid #C99846; "
                    "border-radius: 7px; padding: 6px; font-weight: bold; font-size: 11px; }"
                    "QToolButton:hover { background-color: #302514; }"
                )
            else:
                btn.setText(f"[{label}]\n레어 추천")
                ipm = resolve_item_icon_pixmap("", slot_key=skey)
                if ipm is not None:
                    iw, ih = self._slot_icon_sizes.get(skey, (48, 48))
                    btn.setIcon(QtGui.QIcon(ipm.scaled(iw, ih, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)))
                btn.setStyleSheet(
                    "QToolButton { background-color: #111926; color: #CBD5E1; border: 1px solid #334155; "
                    "border-radius: 7px; padding: 6px; font-size: 11px; }"
                    "QToolButton:hover { background-color: #182334; border-color: #5FD3FF; }"
                )

        self.select_slot(self._selected_slot)

    def select_slot(self, slot_key: str) -> None:
        if slot_key not in _PAPERDOLL_SLOT_META:
            return
        self._selected_slot = slot_key
        meta = _PAPERDOLL_SLOT_META[slot_key]
        eq = self._find_equipped_for_slot(slot_key)
        uniques = self._slot_uniques_list(slot_key)
        lines = [f"📌 [{meta['label']}] 핵심 추천 스탯: {self._slot_core_stats_text(slot_key)}"]
        if eq is not None:
            lines.append(f"✅ 현재 장착 중: {eq.get('name', '')} ({eq.get('score', 0)}점 / {eq.get('grade', '-')})")
        if uniques:
            u_str = " | ".join(f"🛒 {name} (Lv.{lv}+): {note}" for lv, name, note in uniques)
            lines.append(u_str)
        elif not self._custom_profile and self._level > 40:
            lines.append("필수 유니크 강제 없이 현재 레벨에 맞는 레어 장비로 물리 DPS와 생존을 챙기세요.")
        self.lbl_slot_detail.setText("\n".join(lines))

    def on_slot_clicked(self, slot_key: str) -> None:
        """슬롯 클릭 시 상세 정보를 갱신하고 백그라운드에서 H4sI 필터 URL을 발급받아 카카오 거래소를 엽니다."""
        if slot_key not in _PAPERDOLL_SLOT_META:
            return
        self.select_slot(slot_key)
        meta = _PAPERDOLL_SLOT_META[slot_key]
        rec_u = self._recommended_unique_for_slot(slot_key)
        item_name = rec_u[1] if rec_u is not None else ""
        target_label = f"{item_name} (유니크)" if item_name else f"{meta['label']} 레어 (Lv.{self._level} 이하)"
        self.lbl_slot_detail.setText(f"{self.lbl_slot_detail.text()}\n⏳ 카카오 거래소 필터 생성 중... ({target_label})")

        level_snap = int(self._level)
        league_snap = str(self._league)

        def _worker() -> None:
            url = resolve_slot_trade_url(
                slot_key,
                level_snap,
                recommended_unique=item_name,
                league=league_snap,
            )
            try:
                self._trade_url_resolved.emit(url, target_label)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_trade_url_resolved(self, url: str, target_label: str) -> None:
        cur_txt = self.lbl_slot_detail.text()
        loading_line = f"⏳ 카카오 거래소 필터 생성 중... ({target_label})"
        done_line = f"🔗 카카오 거래소 열림: {target_label}"
        if loading_line in cur_txt:
            self.lbl_slot_detail.setText(cur_txt.replace(loading_line, done_line))
        else:
            self.lbl_slot_detail.setText(f"{cur_txt}\n{done_line}")
        try:
            self._on_open_trade_url(url)
        except Exception:
            pass


# ── 4. 인앱 퀘스트 가이드 (액트 1~3 공략 사전 + 영구 보상 체크리스트) ──────
_QUEST_GUIDE_DB: List[Dict[str, Any]] = [
    # ── Act 1 ──
    {
        "quest_key": "a1_mad_wolf",
        "keys": ("오검의 미친 늑대", "지오노르"),
        "act": 1,
        "badge": "메인 필수",
        "category": "main",
        "reward": "액트 1 완료 · 액트 2 아르듀라 카라반 해금",
        "linked_quests": "🔗 선행 퀘스트: '수수께끼의 그늘'(그렐우드·붉은 골짜기 룬 3개) 완료 후 오검 마을·저택 진입",
        "action_now": "1) 오검 마을에서 처형자 처치 → 2) 오검 저택 지하 3층 '지오노르' 처치 → 3) 두건 쓴 자 대화로 액트 2 진입!",
        "steps": [
            "오검 마을에서 처형자를 처치해 레오크를 해방한 뒤 오검 저택 성벽으로 진입합니다.",
            "오검 저택 지하(1~3층)로 내려가 최종 보스 '지오노르(미친 늑대)'를 처치합니다.",
            "처치 후 두건 쓴 자와 대화해 액트 2로 이동합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "오검 마을", "action": "처형자 처치 · 레오크 해방", "tag": ""},
            {"id": "s2", "zone": "오검 저택 성벽", "action": "저택 진입 · 지하 1~3층 돌파", "tag": ""},
            {"id": "s3", "zone": "오검 저택 지하", "action": "지오노르(미친 늑대) 처치", "tag": "★ 보스"},
            {"id": "s4", "zone": "클리어펠 야영지", "action": "두건 쓴 자 대화 · 액트 2 이동", "tag": "완료"},
        ],
    },
    {
        "quest_key": "a1_ominous_altars",
        "keys": ("수수께끼의 그늘", "으스스한 덩굴", "붉은 골짜기", "붉은 계곡"),
        "act": 1,
        "badge": "메인 필수",
        "category": "main",
        "reward": "메인 스토리 진행 (그렐우드 봉인 해제)",
        "steps": [
            "붉은 골짜기(붉은 계곡)에서 녹슨 제단 3곳을 활성화해 룬의 인장을 모읍니다.",
            "그렐우드 중앙 나무(봉인된 숲)에서 인장을 사용해 으스스한 덩굴·사냥터 방면으로 진행합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "붉은 계곡", "action": "녹슨 제단 3곳 · 룬 인장 획득", "tag": ""},
            {"id": "s2", "zone": "그렐우드", "action": "중앙 봉인 나무에 룬 사용", "tag": ""},
            {"id": "s3", "zone": "으스스한 덩굴", "action": "덩굴 통과 · 사냥터 진입", "tag": "진행"},
        ],
    },
    {
        "quest_key": "a1_forged_in_blood",
        "keys": ("피로 벼려지다", "피로 버려지다", "집정관의 능묘", "라클란"),
        "act": 1,
        "badge": "메인 필수",
        "category": "main",
        "reward": "메인 스토리 진행 (오검 마을 진입 열쇠)",
        "steps": [
            "영원의 묘지에서 드래븐의 영묘·아시니아의 영묘 보스를 각각 처치해 열쇠 조각 2개를 얻습니다.",
            "집정관의 능묘로 들어가 라클란을 처치하고 오검 농지 → 오검 마을로 넘어갑니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "영원의 묘지", "action": "드래븐·아시니아 처치 · 열쇠 2개", "tag": ""},
            {"id": "s2", "zone": "집정관의 능묘", "action": "라클란 처치 · 관문 개방", "tag": "★ 보스"},
            {"id": "s3", "zone": "오검 농지", "action": "오검 마을 입구로 이동", "tag": "진행"},
        ],
    },
    {
        "quest_key": "a1_muster",
        "keys": ("소집", "클리어펠 야영지", "부풀어 오른 방앗간"),
        "act": 1,
        "badge": "메인 필수",
        "category": "main",
        "reward": "초반 마을 개방 · 스킬 젬 보상",
        "steps": [
            "강둑에서 '부풀어 오른 방앗간 주인'을 처치하고 클리어펠 야영지로 진입합니다.",
            "마을 NPC(렌리·우나·핀)와 대화해 초반 퀘스트와 보상 젬을 챙깁니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "강둑", "action": "부풀어 오른 방앗간지기 처치", "tag": ""},
            {"id": "s2", "zone": "클리어펠 야영지", "action": "렌리·우나·핀 대화 · 젬 수령", "tag": "보상"},
            {"id": "s3", "zone": "클리어펠", "action": "북쪽 출구로 사냥 시작", "tag": "진행"},
        ],
    },
    {
        "quest_key": "a1_beira",
        "keys": ("불길한 제단", "베이라", "부패한 무리", "의식 제단"),
        "act": 1,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 냉기 저항 +10% (클리어펠 베이라 처치) / 의식 제단 정화 시 프레이쏜 보스 해금",
        "steps": [
            "클리어펠 북쪽 캠프에서 보스 '부패한 무리 베이라'를 처치하면 영구 냉기 저항 +10%를 즉시 획득합니다.",
            "프레이쏜 구역에서는 맵 곳곳의 의식 제단 3~4개를 찾아 정화한 뒤 최종 제단에서 보스전을 진행합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "클리어펠", "action": "북쪽 캠프 탐색 · 베이라 조우", "tag": ""},
            {"id": "s2", "zone": "클리어펠", "action": "베이라 처치 · 냉기 저항 +10%", "tag": "★ 보상"},
            {"id": "s3", "zone": "프레이쏜", "action": "의식 제단 3~4곳 정화", "tag": "진행"},
        ],
    },
    {
        "quest_key": "a1_mud_burrow",
        "keys": ("진흙 토굴", "포식자"),
        "act": 1,
        "badge": "선택 · 스킵 가능",
        "category": "optional",
        "reward": "미가공 스킬 젬 (영구 스탯 보상 없음 — 빠른 진행 시 스킵 가능)",
        "steps": [
            "클리어펠과 연결된 선택 구역입니다. 보스 '포식자'는 영구 능력치 보상이 없습니다.",
            "스킬 젬이 부족할 때만 들르고, 빠른 캠페인 진행 시 그렐우드로 바로 넘어가도 됩니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "클리어펠", "action": "선택 구역 · 스킵 가능", "tag": "선택"},
            {"id": "s2", "zone": "진흙 토굴", "action": "포식자 처치 · 스킬 젬 획득", "tag": ""},
            {"id": "s3", "zone": "그렐우드", "action": "메인 경로 복귀", "tag": "진행"},
        ],
    },
    {
        "quest_key": "a1_king_in_mists",
        "keys": ("안개 속의 왕", "프레이쏜", "프레이손"),
        "act": 1,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 정신력 +30 (얼음의 전령 · 바람의 무희 동시 활성화 필수!)",
        "steps": [
            "사냥터에서 연결된 프레이쏜(프레이손)으로 들어가 의식 제단을 정화합니다.",
            "보스 '안개 속의 왕' 처치 시 드랍되는 보석 해골을 사용하면 영구 정신력 +30을 얻습니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "사냥터", "action": "프레이쏜 입구 탐색 · 진입", "tag": ""},
            {"id": "s2", "zone": "프레이쏜", "action": "의식 제단 정화 · 최종 제단 활성", "tag": ""},
            {"id": "s3", "zone": "프레이쏜", "action": "안개 속의 왕 처치 · 정신력 +30", "tag": "★ 보상"},
        ],
    },
    {
        "quest_key": "a1_candlemass",
        "keys": ("양초의 대가", "캔들마스", "오검 저택"),
        "act": 1,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 최대 생명력 +20",
        "steps": [
            "오검 저택 1층의 의식 방에서 보스 '양초의 대가(캔들마스)'를 처치합니다.",
            "드랍되는 '살아있는 정수'를 클릭해 사용하면 영구 최대 생명력 +20을 획득합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "오검 저택 1층", "action": "의식 방 탐색 · 제단 클릭", "tag": ""},
            {"id": "s2", "zone": "오검 저택 1층", "action": "양초의 대가 처치", "tag": ""},
            {"id": "s3", "zone": "인벤토리", "action": "살아있는 정수 사용 · 생명력 +20", "tag": "★ 보상"},
        ],
    },
    {
        "quest_key": "a1_una_lute",
        "keys": ("우나의 류트", "대장간 찾기", "렌리의 도구"),
        "act": 1,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "우나의 류트: 영구 패시브 포인트 +2 / 렌리의 도구: 분해 작업대 해금",
        "steps": [
            "오검 농지 오두막(우나의 집)에서 '우나의 류트'를 주워 마을 우나에게 반납하면 패시브 포인트 +2를 받습니다.",
            "오검 마을 대장간에서 '렌리의 도구'를 회수해 반납하면 장비 분해 작업대가 열립니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "오검 농지", "action": "우나의 집 · 우나의 류트 획득", "tag": ""},
            {"id": "s2", "zone": "오검 마을", "action": "대장간 · 렌리의 도구 획득", "tag": ""},
            {"id": "s3", "zone": "클리어펠 야영지", "action": "우나·렌리 보고 · 패시브 +2", "tag": "★ 보상"},
        ],
    },
    # ── Act 2 ──
    {
        "quest_key": "a2_horn_vastiri",
        "keys": ("유골의 등두", "등두", "바스티리의 뿔피리", "뿔피리", "모드룬"),
        "act": 2,
        "badge": "메인 필수",
        "category": "main",
        "reward": "모래폭풍 해제 · 드레드노트 진입 경로 개방",
        "linked_quests": "🔗 연결 퀘스트 3종: ① 모드룬 광산(유골의 등두) · ② 거인의 동굴(뿔피리) · ③ 매장된 신전(불의 정수) → 모두 모아야 드레드노트 진입!",
        "action_now": "1) 아르듀라 카라반 사막 지도에서 '모드룬 채석장' 이동 → 2) '모드룬 광산' 깊숙이 들어가 '루드자' 처치 후 '유골의 등두' 줍기 → 3) 카라반 아살라 보고!",
        "steps": [
            "아르듀라 카라반 사막 지도에서 모드룬 채석장 → 모드룬 광산 깊숙이 진입해 루드자를 처치합니다.",
            "유골의 등두를 획득해 아르듀라 카라반 아살라에게 보고하고 뿔피리를 완성합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "아르듀라 카라반", "action": "사막 지도에서 모드룬 채석장 이동", "tag": ""},
            {"id": "s2", "zone": "모드룬 채석장 → 광산", "action": "광산 깊숙이 진입 · 루드자 처치", "tag": "★ 보스"},
            {"id": "s3", "zone": "모드룬 광산", "action": "유골의 등두 획득", "tag": "핵심"},
            {"id": "s4", "zone": "아르듀라 카라반", "action": "아살라에게 보고 · 뿔피리 완성", "tag": "완료"},
        ],
    },
    {
        "quest_key": "a2_ancient_vows",
        "keys": ("고대의 맹세", "고대의 변이", "유물의 용도", "유물의 효능", "카발라 유물", "카발라 부족 유물", "태양 유물", "태양 부족 유물", "거신의 계곡", "거인의 계곡", "유물"),
        "act": 2,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 보너스 선택 (캠페인 추천: 플라스크 마나 회복 +15% · 언제든 무료 변경 가능)",
        "linked_quests": "🔗 연결 진행: [케스] 카발라 유물 + [뼈 구덩이] 태양 유물 2개를 먼저 주워야 제단에 끼울 수 있음",
        "action_now": "1) 케스·뼈 구덩이에서 몹 잡아 초록 유물 2개 줍기 → 2) 거신의 계곡 거점 바로 옆 '고대 제단'에 2개 끼우기 → 3) '플라스크 마나 회복 +15%' 클릭하면 완료!",
        "steps": [
            "1) '케스' 구역 몬스터 사냥으로 [카발라 부족 유물] 1개를 획득합니다.",
            "2) '뼈 구덩이' 구역 몬스터 사냥으로 [태양 부족 유물] 1개를 획득합니다.",
            "3) '거신의 계곡' 거점 바로 옆 제단에 유물 2개를 끼우고 보상을 선택합니다.",
            "4) 캠페인 추천: 플라스크 마나 회복 +15% (제단에서 언제든 무료로 변경 가능!).",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "케스", "action": "몹 사냥 · 카발라 부족 유물 획득", "tag": ""},
            {"id": "s2", "zone": "뼈 구덩이", "action": "몹 사냥 · 태양 부족 유물 획득", "tag": ""},
            {"id": "s3", "zone": "거신의 계곡", "action": "거점 옆 고대 제단에 유물 2개 장착", "tag": ""},
            {"id": "s4", "zone": "보상 선택", "action": "마나 플라스크 +15% 선택 (변경 가능)", "tag": "★ 보상"},
        ],
    },
    {
        "quest_key": "a2_sekhema_trial",
        "keys": ("세케마의 시련", "발발라", "배반자의 통로", "전직", "바리아"),
        "act": 2,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "1차 전직(데드아이 등 어센던시) 해금!",
        "linked_quests": "🔗 선행 퀘스트: [배반자의 통로]에서 발발라를 먼저 처치해 '세케마의 바리아' 획득",
        "action_now": "1) 배반자의 통로에서 봉인 문양 찾아 '발발라' 처치 → 2) 드랍된 '세케마의 바리아' 줍기 → 3) 카라반 지도로 '세케마의 시련' 이동해 1층 클리어(1차 전직)!",
        "steps": [
            "배반자의 통로 구역에서 보스 '발발라'를 처치하고 '세케마의 바리아'를 획득합니다.",
            "아르듀라 카라반 지도로 '세케마의 시련'에 이동해 시련 1층을 클리어하면 1차 전직이 해금됩니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "배반자의 통로", "action": "봉인 문양 탐색 · 발발라 처치", "tag": ""},
            {"id": "s2", "zone": "배반자의 통로", "action": "세케마의 바리아 획득", "tag": "핵심"},
            {"id": "s3", "zone": "아르듀라 카라반", "action": "사막 지도에서 세케마의 시련 이동", "tag": ""},
            {"id": "s4", "zone": "세케마의 시련", "action": "시련 클리어 · 1차 전직 해금", "tag": "★ 전직"},
        ],
    },
    {
        "quest_key": "a2_trail_corruption",
        "keys": ("타락의 흔적", "아르듀라의 세케마", "아르듀라", "세케마", "할라니 관문", "자만라", "야만라", "드레드노트"),
        "act": 2,
        "badge": "메인 필수",
        "category": "main",
        "reward": "액트 2 메인 스토리 진행 · 자만라 처치 시 액트 3 해금",
        "linked_quests": "🔗 연결 퀘스트: '바스티리의 뿔피리' 3종 완료 후 드레드노트(자만라) 최종전 진행",
        "action_now": "1) 아르듀라 카라반 아살라와 대화 → 2) 바스티리의 뿔피리 3종 완료 후 모래폭풍 해제 → 3) 드레드노트 선봉대 '자만라' 처치!",
        "steps": [
            "바스티리 외곽에서 라스브레이커를 처치한 뒤 아르듀라 카라반 아살라(세케마)와 대화합니다.",
            "할라니 관문 → 데샤르 → 드레드노트 순으로 자만라를 추격해 처치합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "바스티리 외곽", "action": "라스브레이커 처치", "tag": ""},
            {"id": "s2", "zone": "아르듀라 카라반", "action": "아살라(세케마)와 대화", "tag": ""},
            {"id": "s3", "zone": "할라니 관문 → 데샤르", "action": "자만라 추격 · 첨탑 진행", "tag": ""},
            {"id": "s4", "zone": "드레드노트", "action": "자만라 처치 · 액트 2 클리어", "tag": "★ 보스"},
        ],
    },
    {
        "quest_key": "a2_lost_city",
        "keys": ("잃어버린 도시", "카발라", "매장된 신전", "불의 정수", "케스"),
        "act": 2,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 패시브 스킬 포인트 +2 (카발라) · 불의 정수 획득",
        "linked_quests": "🔗 연결 진행: [케스] 카발라 처치(패시브 +2)와 [고대의 맹세] 카발라 유물 파밍을 한 번에 병행 가능!",
        "action_now": "1) 케스 외곽 아레나 '카발라' 처치(패시브 +2) → 2) 잃어버린 도시 → 매장된 신전 보스 처치 후 '불의 정수' 회수 → 3) 카라반 아살라 보고!",
        "steps": [
            "케스 외곽 아레나에서 '카발라(조임꾼 여왕)'를 처치해 패시브 포인트 +2를 얻습니다.",
            "잃어버린 도시 → 매장된 신전으로 진입해 보스를 처치하고 불의 정수를 회수해 아살라에게 보고합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "케스", "action": "외곽 아레나 · 카발라 처치 (패시브 +2)", "tag": "★ 보상"},
            {"id": "s2", "zone": "잃어버린 도시", "action": "매장된 신전 입구 탐색", "tag": ""},
            {"id": "s3", "zone": "매장된 신전", "action": "보스 처치 · 불의 정수 획득", "tag": "핵심"},
            {"id": "s4", "zone": "아르듀라 카라반", "action": "아살라 보고", "tag": "완료"},
        ],
    },
    {
        "quest_key": "a2_ivory_thief",
        "keys": ("상아 도둑", "송아 도둑", "상아", "이코르", "에크발", "마스토돈"),
        "act": 2,
        "badge": "메인 필수",
        "category": "main",
        "reward": "마스토돈 엄니 획득 · 바스티리의 뿔피리 완성 핵심 재료",
        "linked_quests": "🔗 연결 퀘스트: '바스티리의 뿔피리' 3대 재료 중 하나! (뼈 구덩이 진입 시 '고대의 맹세' 태양 유물도 함께 파밍 가능)",
        "action_now": "1) 아르듀라 카라반 사막 지도에서 '마스토돈 황무지' → '뼈 구덩이' 진입 → 2) 보스 처치 후 '마스토돈 엄니' 획득 → 3) 카라반 아살라 보고!",
        "steps": [
            "마스토돈 황무지를 지나 '뼈 구덩이'로 진입합니다.",
            "뼈 구덩이 보스를 처치해 마스토돈 엄니(뿔피리 재료)를 회수하고 아살라에게 보고합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "마스토돈 황무지", "action": "뼈 구덩이 입구 탐색 · 이동", "tag": ""},
            {"id": "s2", "zone": "뼈 구덩이", "action": "보스 처치 · 마스토돈 엄니 획득", "tag": "★ 핵심"},
            {"id": "s3", "zone": "뼈 구덩이", "action": "몹 사냥 · 태양 유물 함께 파밍", "tag": "팁"},
            {"id": "s4", "zone": "아르듀라 카라반", "action": "아살라 보고 · 뿔피리 진행", "tag": "완료"},
        ],
    },
    {
        "quest_key": "a2_tradition_toll",
        "keys": ("전통적인 통행료", "데샤르", "갈라진 자매", "애도의 첨탑"),
        "act": 2,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 패시브 포인트 +2 (샴브린 보고) · 영구 번개 저항 +10% (갈라진 자매 제단)",
        "linked_quests": "🔗 동시 완료 팁: [데샤르] 편지 회수 + [애도의 첨탑] 갈라진 자매 제단(번개 저항 +10%)을 한 루트로 완료!",
        "action_now": "1) 데샤르 시신에서 '최후의 편지' 줍기 → 2) 애도의 첨탑 '갈라진 자매' 제단 클릭(번개 저항 +10%) → 3) 카라반 샴브린 보고(패시브 +2)!",
        "steps": [
            "데샤르에서 사망한 가문 시신으로부터 최후의 편지를 주워 카라반 샴브린에게 전달합니다.",
            "애도의 첨탑의 '갈라진 자매(가루칸)' 제단에서 영구 번개 저항 +10%도 함께 챙깁니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "데샤르", "action": "사망한 가문 시신에서 편지 획득", "tag": ""},
            {"id": "s2", "zone": "애도의 첨탑", "action": "갈라진 자매 제단 (번개 저항 +10%)", "tag": "★ 보상"},
            {"id": "s3", "zone": "아르듀라 카라반", "action": "샴브린 보고 · 패시브 +2 획득", "tag": "★ 보상"},
        ],
    },
    # ── Act 3 ──
    {
        "quest_key": "a3_legacy_vaal",
        "keys": ("바알의 유산", "지구라트", "물길", "도리아니", "검은 방", "바이퍼 나푸아치"),
        "act": 3,
        "badge": "메인 필수",
        "category": "main",
        "reward": "액트 3 메인 스토리 완료 · 상위 난이도/엔드게임 해금",
        "steps": [
            "모래늪지 → 정글 유적 → 침수된 도시 순으로 진행하며 지구라트 관문을 엽니다.",
            "과거 우트잘에서 바이퍼 나푸아치, 검은 방에서 도리아니를 처치합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "정글 유적 → 침수된 도시", "action": "핵심 유물·레버 작동", "tag": ""},
            {"id": "s2", "zone": "지구라트 야영지", "action": "중앙 관문 개방 · 과거 이동", "tag": ""},
            {"id": "s3", "zone": "우트잘", "action": "바이퍼 나푸아치 처치", "tag": "★ 보스"},
            {"id": "s4", "zone": "검은 방", "action": "도리아니 처치 · 액트 3 완료", "tag": "★ 보스"},
        ],
    },
    {
        "quest_key": "a3_chaos_trial",
        "keys": ("혼돈의 시련", "키메라"),
        "act": 3,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "2차 전직 포인트 +2 해금",
        "steps": [
            "키메라 습지 보스 '키메라 자이쿠아'를 처치해 새겨진 최후통첩을 얻습니다.",
            "혼돈의 사원에서 4방 시련을 완주하면 2차 전직(어센던시 포인트 +2)을 획득합니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "키메라 습지", "action": "키메라 처치 · 새겨진 최후통첩 획득", "tag": ""},
            {"id": "s2", "zone": "혼돈의 사원", "action": "제단에 최후통첩 삽입 · 입장", "tag": ""},
            {"id": "s3", "zone": "혼돈의 사원", "action": "4방 시련 완주 · 2차 전직 (+2)", "tag": "★ 전직"},
        ],
    },
    {
        "quest_key": "a3_venom_draught",
        "keys": ("독의 대가", "세르비", "독의 지하실"),
        "act": 3,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 물약 선택 (추천: 기절 한계치 +25% 또는 마나 재생 +25%)",
        "steps": [
            "정글 유적에 있는 '독의 지하실'에서 시체로부터 독 약병을 회수해 마을 세르비에게 전달합니다.",
            "3가지 영구 버프 중 하나를 선택합니다(아이스샷 데드아이 추천: 기절 한계치 또는 마나 재생 +25%).",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "정글 유적", "action": "독의 지하실 입구 탐색 · 진입", "tag": ""},
            {"id": "s2", "zone": "독의 지하실", "action": "시신 탐색 · 독 약병 회수", "tag": ""},
            {"id": "s3", "zone": "지구라트 야영지", "action": "세르비 보고 · 영구 물약 선택", "tag": "★ 보상"},
        ],
    },
    {
        "quest_key": "a3_sacrificial_heart",
        "keys": ("희생의 심장", "아고라트", "우트잘"),
        "act": 3,
        "badge": "영구 보상 필수!",
        "category": "reward",
        "reward": "영구 패시브 스킬 포인트 +2",
        "steps": [
            "우트잘 또는 아고라트 사냥 중 드랍되는 '희생의 심장'을 줍습니다.",
            "아고라트 맵 중앙의 피의 제단에 심장을 놓고 단검으로 찌르면 영구 패시브 포인트 +2를 얻습니다.",
        ],
        "flow_steps": [
            {"id": "s1", "zone": "우트잘 / 아고라트", "action": "사냥 드랍 · 희생의 심장 획득", "tag": ""},
            {"id": "s2", "zone": "아고라트 중앙", "action": "피의 제단에 심장 배치 · 단검 클릭", "tag": ""},
            {"id": "s3", "zone": "보상 획득", "action": "스킬의 서 사용 · 패시브 +2", "tag": "★ 보상"},
        ],
    },
]

_ACT_PERMANENT_REWARDS: Dict[int, List[Tuple[str, str, str]]] = {
    1: [
        ("act1_cold_res", "클리어펠 · 베이라 처치", "영구 냉기 저항 +10%"),
        ("act1_passive_crowbell", "사냥터 · 까마귀 종 처치", "영구 패시브 포인트 +2"),
        ("act1_spirit_king", "프레이쏜 · 안개 속의 왕 처치", "영구 정신력 +30"),
        ("act1_passive_lute", "오검 농지 · 우나의 류트 반납", "영구 패시브 포인트 +2"),
        ("act1_life_candle", "오검 저택 · 양초의 대가 처치", "영구 최대 생명력 +20"),
    ],
    2: [
        ("act2_ascendancy1", "배반자의 통로 · 발발라 → 세케마의 시련", "1차 전직(어센던시) 해금"),
        ("act2_passive_kabala", "케스 · 카발라 처치", "영구 패시브 포인트 +2"),
        ("act2_ancient_vows", "거신의 계곡 · 고대의 맹세 (유물 2개)", "플라스크 마나 회복 +15% (추천)"),
        ("act2_passive_letter", "데샤르 · 최후의 편지 전달", "영구 패시브 포인트 +2"),
        ("act2_lightning_res", "데샤르 첨탑 · 가루칸의 자매들 석상", "영구 번개 저항 +10%"),
    ],
    3: [
        ("act3_venom_draught", "독의 지하실 · 독의 대가 (세르비)", "영구 기절/상태이상/마나재생 선택"),
        ("act3_passive_silver", "정글 유적 · 마이티 실버피스트 처치", "영구 패시브 포인트 +2"),
        ("act3_spirit_azk", "아작 습지 · 이그나그두크 처치", "영구 정신력 +30"),
        ("act3_fire_res", "녹아내린 금고 · 블랙조 처치", "영구 화염 저항 +10%"),
        ("act3_passive_heart", "아고라트 · 희생의 심장 제단", "영구 패시브 포인트 +2"),
    ],
}


_REWARD_AUTO_META: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "act1_cold_res": (("클리어펠",), ("베이라", "부패한 무리")),
    "act1_passive_crowbell": (("사냥터",), ("까마귀 종", "크로우벨")),
    "act1_spirit_king": (("프레이쏜", "프레이손"), ("안개 속의 왕", "불길한 제단")),
    "act1_passive_lute": (("오검 농지",), ("우나의 류트",)),
    "act1_life_candle": (("오검 저택",), ("양초의 대가", "캔들마스")),
    "act2_ascendancy1": (("배반자의 통로", "세케마의 시련"), ("세케마의 시련", "발발라", "바리아")),
    "act2_passive_kabala": (("케스",), ("카발라", "잃어버린 도시")),
    "act2_ancient_vows": (("거신의 계곡", "거인의 계곡"), ("고대의 맹세", "고대의 변이", "유물")),
    "act2_passive_letter": (("데샤르",), ("전통적인 통행료", "최후의 편지")),
    "act2_lightning_res": (("애도의 첨탑", "데샤르 첨탑"), ("가루칸", "갈라진 자매")),
    "act3_venom_draught": (("독의 지하실",), ("독의 대가", "세르비")),
    "act3_passive_silver": (("정글 유적",), ("실버피스트",)),
    "act3_spirit_azk": (("아작 습지",), ("이그나그두크",)),
    "act3_fire_res": (("녹아내린 금고",), ("블랙조",)),
    "act3_passive_heart": (("아고라트",), ("희생의 심장",)),
}


def compute_act_permanent_reward_statuses(
    act: int,
    current_act: int = 1,
    current_zone: str = "",
    visited_zones: Optional[Iterable[str]] = None,
    active_quests: Optional[Sequence[Dict[str, str]]] = None,
    completed_rewards: Optional[Iterable[str]] = None,
    disappeared_quest_texts: Optional[Iterable[str]] = None,
) -> List[Tuple[str, str, str, str]]:
    """현재 액트·방문 구역·활성 퀘스트 변화를 바탕으로 영구 보상 완료 여부를 자동 판정합니다."""
    act_num = int(act) if int(act or 1) in _ACT_PERMANENT_REWARDS else 1
    items = _ACT_PERMANENT_REWARDS[act_num]
    done_manual = {str(x) for x in (completed_rewards or []) if str(x).strip()}
    visited_l = {str(z).strip().lower() for z in (visited_zones or []) if str(z).strip()}
    cur_z = (current_zone or "").strip().lower()
    active_blob = " ".join(
        f"{q.get('title', '')} {q.get('objective', '')}"
        for q in (active_quests or [])
        if isinstance(q, dict)
    ).lower()
    gone_blob = " ".join(str(x) for x in (disappeared_quest_texts or [])).lower()

    results: List[Tuple[str, str, str, str]] = []
    for rid, title, desc in items:
        z_kws, q_kws = _REWARD_AUTO_META.get(rid, ((), ()))
        in_cur_zone = bool(cur_z) and any(zk in cur_z or cur_z in zk for zk in z_kws)
        in_active_q = bool(active_blob) and any(qk in active_blob for qk in q_kws)
        was_visited = any(any(zk in vz or vz in zk for vz in visited_l) for zk in z_kws)
        disappeared = bool(gone_blob) and any(qk in gone_blob for qk in q_kws) and not in_active_q

        if rid in done_manual or int(current_act or 1) > act_num or disappeared:
            status = "done"
        elif in_cur_zone or in_active_q:
            status = "in_progress"
        elif was_visited:
            status = "done"
        else:
            status = "pending"
        results.append((rid, title, desc, status))
    return results


def build_quest_mini_flow_steps(
    title: str,
    objective: str = "",
    current_zone: str = "",
    route_advice: Any = None,
) -> List[Dict[str, str]]:
    """사전에 없는 퀘스트도 [현재 구역 이동 -> 목표 대상 처치/획득 -> 마을 보고 완료] 3단계 미니 플로우를 자동 생성합니다."""
    z_now = (current_zone or "").strip() or "현재 구역"
    obj = (objective or "").strip()
    t_clean = (title or "").strip() or "퀘스트 목표"
    next_exit = str(getattr(route_advice, "next_exit_zone", "") or "").strip() if route_advice is not None else ""
    g_target = str(getattr(route_advice, "goal_target", "") or "").strip() if route_advice is not None else ""

    step1_zone = next_exit or z_now
    step1_act = f"{next_exit} 입구로 이동" if next_exit else f"{z_now} 미탐색 안개 탐색"
    step2_zone = g_target or t_clean
    step2_act = obj if obj else f"{t_clean} 처치 · 획득"
    return [
        {"id": "s1", "zone": step1_zone, "action": step1_act, "tag": ""},
        {"id": "s2", "zone": step2_zone, "action": step2_act, "tag": "핵심"},
        {"id": "s3", "zone": "마을", "action": "NPC 보고 · 퀘스트 완료", "tag": "완료"},
    ]


def lookup_quest_guide(
    title: str,
    objective: str = "",
    zone_name: str = "",
    route_advice: Any = None,
) -> Dict[str, Any]:
    """퀘스트 제목·목표·현재 구역명으로 POE2 액트 1~3 한국어 공략 가이드를 조회합니다."""
    raw_title = (title or "").strip()
    raw_obj = (objective or "").strip()
    raw_zone = (zone_name or "").strip()
    haystack = f"{raw_title} {raw_obj}".lower()

    matched_entry: Optional[Dict[str, Any]] = None
    for entry in _QUEST_GUIDE_DB:
        if any(k.lower() in haystack for k in entry["keys"]):
            matched_entry = entry
            break

    # 별칭 매칭 실패 시 OCR 오타 보정: difflib 유사도 >= 0.65로 공식 DB 퀘스트 제목과 가장 비슷한 항목 탐색
    if matched_entry is None and raw_title:
        best_ratio = 0.0
        best_e: Optional[Dict[str, Any]] = None
        rt_low = raw_title.lower()
        for entry in _QUEST_GUIDE_DB:
            for k in entry["keys"]:
                kl = k.lower()
                if len(kl) < 2:
                    continue
                ratio = difflib.SequenceMatcher(None, rt_low, kl).ratio()
                if ratio >= 0.65 and ratio > best_ratio:
                    best_ratio = ratio
                    best_e = entry
        matched_entry = best_e

    if matched_entry is not None:
        canonical = str(matched_entry["keys"][0])
        fsteps = [dict(fs) for fs in (matched_entry.get("flow_steps") or [])]
        if not fsteps:
            fsteps = build_quest_mini_flow_steps(canonical, raw_obj, raw_zone, route_advice)
        action_now = str(matched_entry.get("action_now") or "").strip()
        if not action_now and matched_entry.get("steps"):
            action_now = " → ".join(matched_entry["steps"][:2])
        return {
            "quest_key": str(matched_entry.get("quest_key") or canonical),
            "canonical_title": canonical,
            "title": canonical,
            "objective": raw_obj,
            "badge": matched_entry["badge"],
            "category": matched_entry["category"],
            "reward": matched_entry["reward"],
            "linked_quests": str(matched_entry.get("linked_quests") or ""),
            "action_now": action_now,
            "steps": list(matched_entry["steps"]),
            "flow_steps": fsteps,
            "act": matched_entry["act"],
        }

    # 사전에 없는 퀘스트: objective · zone_name · route_advice 기반으로 단계별 가이드 자동 생성
    steps: List[str] = []
    if raw_obj:
        steps.append(f"현재 목표: {raw_obj}")
    if route_advice is not None:
        next_exit = str(getattr(route_advice, "next_exit_zone", "") or "").strip()
        g_type = str(getattr(route_advice, "goal_type", "") or "").strip()
        g_target = str(getattr(route_advice, "goal_target", "") or "").strip()
        hint = str(getattr(route_advice, "layout_hint", "") or "").strip()
        if next_exit:
            steps.append(f"최단 이동 경로: '{next_exit}' 출구 방향으로 이동하세요.")
        elif g_target:
            steps.append(f"현재 구역 핵심 대상: [{g_type or '탐색'}] {g_target}")
        if hint:
            steps.append(f"지형 팁: {hint}")
    if not steps:
        steps.append(
            f"{raw_zone or '현재 구역'}에서 미니맵의 밝은 하늘색 안개 경계와 노란 퀘스트 마커를 따라 진행하세요."
        )
    elif raw_zone and raw_zone not in "\n".join(steps):
        steps.append(f"현재 위치({raw_zone})의 미탐색 안개 방향을 따라 퀘스트 지점을 찾으세요.")

    perm = str(getattr(route_advice, "permanent_reward", "") or "").strip() if route_advice is not None else ""
    q_slug = re.sub(r"[^가-힣a-zA-Z0-9]+", "_", raw_title or raw_zone or "custom").strip("_") or "custom"
    fallback_title = raw_title or (raw_zone or "현재 진행 퀘스트")
    return {
        "quest_key": q_slug,
        "canonical_title": fallback_title,
        "title": fallback_title,
        "objective": raw_obj,
        "badge": "영구 보상 필수!" if perm else "메인 필수",
        "category": "reward" if perm else "main",
        "reward": perm or "퀘스트 진행 보상",
        "linked_quests": "",
        "action_now": steps[0] if steps else f"{raw_zone or '현재 구역'} 탐색 진행",
        "steps": steps,
        "flow_steps": build_quest_mini_flow_steps(raw_title, raw_obj, raw_zone, route_advice),
        "act": 1,
    }


def compute_single_quest_flow_state(
    steps: Sequence[Dict[str, str]],
    current_zone: str = "",
    objective: str = "",
    completed_ids: Optional[Iterable[str]] = None,
    quest_key: str = "",
    visited_zones: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """개별 퀘스트 단계별 상태(done / current / next / upcoming)를 계산합니다."""
    done_set = {str(x) for x in (completed_ids or []) if str(x).strip()}
    visited_l = {str(z).strip().lower() for z in (visited_zones or []) if str(z).strip()}
    z_low = (current_zone or "").strip().lower()
    o_low = (objective or "").strip().lower()
    prefix = f"qstep:{quest_key}:" if quest_key else ""

    def _is_done(sid: str, zone_str: str = "") -> bool:
        if (sid in done_set) or (bool(prefix) and (prefix + sid) in done_set):
            return True
        zs = (zone_str or "").strip().lower()
        if zs and visited_l and zs != z_low and not (z_low and z_low in zs):
            if any(vz == zs or (len(vz) >= 2 and vz in zs) for vz in visited_l):
                return True
        return False

    # 현재 구역/목표와 가장 잘 일치하는 미완료 스텝 탐색
    best_idx: Optional[int] = None
    best_score = 0
    for idx, st in enumerate(steps):
        sid = str(st.get("id") or f"s{idx + 1}")
        if _is_done(sid, str(st.get("zone") or "")):
            continue
        zone_s = str(st.get("zone") or "").lower()
        act_s = str(st.get("action") or "").lower()
        score = 0
        if z_low and (z_low in zone_s or any(tok in z_low for tok in re.findall(r"[가-힣a-z0-9]{2,}", zone_s))):
            score += 3
        if o_low:
            for tok in re.findall(r"[가-힣a-z0-9]{2,}", f"{zone_s} {act_s}"):
                if tok in o_low:
                    score += 1
        if score > best_score:
            best_score = score
            best_idx = idx

    # 일치하는 스텝이 없으면 첫 미완료 스텝을 current로 지정
    if best_idx is None:
        for idx, st in enumerate(steps):
            sid = str(st.get("id") or f"s{idx + 1}")
            if not _is_done(sid, str(st.get("zone") or "")):
                best_idx = idx
                break

    # 다음 첫 미완료 스텝 (best_idx 이후)
    next_idx: Optional[int] = None
    if best_idx is not None:
        for idx in range(best_idx + 1, len(steps)):
            sid = str(steps[idx].get("id") or f"s{idx + 1}")
            if not _is_done(sid, str(steps[idx].get("zone") or "")):
                next_idx = idx
                break

    out: List[Dict[str, Any]] = []
    for idx, st in enumerate(steps):
        sid = str(st.get("id") or f"s{idx + 1}")
        if _is_done(sid, str(st.get("zone") or "")):
            status = "done"
        elif best_idx is not None and idx < best_idx:
            status = "done"
        elif idx == best_idx:
            status = "current"
        elif idx == next_idx:
            status = "next"
        else:
            status = "upcoming"
        out.append(
            {
                "id": sid,
                "full_key": f"{prefix}{sid}" if prefix else sid,
                "zone": str(st.get("zone") or ""),
                "action": str(st.get("action") or ""),
                "tag": str(st.get("tag") or ""),
                "status": status,
            }
        )
    return out


class _QuestMiniFlowWidget(QtWidgets.QWidget):
    """개별 퀘스트 카드 내부에 3~5단계 이동·처치·획득·보고 흐름을 그리는 QPainter 미니 플로우 위젯."""

    step_toggled = QtCore.Signal(str, bool)

    def __init__(
        self,
        quest_key: str,
        steps_state: Sequence[Dict[str, Any]],
        completed_steps: Optional[Iterable[str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.quest_key = str(quest_key or "quest")
        self.steps_state: List[Dict[str, Any]] = [dict(s) for s in steps_state]
        self._completed_steps: Set[str] = {str(x) for x in (completed_steps or []) if str(x).strip()}
        self._node_rects: Dict[str, QtCore.QRectF] = {}
        self._hovered_id: Optional[str] = None
        self.setMinimumHeight(124)
        self.setMaximumHeight(136)
        self.setMouseTracking(True)

    def step_full_key(self, idx: int) -> str:
        st = self.steps_state[idx]
        return str(st.get("full_key") or f"qstep:{self.quest_key}:{st['id']}")

    def toggle_step(self, step_id: str) -> None:
        st = next((s for s in self.steps_state if s["id"] == step_id or s.get("full_key") == step_id), None)
        if st is None:
            return
        full_key = str(st.get("full_key") or f"qstep:{self.quest_key}:{st['id']}")
        now_done = full_key not in self._completed_steps
        if now_done:
            self._completed_steps.add(full_key)
        else:
            self._completed_steps.discard(full_key)
        self.step_toggled.emit(full_key, now_done)
        self.update()

    def _compute_rects(self) -> Dict[str, QtCore.QRectF]:
        n = max(1, len(self.steps_state))
        w = max(380.0, float(self.width() or 560))
        h = max(118.0, float(self.height() or 124))
        pad_x, pad_y = 10.0, 10.0
        gap_x = 22.0
        box_w = max(84.0, (w - pad_x * 2.0 - gap_x * (n - 1)) / float(n))
        box_h = max(96.0, h - pad_y * 2.0)
        rects: Dict[str, QtCore.QRectF] = {}
        for idx, st in enumerate(self.steps_state):
            rx = pad_x + idx * (box_w + gap_x)
            rects[st["id"]] = QtCore.QRectF(rx, pad_y, box_w, box_h)
        return rects

    def _hit_test(self, pos: QtCore.QPointF) -> Optional[str]:
        for sid, r in self._node_rects.items():
            if r.contains(pos):
                return sid
        return None

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_id:
            self._hovered_id = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.update()
        if hit is not None:
            st = next((s for s in self.steps_state if s["id"] == hit), None)
            if st is not None:
                tag_part = f" [{st['tag']}]" if st.get("tag") else ""
                tip = f"{st['zone']}{tag_part}\n▶ {st['action']}\n(좌클릭으로 완료/미완료 토글)"
                QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit is not None:
                self.toggle_step(hit)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        painter.setPen(QtGui.QPen(QtGui.QColor("#1F3147"), 1.0))
        painter.setBrush(QtGui.QColor("#0B121D"))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 7, 7)

        if not self.steps_state:
            return
        self._node_rects = self._compute_rects()

        # 1) 단계 간 화살표
        for idx in range(len(self.steps_state) - 1):
            su = self.steps_state[idx]
            sv = self.steps_state[idx + 1]
            ru = self._node_rects.get(su["id"])
            rv = self._node_rects.get(sv["id"])
            if ru is None or rv is None:
                continue
            if su["status"] == "current" and sv["status"] == "next":
                pen = QtGui.QPen(QtGui.QColor("#38BDF8"), 2.8)
                acol = QtGui.QColor("#38BDF8")
            elif su["status"] == "done" and sv["status"] in ("done", "current", "next"):
                pen = QtGui.QPen(QtGui.QColor("#22C55E"), 2.0)
                acol = QtGui.QColor("#22C55E")
            else:
                pen = QtGui.QPen(QtGui.QColor("#334155"), 1.5)
                acol = QtGui.QColor("#475569")
            painter.setPen(pen)
            p1 = QtCore.QPointF(ru.right() + 2.0, ru.center().y())
            p2 = QtCore.QPointF(rv.left() - 2.0, rv.center().y())
            painter.drawLine(p1, p2)
            tri = QtGui.QPolygonF(
                [
                    p2,
                    QtCore.QPointF(p2.x() - 7.0, p2.y() - 4.5),
                    QtCore.QPointF(p2.x() - 7.0, p2.y() + 4.5),
                ]
            )
            painter.setBrush(acol)
            painter.drawPolygon(tri)

        # 2) 단계 노드 박스 (상단: 구역명 / 하단: 행동)
        for st in self.steps_state:
            r = self._node_rects.get(st["id"])
            if r is None:
                continue
            status = st["status"]
            is_hov = st["id"] == self._hovered_id
            if status == "current":
                bg = QtGui.QColor("#26200D")
                border = QtGui.QColor("#FACC15")
                bw = 2.4
                icon = "📍"
                z_col = QtGui.QColor("#FEF08A")
            elif status == "next":
                bg = QtGui.QColor("#0E2538")
                border = QtGui.QColor("#38BDF8")
                bw = 2.4
                icon = "▶"
                z_col = QtGui.QColor("#BAE6FD")
            elif status == "done":
                bg = QtGui.QColor("#0F291E")
                border = QtGui.QColor("#22C55E")
                bw = 1.8
                icon = "✅"
                z_col = QtGui.QColor("#86EFAC")
            else:
                bg = QtGui.QColor("#111927")
                border = QtGui.QColor("#334155")
                bw = 1.2
                icon = "○"
                z_col = QtGui.QColor("#CBD5E1")

            if is_hov:
                border = border.lighter(120)
                bw = max(bw, 2.2)

            painter.setPen(QtGui.QPen(border, bw))
            painter.setBrush(bg)
            painter.drawRoundedRect(r, 7, 7)

            # 상단: 상태 아이콘 + 구역명
            top_r = QtCore.QRectF(r.left() + 6, r.top() + 5, r.width() - 12, 22)
            f_zone = QtGui.QFont(self.font())
            f_zone.setPointSize(9)
            f_zone.setBold(True)
            painter.setFont(f_zone)
            painter.setPen(z_col)
            zone_label = f"{icon} {st['zone']}"
            fm_z = QtGui.QFontMetrics(f_zone)
            elided_z = fm_z.elidedText(zone_label, QtCore.Qt.TextElideMode.ElideRight, int(top_r.width()))
            painter.drawText(top_r, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, elided_z)

            # 하단: 구체적 행동 2줄
            act_r = QtCore.QRectF(r.left() + 6, r.top() + 27, r.width() - 12, r.height() - 32)
            f_act = QtGui.QFont(self.font())
            f_act.setPointSize(8)
            f_act.setBold(False)
            painter.setFont(f_act)
            tag_s = st.get("tag") or ""
            act_col = QtGui.QColor("#FDE68A") if "★" in tag_s else QtGui.QColor("#E2E8F0")
            painter.setPen(act_col)
            body_txt = f"{tag_s} · {st['action']}" if ("★" in tag_s and "★" not in st["action"]) else st["action"]
            painter.drawText(
                act_r,
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap,
                body_txt,
            )


_ACT_QUEST_FLOW_GRAPHS: Dict[int, Dict[str, Any]] = {
    1: {
        "title": "액트 1 · 오검의 그림자",
        "cols": 5,
        "rows": 2,
        "steps": [
            {
                "id": "a1_riverbank",
                "title": "강둑",
                "zone": "강둑",
                "keywords": ["강둑", "부풀어 오른 방앗간지기"],
                "col": 0,
                "row": 0,
                "reward": "",
                "next_action": "부풀어 오른 방앗간지기 처치 후 클리어펠 야영지 입장",
            },
            {
                "id": "a1_clearfell",
                "title": "클리어펠",
                "zone": "클리어펠",
                "keywords": ["클리어펠", "베이라"],
                "col": 1,
                "row": 0,
                "reward": "★ 냉저 +10%",
                "next_action": "베이라 처치(냉저+10% 영구 보상) 후 그렐우드로 이동",
            },
            {
                "id": "a1_grelwood",
                "title": "그렐우드",
                "zone": "그렐우드",
                "keywords": ["그렐우드", "진흙 굴"],
                "col": 2,
                "row": 0,
                "reward": "",
                "next_action": "나무에 묶인 남자 확인 후 붉은 골짜기 입장",
            },
            {
                "id": "a1_red_vale",
                "title": "붉은 골짜기",
                "zone": "붉은 골짜기",
                "keywords": ["붉은 골짜기", "룬", "녹의 왕"],
                "col": 3,
                "row": 0,
                "reward": "룬 3개",
                "next_action": "오벨리스크 룬 3개·녹의 왕 처치 후 그렐우드 우나에게 룬 봉인 해제",
            },
            {
                "id": "a1_grim_tangle",
                "title": "으스스한 덩굴",
                "zone": "으스스한 덩굴",
                "keywords": ["으스스한 덩굴", "묘지", "드레이븐", "라클란"],
                "col": 4,
                "row": 0,
                "reward": "",
                "next_action": "으스스한 덩굴·영원의 묘지 통과 후 사냥터 → 프레이쏜 진입",
            },
            {
                "id": "a1_freythorn",
                "title": "프레이쏜",
                "zone": "프레이쏜",
                "keywords": ["프레이쏜", "안개 속의 왕", "의식"],
                "col": 4,
                "row": 1,
                "reward": "★ 정신력 +30",
                "next_action": "의식 제단 3곳 정화 후 안개 속의 왕 처치(정신력 +30 영구 보상!)",
            },
            {
                "id": "a1_ogham_village",
                "title": "오검 농지·마을",
                "zone": "오검 마을",
                "keywords": ["오검 농지", "오검 마을", "사형집행관", "우나의 류트"],
                "col": 3,
                "row": 1,
                "reward": "★ 패시브 +2",
                "next_action": "오검 농지 우나의 류트(패시브+2) + 오검 마을 사형집행관 처치",
            },
            {
                "id": "a1_manor_ramparts",
                "title": "저택 성벽",
                "zone": "저택 성벽",
                "keywords": ["저택 성벽"],
                "col": 2,
                "row": 1,
                "reward": "",
                "next_action": "저택 성벽을 통과해 오검 저택으로 진입",
            },
            {
                "id": "a1_ogham_manor",
                "title": "오검 저택",
                "zone": "오검 저택",
                "keywords": ["오검 저택", "지오노르", "캔들마스"],
                "col": 1,
                "row": 1,
                "reward": "★ 생명력 +20 · 지오노르",
                "next_action": "캔들마스(생명력+20) + 지오노르 백작 처치 후 액트 2 이동",
            },
        ],
        "edges": [
            ("a1_riverbank", "a1_clearfell"),
            ("a1_clearfell", "a1_grelwood"),
            ("a1_grelwood", "a1_red_vale"),
            ("a1_red_vale", "a1_grim_tangle"),
            ("a1_grim_tangle", "a1_freythorn"),
            ("a1_freythorn", "a1_ogham_village"),
            ("a1_ogham_village", "a1_manor_ramparts"),
            ("a1_manor_ramparts", "a1_ogham_manor"),
        ],
    },
    2: {
        "title": "액트 2 · 바스티리 사막",
        "cols": 5,
        "rows": 2,
        "steps": [
            {
                "id": "a2_vastiri",
                "title": "바스티리 외곽",
                "zone": "바스티리 외곽",
                "keywords": ["바스티리 외곽", "라스브레이커"],
                "col": 0,
                "row": 0,
                "reward": "라스브레이커",
                "next_action": "라스브레이커 처치 후 아르듀라 카라반 입장",
            },
            {
                "id": "a2_caravan",
                "title": "아르듀라 카라반",
                "zone": "아르듀라 카라반",
                "keywords": ["아르듀라 카라반", "아르두라 카라반", "아살라", "세케마"],
                "col": 1,
                "row": 0,
                "reward": "사막 거점",
                "next_action": "아살라 대화 후 사막 지도로 배반자의 통로 이동",
            },
            {
                "id": "a2_traitors",
                "title": "배반자의 통로",
                "zone": "배반자의 통로",
                "keywords": ["배반자의 통로", "발발라", "전직"],
                "col": 2,
                "row": 0,
                "reward": "★ 발발라 · 1차 전직",
                "next_action": "봉인 해제 후 발발라 처치 → 세케마의 시련 1차 전직 해금!",
            },
            {
                "id": "a2_halani",
                "title": "할라니 관문",
                "zone": "할라니 관문",
                "keywords": ["할라니 관문", "자만라"],
                "col": 3,
                "row": 0,
                "reward": "",
                "next_action": "자만라 조우 후 카라반 복귀 → 케스로 이동",
            },
            {
                "id": "a2_keth",
                "title": "케스",
                "zone": "케스",
                "keywords": ["케스", "카발라", "잃어버린 도시", "매장된 신전"],
                "col": 4,
                "row": 0,
                "reward": "★ 패시브+2 · 유물1",
                "next_action": "카발라(패시브+2) + 카발라 클랜 유물 획득 후 뼈 구덩이 이동",
            },
            {
                "id": "a2_bone_pits",
                "title": "뼈 구덩이",
                "zone": "뼈 구덩이",
                "keywords": ["뼈 구덩이", "마스토돈", "태양 클랜"],
                "col": 4,
                "row": 1,
                "reward": "유물 2",
                "next_action": "태양 클랜 유물·뼈 구덩이 보스 처치 후 거신의 계곡으로 이동",
            },
            {
                "id": "a2_titans",
                "title": "거신의 계곡",
                "zone": "거신의 계곡",
                "keywords": ["거신의 계곡", "거인의 계곡", "고대의 맹세", "거신 석굴", "거인의 석굴"],
                "col": 3,
                "row": 1,
                "reward": "★ 마나 +15%",
                "next_action": "고대의 맹세 제단에 유물 2개 삽입(마나+15%) + 거신 석굴 클리어",
            },
            {
                "id": "a2_mawdun",
                "title": "모드룬 광산",
                "zone": "모드룬 광산",
                "keywords": ["모드룬", "루드자"],
                "col": 2,
                "row": 1,
                "reward": "",
                "next_action": "루드자 처치 후 리수 구출 → 데샤르로 이동",
            },
            {
                "id": "a2_deshar",
                "title": "데샤르·첨탑",
                "zone": "데샤르",
                "keywords": ["데샤르", "가루칸", "애도의 길", "데샤르의 첨탑"],
                "col": 1,
                "row": 1,
                "reward": "★ 번저 +10% · 패시브+2",
                "next_action": "가루칸의 자매들(번저+10%) + 최후의 편지(패시브+2) 완료 후 드레드노트",
            },
            {
                "id": "a2_dreadnought",
                "title": "드레드노트",
                "zone": "드레드노트",
                "keywords": ["드레드노트", "자만라"],
                "col": 0,
                "row": 1,
                "reward": "자만라 · Act2 클리어",
                "next_action": "드레드노트 선봉대 자만라 처치 후 액트 3 이동",
            },
        ],
        "edges": [
            ("a2_vastiri", "a2_caravan"),
            ("a2_caravan", "a2_traitors"),
            ("a2_traitors", "a2_halani"),
            ("a2_halani", "a2_keth"),
            ("a2_keth", "a2_bone_pits"),
            ("a2_bone_pits", "a2_titans"),
            ("a2_titans", "a2_mawdun"),
            ("a2_mawdun", "a2_deshar"),
            ("a2_deshar", "a2_dreadnought"),
        ],
    },
    3: {
        "title": "액트 3 · 바알의 유산",
        "cols": 4,
        "rows": 2,
        "steps": [
            {
                "id": "a3_ziggurat",
                "title": "모래늪지 → 지구라트",
                "zone": "지구라트 야영지",
                "keywords": ["모래늪지", "지구라트 야영지"],
                "col": 0,
                "row": 0,
                "reward": "액트3 거점",
                "next_action": "지구라트 야영지 도착 후 정글 유적으로 이동",
            },
            {
                "id": "a3_jungle",
                "title": "정글 유적",
                "zone": "정글 유적",
                "keywords": ["정글 유적", "은빛 주먹"],
                "col": 1,
                "row": 0,
                "reward": "★ 패시브 +2",
                "next_action": "은빛 주먹 처치(패시브+2) 후 독액 지하실 진입",
            },
            {
                "id": "a3_venom",
                "title": "독액 지하실",
                "zone": "독액 지하실",
                "keywords": ["독액 지하실", "독의 대가", "세르비"],
                "col": 2,
                "row": 0,
                "reward": "★ 독의 대가",
                "next_action": "독액 약병 회수 → 세르비에게 영구 물약 보상 선택 후 아자크 늪지",
            },
            {
                "id": "a3_azak",
                "title": "아자크 늪지",
                "zone": "아자크 늪지",
                "keywords": ["아자크 늪지", "이그나그덕"],
                "col": 3,
                "row": 0,
                "reward": "★ 정신력 +30",
                "next_action": "늪지 마녀 이그나그덕 처치(정신력 +30 영구 보상!)",
            },
            {
                "id": "a3_chimeral",
                "title": "키메라 습지",
                "zone": "키메라 습지",
                "keywords": ["키메라 습지", "혼돈의 시련", "자이퀴아틀"],
                "col": 3,
                "row": 1,
                "reward": "★ 혼돈의 시련",
                "next_action": "자이퀴아틀 처치 후 혼돈의 시련(2차 전직) 해금 → 마틀란 수로",
            },
            {
                "id": "a3_matlan",
                "title": "마틀란 수로·침수 도시",
                "zone": "침수된 도시",
                "keywords": ["마틀란 수로", "침수된 도시", "지콰니"],
                "col": 2,
                "row": 1,
                "reward": "★ 화저 +10%",
                "next_action": "수로 레버 조작 후 침수된 도시·지콰니 성소(화저+10%) 돌파",
            },
            {
                "id": "a3_aggorat",
                "title": "아고라트",
                "zone": "아고라트",
                "keywords": ["아고라트", "희생의 심장"],
                "col": 1,
                "row": 1,
                "reward": "★ 패시브 +2",
                "next_action": "아고라트 제단에 희생의 심장 바치기(패시브+2) 후 검은 방 진입",
            },
            {
                "id": "a3_black_chambers",
                "title": "검은 방",
                "zone": "검은 방",
                "keywords": ["검은 방", "도리아니"],
                "col": 0,
                "row": 1,
                "reward": "도리아니 · Act3 클리어",
                "next_action": "도리아니 처치로 액트 3 클리어!",
            },
        ],
        "edges": [
            ("a3_ziggurat", "a3_jungle"),
            ("a3_jungle", "a3_venom"),
            ("a3_venom", "a3_azak"),
            ("a3_azak", "a3_chimeral"),
            ("a3_chimeral", "a3_matlan"),
            ("a3_matlan", "a3_aggorat"),
            ("a3_aggorat", "a3_black_chambers"),
        ],
    },
}


def compute_quest_flow_state(
    act: int = 1,
    current_zone: str = "",
    active_quests: Optional[Sequence[Dict[str, str]]] = None,
    completed_step_ids: Optional[Iterable[str]] = None,
    visited_zones: Optional[Iterable[str]] = None,
    current_act: Optional[int] = None,
) -> Dict[str, Any]:
    """현재 액트·구역·방문 구역 기록·활성 퀘스트를 바탕으로 퀘스트 진행 플로우 그래프 상태를 자동 계산합니다."""
    act_num = int(act) if int(act or 1) in _ACT_QUEST_FLOW_GRAPHS else 1
    graph = _ACT_QUEST_FLOW_GRAPHS[act_num]
    raw_steps: List[Dict[str, Any]] = graph["steps"]
    edges: List[Tuple[str, str]] = list(graph["edges"])
    user_done: Set[str] = {str(x) for x in (completed_step_ids or []) if str(x).strip()}
    visited_norm: Set[str] = {str(z).strip().lower() for z in (visited_zones or []) if str(z).strip()}

    zone_clean = (current_zone or "").strip().lower()
    quest_blob = " ".join(
        f"{q.get('title', '')} {q.get('objective', '')}"
        for q in (active_quests or [])
        if isinstance(q, dict)
    ).lower()

    # 1) 현재 단계(current_step_id) 매칭: 구역명 우선 -> 활성 퀘스트 키워드 보조
    current_idx: Optional[int] = None
    if zone_clean:
        best_len = 0
        for idx, st in enumerate(raw_steps):
            for kw in [st["zone"], st["title"]] + list(st.get("keywords") or []):
                kw_l = str(kw).strip().lower()
                if kw_l and (kw_l in zone_clean or zone_clean in kw_l) and len(kw_l) > best_len:
                    best_len = len(kw_l)
                    current_idx = idx
    if current_idx is None and quest_blob:
        for idx, st in enumerate(raw_steps):
            for kw in [st["zone"], st["title"]] + list(st.get("keywords") or []):
                kw_l = str(kw).strip().lower()
                if kw_l and kw_l in quest_blob:
                    current_idx = idx
                    break
            if current_idx is not None:
                break

    current_step_id: Optional[str] = raw_steps[current_idx]["id"] if current_idx is not None else None

    # 2) 완료 집합: 이전 액트 전체 + 선행 메인 단계 + 방문 기록(visited_zones, 현재 구역 제외) 자동 완료
    done_ids: Set[str] = set(user_done)
    if current_act is not None and int(current_act) > act_num:
        for st in raw_steps:
            done_ids.add(st["id"])
    if current_idx is not None:
        for idx in range(current_idx):
            done_ids.add(raw_steps[idx]["id"])
    if visited_norm:
        for st in raw_steps:
            if st["id"] == current_step_id:
                continue
            step_kws = [st["zone"], st["title"]] + list(st.get("keywords") or [])
            for kw in step_kws:
                kw_l = str(kw).strip().lower()
                if len(kw_l) >= 2 and any(kw_l in vz or vz in kw_l for vz in visited_norm):
                    done_ids.add(st["id"])
                    break

    # 3) 다음 단계(next_step_id): 현재 단계에서 연결된 첫 미완료 단계 -> 없으면 액트 내 첫 미완료 단계
    adj: Dict[str, List[str]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)

    next_step_id: Optional[str] = None
    if current_step_id is not None:
        visited: Set[str] = {current_step_id}
        q_bfs: deque[str] = deque([current_step_id])
        while q_bfs:
            cur = q_bfs.popleft()
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    if nxt not in done_ids and nxt != current_step_id:
                        next_step_id = nxt
                        break
                    q_bfs.append(nxt)
            if next_step_id is not None:
                break
    if next_step_id is None:
        for st in raw_steps:
            sid = st["id"]
            if sid not in done_ids and sid != current_step_id:
                next_step_id = sid
                break

    steps_out: List[Dict[str, Any]] = []
    current_step: Optional[Dict[str, Any]] = None
    next_step: Optional[Dict[str, Any]] = None
    for st in raw_steps:
        sid = st["id"]
        if sid == current_step_id:
            status = "current"
        elif sid in done_ids:
            status = "done"
        elif sid == next_step_id:
            status = "next"
        else:
            status = "upcoming"
        item = dict(st)
        item["status"] = status
        steps_out.append(item)
        if status == "current":
            current_step = item
        elif status == "next":
            next_step = item

    if next_step is not None:
        next_summary = f"🎯 바로 다음 할 일: {next_step['title']} — {next_step['next_action']}"
    elif current_step is not None:
        next_summary = f"🎯 바로 다음 할 일: {current_step['title']} — {current_step['next_action']}"
    else:
        next_summary = f"🎯 바로 다음 할 일: 액트 {act_num} 모든 주요 단계 완료!"

    return {
        "act": act_num,
        "title": graph["title"],
        "cols": graph["cols"],
        "rows": graph["rows"],
        "steps": steps_out,
        "edges": edges,
        "current_step": current_step,
        "next_step": next_step,
        "next_action_summary": next_summary,
    }


class _ActQuestFlowGraphWidget(QtWidgets.QWidget):
    """액트 1~3 퀘스트 진행 경로를 노드와 화살표로 시각화하는 커스텀 QPainter 그래프 위젯."""

    step_toggled = QtCore.Signal(str, bool)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(230)
        self.setMouseTracking(True)
        self._flow_state: Dict[str, Any] = compute_quest_flow_state(act=1)
        self._completed_steps: Set[str] = set()
        self._node_rects: Dict[str, QtCore.QRectF] = {}
        self._hovered_step_id: Optional[str] = None

    def set_flow_state(
        self,
        flow_state: Dict[str, Any],
        completed_steps: Optional[Iterable[str]] = None,
    ) -> None:
        self._flow_state = dict(flow_state or compute_quest_flow_state(act=1))
        if completed_steps is not None:
            self._completed_steps = {str(x) for x in completed_steps if str(x).strip()}
        self.update()

    def toggle_step(self, step_id: str) -> None:
        sid = str(step_id or "").strip()
        if not sid:
            return
        if sid in self._completed_steps:
            self._completed_steps.remove(sid)
            checked = False
        else:
            self._completed_steps.add(sid)
            checked = True
        self.step_toggled.emit(sid, checked)
        self.update()

    def _compute_node_rects(self) -> Dict[str, QtCore.QRectF]:
        cols = max(1, int(self._flow_state.get("cols", 5) or 5))
        rows = max(1, int(self._flow_state.get("rows", 2) or 2))
        w = max(360.0, float(self.width() or 760))
        h = max(210.0, float(self.height() or 230))
        pad_x, pad_y = 16.0, 16.0
        gap_x, gap_y = 22.0, 32.0
        box_w = max(92.0, (w - pad_x * 2.0 - gap_x * (cols - 1)) / float(cols))
        box_h = max(72.0, (h - pad_y * 2.0 - gap_y * (rows - 1)) / float(rows))
        rects: Dict[str, QtCore.QRectF] = {}
        for st in self._flow_state.get("steps", []):
            c = int(st.get("col", 0))
            r = int(st.get("row", 0))
            rx = pad_x + c * (box_w + gap_x)
            ry = pad_y + r * (box_h + gap_y)
            rects[st["id"]] = QtCore.QRectF(rx, ry, box_w, box_h)
        return rects

    def _hit_test(self, pos: QtCore.QPointF) -> Optional[str]:
        for sid, r in self._node_rects.items():
            if r.contains(pos):
                return sid
        return None

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_step_id:
            self._hovered_step_id = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.update()
        if hit is not None:
            st = next((s for s in self._flow_state.get("steps", []) if s["id"] == hit), None)
            if st is not None:
                reward_part = f"\n보상: {st['reward']}" if st.get("reward") else ""
                tip = f"{st['title']} ({st['zone']}){reward_part}\n▶ {st['next_action']}\n(좌클릭으로 완료/미완료 토글)"
                QtWidgets.QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit is not None:
                self.toggle_step(hit)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        painter.setPen(QtGui.QPen(QtGui.QColor("#24364C"), 1.2))
        painter.setBrush(QtGui.QColor("#0B121D"))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 8, 8)

        steps = self._flow_state.get("steps", [])
        if not steps:
            return
        step_by_id = {s["id"]: s for s in steps}
        self._node_rects = self._compute_node_rects()

        # 1) 연결 화살표 렌더링
        for u, v in self._flow_state.get("edges", []):
            ru = self._node_rects.get(u)
            rv = self._node_rects.get(v)
            if ru is None or rv is None:
                continue
            su = step_by_id.get(u, {}).get("status", "upcoming")
            sv = step_by_id.get(v, {}).get("status", "upcoming")

            if su == "current" and sv == "next":
                pen = QtGui.QPen(QtGui.QColor("#38BDF8"), 3.0)
                arrow_col = QtGui.QColor("#38BDF8")
            elif su == "done" and sv in ("done", "current", "next"):
                pen = QtGui.QPen(QtGui.QColor("#22C55E"), 2.2)
                arrow_col = QtGui.QColor("#22C55E")
            else:
                pen = QtGui.QPen(QtGui.QColor("#334155"), 1.6)
                arrow_col = QtGui.QColor("#475569")

            # 출발/도착 앵커 결정 (같은 행 좌->우, 우->좌, 다른 행 상->하)
            if abs(ru.center().y() - rv.center().y()) < 8.0:
                if ru.center().x() < rv.center().x():
                    p1 = QtCore.QPointF(ru.right(), ru.center().y())
                    p2 = QtCore.QPointF(rv.left(), rv.center().y())
                else:
                    p1 = QtCore.QPointF(ru.left(), ru.center().y())
                    p2 = QtCore.QPointF(rv.right(), rv.center().y())
            else:
                p1 = QtCore.QPointF(ru.center().x(), ru.bottom())
                p2 = QtCore.QPointF(rv.center().x(), rv.top())

            painter.setPen(pen)
            painter.drawLine(p1, p2)

            # 화살촉 삼각형
            angle = math.atan2(p2.y() - p1.y(), p2.x() - p1.x())
            sz = 7.5 if (su == "current" and sv == "next") else 6.0
            a1 = QtCore.QPointF(p2.x() - sz * math.cos(angle - 0.5), p2.y() - sz * math.sin(angle - 0.5))
            a2 = QtCore.QPointF(p2.x() - sz * math.cos(angle + 0.5), p2.y() - sz * math.sin(angle + 0.5))
            painter.setBrush(arrow_col)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawPolygon(QtGui.QPolygonF([p2, a1, a2]))

        # 2) 노드 박스 렌더링
        font_badge = QtGui.QFont("Malgun Gothic", 7, QtGui.QFont.Weight.Bold)
        font_title = QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold)
        font_reward = QtGui.QFont("Malgun Gothic", 7, QtGui.QFont.Weight.Bold)

        for st in steps:
            sid = st["id"]
            nr = self._node_rects.get(sid)
            if nr is None:
                continue
            status = st.get("status", "upcoming")
            hovered = sid == self._hovered_step_id

            if status == "current":
                bg = QtGui.QColor("#2A220F")
                border = QtGui.QColor("#FBBF24")
                bw = 2.8
                badge_txt = "📍 현재"
                badge_col = QtGui.QColor("#FDE68A")
            elif status == "next":
                bg = QtGui.QColor("#0E293D")
                border = QtGui.QColor("#38BDF8")
                bw = 2.4
                badge_txt = "▶ 다음"
                badge_col = QtGui.QColor("#7DD3FC")
            elif status == "done":
                bg = QtGui.QColor("#0B241A")
                border = QtGui.QColor("#16A34A")
                bw = 1.8
                badge_txt = "✅ 완료"
                badge_col = QtGui.QColor("#86EFAC")
            else:
                bg = QtGui.QColor("#111927")
                border = QtGui.QColor("#334155")
                bw = 1.3
                badge_txt = ""
                badge_col = QtGui.QColor("#94A3B8")

            if hovered:
                border = border.lighter(125)
                bw += 0.6

            if status == "current":
                painter.setPen(QtGui.QPen(QtGui.QColor(251, 191, 36, 75), 5.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(nr.adjusted(-1, -1, 1, 1), 9, 9)

            painter.setPen(QtGui.QPen(border, bw))
            painter.setBrush(bg)
            painter.drawRoundedRect(nr, 8, 8)

            # 상태 배지 (상단)
            if badge_txt:
                painter.setFont(font_badge)
                painter.setPen(badge_col)
                painter.drawText(
                    QtCore.QRectF(nr.left() + 6, nr.top() + 4, nr.width() - 12, 15),
                    QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    badge_txt,
                )

            # 단계 제목 (중앙)
            painter.setFont(font_title)
            painter.setPen(QtGui.QColor("#F8FAFC") if status != "upcoming" else QtGui.QColor("#CBD5E1"))
            title_y = nr.top() + (20.0 if badge_txt else 14.0)
            painter.drawText(
                QtCore.QRectF(nr.left() + 6, title_y, nr.width() - 12, 26),
                QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap,
                str(st.get("title", "")),
            )

            # 영구 보상/보스 라벨 (하단)
            reward = str(st.get("reward", "") or "").strip()
            if reward:
                painter.setFont(font_reward)
                painter.setPen(QtGui.QColor("#FCD34D") if "★" in reward else QtGui.QColor("#94A3B8"))
                painter.drawText(
                    QtCore.QRectF(nr.left() + 5, nr.bottom() - 19, nr.width() - 10, 16),
                    QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    reward,
                )


class InAppQuestGuideWidget(QtWidgets.QWidget):
    """📜 퀘스트 가이드 탭: 액트 진행 플로우 그래프 + 내 활성 퀘스트 공략 카드 + 영구 보상 체크리스트."""

    def __init__(
        self,
        completed_rewards: Optional[Iterable[str]] = None,
        on_refresh_requested: Optional[Callable[[], None]] = None,
        on_reward_toggled: Optional[Callable[[str, bool], None]] = None,
        completed_steps: Optional[Iterable[str]] = None,
        on_step_toggled: Optional[Callable[[str, bool], None]] = None,
        visited_zones: Optional[Iterable[str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._completed_rewards: Set[str] = {str(x) for x in (completed_rewards or []) if str(x).strip()}
        self._completed_steps: Set[str] = {str(x) for x in (completed_steps or []) if str(x).strip()}
        self._visited_zones: Set[str] = {str(z).strip() for z in (visited_zones or []) if str(z).strip()}
        self._seen_quest_texts: Set[str] = set()
        self._disappeared_quest_texts: Set[str] = set()
        self._on_refresh_requested = on_refresh_requested
        self._on_reward_toggled = on_reward_toggled
        self._on_step_toggled = on_step_toggled
        self._active_quests: List[Dict[str, str]] = []
        self._current_zone: str = ""
        self._current_act: int = 1
        self._view_act: int = 1
        self._manual_act_override: bool = False
        self._route_advice: Any = None
        self.quest_cards: List[QtWidgets.QFrame] = []
        self.quest_mini_flows: List[_QuestMiniFlowWidget] = []
        self.reward_checkboxes: Dict[str, QtWidgets.QCheckBox] = {}
        self.reward_status_rows: Dict[str, Tuple[str, QtWidgets.QLabel]] = {}
        self.act_flow_buttons: Dict[int, QtWidgets.QPushButton] = {}

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        # ── 상단 헤더 카드 ──
        hdr_card = QtWidgets.QFrame()
        hdr_card.setStyleSheet(
            "QFrame { background-color: #101926; border: 1px solid #2A3F5B; border-radius: 10px; }"
        )
        h_lay = QtWidgets.QHBoxLayout(hdr_card)
        h_lay.setContentsMargins(14, 12, 14, 12)
        h_lay.setSpacing(12)

        hdr_txt = QtWidgets.QVBoxLayout()
        hdr_txt.setSpacing(4)
        self.lbl_zone_header = QtWidgets.QLabel("📜 액트 1 · 구역 대기 중")
        self.lbl_zone_header.setStyleSheet("color: #FDE68A; font-size: 15px; font-weight: bold; border: none;")
        hdr_txt.addWidget(self.lbl_zone_header)

        self.lbl_route_summary = QtWidgets.QLabel("게임을 활성화하면 우측 퀘스트 목록을 자동으로 읽어와 공략을 표시합니다.")
        self.lbl_route_summary.setWordWrap(True)
        self.lbl_route_summary.setStyleSheet("color: #93C5FD; font-size: 12px; border: none;")
        hdr_txt.addWidget(self.lbl_route_summary)
        h_lay.addLayout(hdr_txt, 1)

        self.btn_refresh_quests = QtWidgets.QPushButton("🔄 내 퀘스트 다시 읽기")
        self.btn_refresh_quests.setFixedHeight(36)
        self.btn_refresh_quests.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_quests.setStyleSheet(
            "QPushButton { background-color: #1B3049; color: #E0F2FE; border: 1px solid #38BDF8; "
            "border-radius: 7px; padding: 0 14px; font-weight: bold; font-size: 12px; } "
            "QPushButton:hover { background-color: #244061; }"
        )
        self.btn_refresh_quests.clicked.connect(self._handle_refresh_clicked)
        h_lay.addWidget(self.btn_refresh_quests, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(hdr_card)

        # ── 시각적 액트 진행 플로우 카드 (바로 다음 할 일 배너 + 액트 전환 버튼 + QPainter 그래프) ──
        flow_card = QtWidgets.QFrame()
        flow_card.setStyleSheet(
            "QFrame { background-color: #0E1724; border: 1px solid #263A54; border-radius: 10px; }"
        )
        f_lay = QtWidgets.QVBoxLayout(flow_card)
        f_lay.setContentsMargins(14, 12, 14, 12)
        f_lay.setSpacing(8)

        f_top = QtWidgets.QHBoxLayout()
        f_top.setSpacing(6)
        self.lbl_flow_title = QtWidgets.QLabel("🗺️ 액트 1 진행 플로우 (자동 진행 감지)")
        self.lbl_flow_title.setStyleSheet("color: #E2E8F0; font-size: 13px; font-weight: bold; border: none;")
        f_top.addWidget(self.lbl_flow_title, 1)

        for act_i in (1, 2, 3):
            b_act = QtWidgets.QPushButton(f"Act {act_i}")
            b_act.setFixedHeight(26)
            b_act.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            b_act.clicked.connect(lambda _=False, a=act_i: self._select_flow_act(a))
            f_top.addWidget(b_act)
            self.act_flow_buttons[act_i] = b_act
        f_lay.addLayout(f_top)

        self.lbl_next_step_banner = QtWidgets.QLabel("📍 현재: 대기 중  ──▶  🎯 바로 다음: 강둑")
        self.lbl_next_step_banner.setWordWrap(True)
        self.lbl_next_step_banner.setStyleSheet(
            "QLabel { background-color: #0E2538; color: #FDE68A; border: 1px solid #38BDF8; "
            "border-radius: 7px; padding: 8px 12px; font-size: 12px; font-weight: bold; }"
        )
        f_lay.addWidget(self.lbl_next_step_banner)

        self.flow_graph = _ActQuestFlowGraphWidget(self)
        self.flow_graph.step_toggled.connect(self._handle_flow_step_toggled)
        f_lay.addWidget(self.flow_graph)
        outer.addWidget(flow_card)

        # ── 섹션 1: 📌 지금 내 활성 퀘스트 가이드 ──
        lbl_sec1 = QtWidgets.QLabel("📌 지금 내 활성 퀘스트 가이드")
        lbl_sec1.setStyleSheet("color: #E2E8F0; font-size: 14px; font-weight: bold; padding-top: 2px;")
        outer.addWidget(lbl_sec1)

        self._cards_box = QtWidgets.QVBoxLayout()
        self._cards_box.setSpacing(10)
        outer.addLayout(self._cards_box)

        # ── 섹션 2: ⭐ 현재 액트 영구 보상 체크리스트 ──
        self.lbl_reward_header = QtWidgets.QLabel("⭐ 액트 1 영구 보상 체크리스트")
        self.lbl_reward_header.setStyleSheet("color: #A7F3D0; font-size: 14px; font-weight: bold; padding-top: 6px;")
        outer.addWidget(self.lbl_reward_header)

        self._reward_card = QtWidgets.QFrame()
        self._reward_card.setStyleSheet(
            "QFrame { background-color: #0E1722; border: 1px solid #24364C; border-radius: 10px; }"
        )
        self._reward_box = QtWidgets.QVBoxLayout(self._reward_card)
        self._reward_box.setContentsMargins(14, 12, 14, 12)
        self._reward_box.setSpacing(8)
        outer.addWidget(self._reward_card)

        outer.addStretch(1)
        self.update_state(active_quests=[], current_zone="", current_act=1, route_advice=None)

    def _handle_refresh_clicked(self) -> None:
        if callable(self._on_refresh_requested):
            self._on_refresh_requested()

    def _select_flow_act(self, act_num: int) -> None:
        if act_num in (1, 2, 3):
            self._view_act = act_num
            self._manual_act_override = True
            self._refresh_flow_graph()

    def _handle_flow_step_toggled(self, step_id: str, checked: bool) -> None:
        if checked:
            self._completed_steps.add(step_id)
        else:
            self._completed_steps.discard(step_id)
        if callable(self._on_step_toggled):
            self._on_step_toggled(step_id, checked)
        self._refresh_flow_graph()
        self._rebuild_quest_cards()

    def _refresh_flow_graph(self) -> None:
        act_use = self._view_act if self._view_act in (1, 2, 3) else self._current_act
        zone_arg = self._current_zone if act_use == self._current_act else ""
        quests_arg = self._active_quests if act_use == self._current_act else []
        state = compute_quest_flow_state(
            act=act_use,
            current_zone=zone_arg,
            active_quests=quests_arg,
            completed_step_ids=self._completed_steps,
            visited_zones=self._visited_zones,
            current_act=self._current_act,
        )
        self.flow_graph.set_flow_state(state, completed_steps=self._completed_steps)
        self.lbl_flow_title.setText(f"🗺️ {state['title']} 진행 플로우 (자동 진행 감지)")

        cur_st = state.get("current_step")
        nxt_st = state.get("next_step")
        cur_name = cur_st["title"] if cur_st else (self._current_zone or f"Act {act_use} 시작")
        if nxt_st is not None:
            self.lbl_next_step_banner.setText(
                f"📍 현재: {cur_name}  ──▶  🎯 바로 다음: {nxt_st['title']} — {nxt_st['next_action']}"
            )
        else:
            self.lbl_next_step_banner.setText(f"📍 현재: {cur_name}  ──▶  {state['next_action_summary']}")

        for act_i, btn in self.act_flow_buttons.items():
            if act_i == act_use:
                btn.setStyleSheet(
                    "QPushButton { background-color: #1B3A57; color: #FDE68A; border: 1px solid #38BDF8; "
                    "border-radius: 5px; padding: 0 10px; font-weight: bold; font-size: 11px; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background-color: #131E2E; color: #94A3B8; border: 1px solid #2A3B52; "
                    "border-radius: 5px; padding: 0 10px; font-size: 11px; }"
                )

    @staticmethod
    def _clear_layout(lay: QtWidgets.QLayout) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                InAppQuestGuideWidget._clear_layout(item.layout())

    def update_state(
        self,
        active_quests: Optional[Sequence[Dict[str, str]]] = None,
        current_zone: str = "",
        current_act: int = 1,
        route_advice: Any = None,
        completed_rewards: Optional[Iterable[str]] = None,
        completed_steps: Optional[Iterable[str]] = None,
        visited_zones: Optional[Iterable[str]] = None,
    ) -> None:
        """활성 퀘스트 목록·현재 구역·방문 기록·액트·경로 조언을 반영해 자동 완료 상태로 갱신합니다."""
        new_quests = [dict(q) for q in (active_quests or []) if isinstance(q, dict)]
        cur_q_texts = {
            f"{q.get('title', '')} {q.get('objective', '')}".strip()
            for q in new_quests
            if f"{q.get('title', '')} {q.get('objective', '')}".strip()
        }
        if cur_q_texts:
            for prev_t in self._seen_quest_texts:
                if prev_t not in cur_q_texts:
                    self._disappeared_quest_texts.add(prev_t)
            self._seen_quest_texts.update(cur_q_texts)
        self._active_quests = new_quests
        self._current_zone = (current_zone or "").strip()
        if visited_zones is not None:
            self._visited_zones = {str(z).strip() for z in visited_zones if str(z).strip()}
        if self._current_zone:
            self._visited_zones.add(self._current_zone)
        try:
            act_num = int(current_act or 1)
        except Exception:
            act_num = 1
        new_act = act_num if act_num in (1, 2, 3) else 1
        if new_act != self._current_act or not self._manual_act_override:
            self._view_act = new_act
            self._manual_act_override = False
        self._current_act = new_act
        self._route_advice = route_advice
        if completed_rewards is not None:
            self._completed_rewards = {str(x) for x in completed_rewards if str(x).strip()}
        if completed_steps is not None:
            self._completed_steps = {str(x) for x in completed_steps if str(x).strip()}

        zone_disp = self._current_zone or "구역 대기 중"
        self.lbl_zone_header.setText(f"📜 액트 {self._current_act} · {zone_disp}")

        if route_advice is not None:
            b_title = str(getattr(route_advice, "banner_title", "") or "").strip()
            b_detail = str(getattr(route_advice, "banner_detail", "") or "").strip()
            summary = "  —  ".join(p for p in (b_title, b_detail) if p)
            self.lbl_route_summary.setText(summary or f"현재 구역({zone_disp}) 탐색 중")
        else:
            self.lbl_route_summary.setText(
                f"현재 구역({zone_disp}) · 게임을 활성화하면 우측 퀘스트 목록을 자동으로 읽어옵니다."
            )

        self._refresh_flow_graph()
        self._rebuild_quest_cards()
        self._rebuild_reward_checklist()

    def _rebuild_quest_cards(self) -> None:
        self._clear_layout(self._cards_box)
        self.quest_cards.clear()
        self.quest_mini_flows.clear()

        if not self._active_quests:
            empty_card = QtWidgets.QFrame()
            empty_card.setStyleSheet(
                "QFrame { background-color: #101826; border: 1px dashed #334A66; border-radius: 9px; }"
            )
            e_lay = QtWidgets.QVBoxLayout(empty_card)
            e_lay.setContentsMargins(14, 12, 14, 12)
            e_lay.setSpacing(6)
            guide = lookup_quest_guide(self._current_zone, "", self._current_zone, self._route_advice)
            lbl_t = QtWidgets.QLabel(f"🗺️ 현재 구역 기본 가이드 · {self._current_zone or 'POE2 접속 대기'}")
            lbl_t.setStyleSheet("color: #FDE68A; font-size: 13px; font-weight: bold; border: none;")
            e_lay.addWidget(lbl_t)
            for st in guide["steps"]:
                lbl_s = QtWidgets.QLabel(f"• {st}")
                lbl_s.setWordWrap(True)
                lbl_s.setStyleSheet("color: #CBD5E1; font-size: 12px; border: none;")
                e_lay.addWidget(lbl_s)
            lbl_hint = QtWidgets.QLabel("💡 게임을 활성화하면 우측 퀘스트 목록을 자동으로 읽어와 맞춤 공략 카드를 표시합니다.")
            lbl_hint.setWordWrap(True)
            lbl_hint.setStyleSheet("color: #7DD3FC; font-size: 11px; border: none;")
            e_lay.addWidget(lbl_hint)
            self._cards_box.addWidget(empty_card)
            return

        badge_styles = {
            "main": ("background-color: #3A2A0A; color: #FCD34D; border: 1px solid #B45309;"),
            "reward": ("background-color: #0B3529; color: #34D399; border: 1px solid #059669;"),
            "optional": ("background-color: #1E293B; color: #94A3B8; border: 1px solid #475569;"),
        }

        for q in self._active_quests:
            q_title = str(q.get("title") or "").strip()
            q_obj = str(q.get("objective") or "").strip()
            guide = lookup_quest_guide(q_title, q_obj, self._current_zone, self._route_advice)

            card = QtWidgets.QFrame()
            border_col = "#059669" if guide["category"] == "reward" else ("#B45309" if guide["category"] == "main" else "#334155")
            card.setStyleSheet(
                f"QFrame {{ background-color: #101826; border: 1px solid {border_col}; border-radius: 9px; }}"
            )
            c_lay = QtWidgets.QVBoxLayout(card)
            c_lay.setContentsMargins(14, 12, 14, 12)
            c_lay.setSpacing(6)

            top_row = QtWidgets.QHBoxLayout()
            top_row.setSpacing(8)
            disp_title = str(guide.get("canonical_title") or guide.get("title") or q_title)
            lbl_title = QtWidgets.QLabel(disp_title)
            lbl_title.setStyleSheet("color: #F8FAFC; font-size: 14px; font-weight: bold; border: none;")
            top_row.addWidget(lbl_title)

            b_style = badge_styles.get(guide["category"], badge_styles["main"])
            lbl_badge = QtWidgets.QLabel(f"[{guide['badge']}]")
            lbl_badge.setStyleSheet(f"{b_style} border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: bold;")
            top_row.addWidget(lbl_badge)
            top_row.addStretch(1)
            c_lay.addLayout(top_row)

            linked_txt = str(guide.get("linked_quests") or "").strip()
            if linked_txt:
                lbl_link = QtWidgets.QLabel(linked_txt)
                lbl_link.setWordWrap(True)
                lbl_link.setStyleSheet(
                    "background-color: #1A1733; color: #C4B5FD; border: 1px solid #6D28D9; "
                    "border-radius: 6px; padding: 4px 8px; font-size: 11px; font-weight: bold;"
                )
                c_lay.addWidget(lbl_link)

            if q_obj:
                lbl_obj = QtWidgets.QLabel(f"🎯 현재 목표: {q_obj}")
                lbl_obj.setWordWrap(True)
                lbl_obj.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: bold; border: none;")
                c_lay.addWidget(lbl_obj)

            # 개별 퀘스트 단계별 미니 플로우 그래프 (자동 완료 반영)
            fsteps = guide.get("flow_steps") or build_quest_mini_flow_steps(
                disp_title, q_obj, self._current_zone, self._route_advice
            )
            q_key = str(guide.get("quest_key") or disp_title or "quest")
            steps_state = compute_single_quest_flow_state(
                fsteps,
                current_zone=self._current_zone,
                objective=q_obj,
                completed_ids=self._completed_steps,
                quest_key=q_key,
                visited_zones=self._visited_zones,
            )
            mini_flow = _QuestMiniFlowWidget(
                quest_key=q_key,
                steps_state=steps_state,
                completed_steps=self._completed_steps,
            )
            mini_flow.step_toggled.connect(self._handle_flow_step_toggled)
            c_lay.addWidget(mini_flow)
            self.quest_mini_flows.append(mini_flow)

            action_now = str(guide.get("action_now") or "").strip()
            if action_now:
                lbl_act_now = QtWidgets.QLabel(f"👉 지금 바로 할 일: {action_now}")
                lbl_act_now.setWordWrap(True)
                lbl_act_now.setStyleSheet(
                    "background-color: #0E2233; color: #FDE68A; border: 1px solid #1E4968; "
                    "border-radius: 6px; padding: 5px 9px; font-size: 12px; font-weight: bold;"
                )
                c_lay.addWidget(lbl_act_now)

            if guide.get("reward"):
                lbl_rew = QtWidgets.QLabel(f"🎁 보상 · 팁: {guide['reward']}")
                lbl_rew.setWordWrap(True)
                lbl_rew.setStyleSheet("color: #6EE7B7; font-size: 11px; font-weight: bold; border: none;")
                c_lay.addWidget(lbl_rew)

            self._cards_box.addWidget(card)
            self.quest_cards.append(card)

    def _rebuild_reward_checklist(self) -> None:
        self._clear_layout(self._reward_box)
        self.reward_checkboxes.clear()
        self.reward_status_rows.clear()
        act_use = self._view_act if self._view_act in (1, 2, 3) else self._current_act
        self.lbl_reward_header.setText(f"⭐ 액트 {act_use} 영구 보상 현황 (자동 감지)")
        statuses = compute_act_permanent_reward_statuses(
            act=act_use,
            current_act=self._current_act,
            current_zone=self._current_zone,
            visited_zones=self._visited_zones,
            active_quests=self._active_quests,
            completed_rewards=self._completed_rewards,
            disappeared_quest_texts=self._disappeared_quest_texts,
        )
        badge_cfg = {
            "done": ("✅ 완료", "background-color: #0F291E; color: #4ADE80; border: 1px solid #16A34A;"),
            "in_progress": ("📍 진행 중", "background-color: #2B210B; color: #FACC15; border: 1px solid #CA8A04;"),
            "pending": ("⏳ 미진행", "background-color: #162030; color: #94A3B8; border: 1px solid #334155;"),
        }
        for rid, title, reward_desc, status in statuses:
            row_w = QtWidgets.QFrame()
            row_w.setStyleSheet("QFrame { background-color: #111B29; border: 1px solid #1E2E44; border-radius: 6px; }")
            r_lay = QtWidgets.QHBoxLayout(row_w)
            r_lay.setContentsMargins(10, 6, 10, 6)
            r_lay.setSpacing(10)

            b_txt, b_css = badge_cfg.get(status, badge_cfg["pending"])
            lbl_st = QtWidgets.QLabel(b_txt)
            lbl_st.setFixedWidth(74)
            lbl_st.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            lbl_st.setStyleSheet(f"{b_css} border-radius: 5px; padding: 2px 6px; font-size: 11px; font-weight: bold;")
            r_lay.addWidget(lbl_st)

            lbl_info = QtWidgets.QLabel(f"{title}  —  {reward_desc}")
            lbl_info.setWordWrap(True)
            lbl_info.setStyleSheet(
                "color: #86EFAC; font-size: 12px; border: none;"
                if status == "done"
                else "color: #E2E8F0; font-size: 12px; border: none;"
            )
            r_lay.addWidget(lbl_info, 1)
            self._reward_box.addWidget(row_w)
            self.reward_status_rows[rid] = (status, lbl_st)

    def _on_cb_toggled(self, reward_id: str, checked: bool) -> None:
        if checked:
            self._completed_rewards.add(reward_id)
        else:
            self._completed_rewards.discard(reward_id)
        if callable(self._on_reward_toggled):
            self._on_reward_toggled(reward_id, checked)


# ── 5. 보유 커런시·레벨 기반 단계별 성장 로드맵 (📈 성장 로드맵 탭) ───────
FINAL_BUILD_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "crit_eves_allrounder",
        "label": "🥇 1위 · 쌍둥이 활 + 치명타 + EV/ES 혼의 춤 올라운더 (55D)",
        "budget_div": 55,
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[종결 무기] 600+ DPS 치확 쌍둥이 활",
                "price_label": "25~35 디바인",
                "cost_ex": 25 * 80,
                "desc": "물리+냉기 600+ DPS · 기본 치명타 확률 · 추가 화살 +1 · 공격 속도",
                "slot": "bow",
            },
            {
                "priority": "2순위",
                "title": "[벨트] 기발함 (Ingenuity)",
                "price_label": "15~20 디바인",
                "cost_ex": 15 * 80,
                "desc": "장착 반지 2개 효과 70~80% 증폭 · 플랫 피해·저항·생명력 폭증",
                "slot": "belt",
                "unique_name": "기발함",
            },
            {
                "priority": "3순위",
                "title": "[갑옷] 고EV/ES 종결 갑옷 (혼의 춤 극대화)",
                "price_label": "10 디바인",
                "cost_ex": 10 * 80,
                "desc": "회피 1,600+ · 에너지 보호막 500+ · 정신력 · 원소 저항",
                "slot": "body",
            },
        ],
    },
    {
        "id": "howa_int_dex_stack",
        "label": "🥈 2위 · 쌍둥이 활 + 지혜와 행동의 손아귀(HoWA) 스태킹 (65D)",
        "budget_div": 65,
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[핵심 장갑] 지혜와 행동의 손아귀 (HoWA)",
                "price_label": "15~25 디바인",
                "cost_ex": 15 * 80,
                "desc": "지능 비례 번개 플랫 피해 + 민첩 비례 공격 속도 폭발적 스케일링",
                "slot": "gloves",
                "unique_name": "지혜와 행동의 손아귀",
            },
            {
                "priority": "2순위",
                "title": "[종결 무기] 공속·치확 쌍둥이 활",
                "price_label": "25 디바인",
                "cost_ex": 25 * 80,
                "desc": "높은 공격 속도 · 기본 치명타 확률 · 원소 공격 피해 증가",
                "slot": "bow",
            },
            {
                "priority": "3순위",
                "title": "[벨트·반지] 기발함 + 올스탯(민첩/지능) 반지 2짝",
                "price_label": "20 디바인",
                "cost_ex": 20 * 80,
                "desc": "기발함으로 양쪽 반지의 민첩/지능 스태킹 수치 1.75배 증폭",
                "slot": "belt",
                "unique_name": "기발함",
            },
        ],
    },
    {
        "id": "polcirkeln_dual_herald",
        "label": "🥉 3위 · 쌍둥이 활 + 폴시르켈른 + 이중 전령 화면삭제 (35D)",
        "budget_div": 35,
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[무기] 550+ DPS 쌍둥이 활",
                "price_label": "20 디바인",
                "cost_ex": 20 * 80,
                "desc": "물리+냉기 550+ DPS · 공격 속도 · 투사체 스킬 +2~4",
                "slot": "bow",
            },
            {
                "priority": "2순위",
                "title": "[반지·벨트] 폴시르켈른 + 기발함 벨트",
                "price_label": "15 디바인",
                "cost_ex": 15 * 80,
                "desc": "냉각만으로 얼음의 전령 폭발 + 천둥의 전령 연쇄 화면 삭제",
                "slot": "belt",
                "unique_name": "기발함",
            },
            {
                "priority": "3순위",
                "title": "[6링크] 얼음 화살 · 이중 전령 풀세팅",
                "price_label": "3~5 디바인",
                "cost_ex": 3 * 80,
                "desc": "완벽한 쥬얼러의 오브로 메인 스킬·전령 5소켓(6링크) 완성",
                "slot": "",
            },
        ],
    },
]

_FINAL_BUILD_MAP: Dict[str, Dict[str, Any]] = {b["id"]: b for b in FINAL_BUILD_TARGETS}

FINAL_BUILD_SKILL_GUIDES: Dict[str, Dict[str, Any]] = {
    "crit_eves_allrounder": {
        "title": "🥇 치명타 + EV/ES 혼의 춤 — 보스 원콤 극대화 스킬 구성",
        "active_skills": [
            "얼음 화살 — 빠른 공격 I, 냉기 조율, 원소 병기 II, 초치명타, 결빙 (맵핑 1버튼)",
            "저격(Snipe) — 기회의 창 I, 모래시계, 원거리 사격 I, 요지부동 II, 완벽 (보스 주력 스킬)",
            "회오리 사격 — 빠른 공격 I, 효율 I (보스 보조, Lv.41 민첩 74 미가공 스킬 11레벨)",
            "연발 사격 — 재사용 대기시간 회복 I, 효율 I (보스 폭딜 증폭 버프)",
            "저격수의 징표 — 효율 I (보스 치명타와 격분 충전 보너스)",
        ],
        "spirit_auras": "얼음의 전령, 바람의 무희, 전투 격분, 혼의 춤 (버튼 X 자동 발동)",
        "mapping_howto": "평소 맵핑: [얼음 화살] 1버튼으로 동결 후 얼음의 전령 연쇄 폭발로 화면 정리",
        "boss_howto": "보스 콤보: 보스 근처에 회오리 1개를 세우고 얼음 화살을 회오리에 쏴 파편과 동결을 쌓은 뒤 사선을 비켜 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화.",
    },
    "howa_int_dex_stack": {
        "title": "🥈 지혜와 행동의 손아귀(HoWA) — 냉기+번개 이중 원소 DPS 1위 스킬 구성",
        "active_skills": [
            "얼음 화살 — 빠른 공격 I, 원소 병기 II, 초치명타, 원소 집중, 다중 사격 I (냉기+번개 동시 타격)",
            "폭풍 소환사 화살 — 과증폭, 번개 조율, 효율 I (보스 고배율 감전 유발)",
            "저격(Snipe) — 기회의 창 I, 모래시계, 원거리 사격 I, 요지부동 II, 완벽 (보스 주력 스킬)",
            "회오리 사격 — 빠른 공격 I, 효율 I (보스 보조, Lv.41 민첩 74 미가공 스킬 11레벨)",
            "연발 사격 — 재사용 대기시간 회복 I, 효율 I (격분 충전 소모 연사)",
        ],
        "spirit_auras": "얼음의 전령, 천둥의 전령, 전투 격분, 혼의 춤 (이중 전령 자동 연쇄)",
        "mapping_howto": "평소 맵핑: [얼음 화살] 1버튼으로 HoWA 번개 고정 피해와 냉기가 동시에 터져 이중 전령 연쇄 폭발",
        "boss_howto": "보스 콤보: [폭풍 소환사 화살] 감전과 보스 근처 회오리 1개에 얼음 화살 사격 후 사선을 비켜 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화.",
    },
    "polcirkeln_dual_herald": {
        "title": "🥉 폴시르켈른 + 이중 전령 — 완전 1버튼 화면삭제 스킬 구성",
        "active_skills": [
            "얼음 화살 — 빠른 공격 I, 냉기 조율, 원소 병기 II, 다중 사격 I, 관통 I (완전 1버튼 주력)",
            "저격(Snipe) — 기회의 창 I, 모래시계, 원거리 사격 I, 요지부동 II, 완벽 (보스 주력 스킬)",
            "회오리 사격 — 빠른 공격 I, 효율 I (보스 보조, Lv.41 민첩 74 미가공 스킬 11레벨)",
            "연발 사격 — 재사용 대기시간 회복 I, 효율 I (보스 폭딜 버프)",
            "동결 시 시전 + 혜성 (정신력 여유 시 적 동결마다 혜성 자동 낙하)",
        ],
        "spirit_auras": "얼음의 전령(범위 확대 I), 천둥의 전령, 바람의 무희 (폴시르켈른으로 냉각 시 산산조각 발동)",
        "mapping_howto": "평소 맵핑: [얼음 화살] 1발로 폴시르켈른 냉각 즉시 산산조각 후 얼음과 천둥 이중 전령 연쇄 정리",
        "boss_howto": "보스 콤보: 보스 근처 회오리 1개에 얼음 화살 사격 후 사선을 비켜 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화 뒤 동결 시 [혜성] 자동 낙하 마무리",
    },
}


def get_target_build_skill_guide(target_build: str = "crit_eves_allrounder") -> Dict[str, Any]:
    """선택한 목표 최종 빌드의 최적 액티브 스킬 · 정신력 오라 · 맵핑/보스 실전 사용법을 반환합니다."""
    guide = FINAL_BUILD_SKILL_GUIDES.get(str(target_build or "").strip())
    if guide is None:
        guide = FINAL_BUILD_SKILL_GUIDES["crit_eves_allrounder"]
    return {
        "title": str(guide["title"]),
        "active_skills": list(guide["active_skills"]),
        "spirit_auras": str(guide["spirit_auras"]),
        "mapping_howto": str(guide["mapping_howto"]),
        "boss_howto": str(guide["boss_howto"]),
    }

BUILD_ROADMAP_STAGES: List[Dict[str, Any]] = [
    {
        "id": "stage1_act2_3",
        "short_title": "1단계 액트 2~3",
        "title": "얼음 화살과 전투 격분 기반 완성 (액트 2~3)",
        "level_range": "Lv.1~40",
        "min_level": 1,
        "max_level": 40,
        "save_target_ex": 15,
        "save_target_label": "15 엑잘",
        "caution_tip": "15 엑잘까지는 자잘한 소비를 줄이고 Lv.41 이후 물리 DPS 활과 화살통 교체 자금으로 모으세요.",
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[목걸이] 정신력 +30 이상 + 생명력/저항",
                "price_label": "1~3 엑잘",
                "cost_ex": 2,
                "desc": "얼음의 전령, 바람의 무희, 전투 격분 동시 활성화를 위한 필수 정신력 확보",
                "slot": "amulet",
            },
            {
                "priority": "2순위",
                "title": "[정신력 젬] 미가공 정신력 젬 8레벨 → 전투 격분 제작",
                "price_label": "1~2 엑잘",
                "cost_ex": 1,
                "desc": "동결 시 격분 충전 자동 수급으로 연발 사격과 시너지 확보",
                "slot": "",
                "query": "미가공 정신력 젬 (8레벨)",
            },
            {
                "priority": "3순위",
                "title": "[전직] 1차 전직(액트2 세케마의 시련) → 몰려드는 바람 획득",
                "price_label": "무료",
                "cost_ex": 0,
                "desc": "배반자의 통로 발발라 처치 후 세케마의 시련 클리어, 공속과 이속, 회피 확보",
                "slot": "",
            },
        ],
    },
    {
        "id": "stage2_act4_6",
        "short_title": "2단계 액트 4~6",
        "title": "물리 DPS 활과 3스킬 완성 (액트 4~6)",
        "level_range": "Lv.41~64",
        "min_level": 41,
        "max_level": 64,
        "save_target_ex": 240,
        "save_target_label": "3 디바인",
        "caution_tip": "무리한 필수 유니크나 이른 치명타 전환은 피하고 높은 물리 DPS 활과 화살통, 생명력, 회피, 부족한 저항부터 챙기세요.",
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[활] 높은 물리 DPS 레어 활 (얼음 화살 80% 냉기 전환)",
                "price_label": "10~20 엑잘",
                "cost_ex": 15,
                "desc": "물리 피해 증가, 공격 고정 피해, 공격 속도, 투사체 스킬 레벨이 붙은 레어 활로 화력 강화",
                "slot": "bow",
            },
            {
                "priority": "2순위",
                "title": "[화살통] 공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨",
                "price_label": "5~15 엑잘",
                "cost_ex": 10,
                "desc": "레어 화살통 교체로 얼음 화살, 저격, 회오리 사격 기본 피해 안정적 상승",
                "slot": "quiver",
            },
            {
                "priority": "3순위",
                "title": "[방어와 3스킬] 생명력, 회피, 부족한 저항과 회오리 사격(Lv.41 민첩 74)",
                "price_label": "무료",
                "cost_ex": 0,
                "desc": "2차 전직 끝없는 탄약 확보 후 보스 근처 회오리 1개에 얼음 화살 사격 뒤 사선을 비켜 저격 직접 명중 운용",
                "slot": "",
            },
        ],
    },
    {
        "id": "stage3_early_map",
        "short_title": "3단계 T1~T10",
        "title": "비치명타 물리 활과 EV/ES 안정화 (T1~T10 맵핑)",
        "level_range": "Lv.65~79",
        "min_level": 65,
        "max_level": 79,
        "save_target_ex": 1600,
        "save_target_label": "20 디바인",
        "caution_tip": "초반 맵핑 구간에 10디바인 이상 과투자하지 말고 20~25 디바인을 모아 후반 전환 자금으로 준비하세요.",
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[갑옷과 투구] 고회피/ES 갑옷과 투구 (혼의 춤 생존력 보강)",
                "price_label": "2~4 디바인",
                "cost_ex": 160,
                "desc": "회피 비례 ES 즉시 회복으로 맵핑 급사 방지와 안정적인 T10 파밍",
                "slot": "body",
            },
            {
                "priority": "2순위",
                "title": "[화살통] 투사체 속도, 활 스킬 피해, 투사체 +2, 공격 고정 피해",
                "price_label": "4~7 디바인",
                "cost_ex": 320,
                "desc": "후반 활 교체 후에도 계속 쓰는 상위 레어 화살통 선투자",
                "slot": "quiver",
            },
            {
                "priority": "3순위",
                "title": "[반지와 장갑] 공격 고정 피해와 원소 저항 75% 상한 확보",
                "price_label": "2~4 디바인",
                "cost_ex": 160,
                "desc": "원소 저항 75%와 생명력, 공격 고정 피해 보강으로 T10 고속 파밍 완성",
                "slot": "ring1",
            },
        ],
    },
    {
        "id": "stage4_mid_map",
        "short_title": "4단계 T11~T15",
        "title": "상위 활 전환과 엔드게임 세팅 진입 (T11~T15)",
        "level_range": "Lv.80~84",
        "min_level": 80,
        "max_level": 84,
        "save_target_ex": 2800,
        "save_target_label": "35~55 디바인",
        "caution_tip": "어중간한 5디바인 레어 활은 과부우박보다 약합니다! 반드시 20디바인 이상 모았을 때 한 번에 갈아타세요.",
        "upgrades": [
            {
                "priority": "1순위",
                "title": "[무기 전환] 쌍둥이 활 (물리+냉기 450+ DPS + 기본 치확 + 추가 화살)",
                "price_label": "15~22 디바인",
                "cost_ex": 1200,
                "desc": "과부우박을 완전히 뛰어넘는 본격 엔드게임 쌍둥이 활 전환",
                "slot": "bow",
            },
            {
                "priority": "2순위",
                "title": "[반지] 폴시르켈른 (냉각만으로 얼음의 전령 폭발 + 이중 전령)",
                "price_label": "3~6 디바인",
                "cost_ex": 240,
                "desc": "냉각 상태 적 처치 시 즉시 얼음의 전령 폭발 · 천둥의 전령 이중 연쇄",
                "slot": "ring2",
                "unique_name": "폴시르켈른",
            },
            {
                "priority": "3순위",
                "title": "[패시브 리스펙] 화살통 소노드 일부 회수 → 치명타 확률/피해 클러스터 전환",
                "price_label": "무료 (골드)",
                "cost_ex": 0,
                "desc": "쌍둥이 활 기본 치확과 치명타 노드 시너지로 보스 DPS 2배 점프",
                "slot": "",
            },
        ],
    },
    {
        "id": "stage5_endgame",
        "short_title": "5단계 · 최종 졸업",
        "title": "엔드게임 최종 빌드 완성 (Lv.85+)",
        "level_range": "Lv.85+",
        "min_level": 85,
        "max_level": 100,
        "save_target_ex": 4400,
        "save_target_label": "55 디바인",
        "caution_tip": "목표 최종 빌드 핵심 코어(무기 → 벨트/HoWA → 갑옷) 순서대로 업그레이드해 낭비를 막으세요.",
        "upgrades": [],  # target_build에 따라 동적 생성
    },
]


def _format_shortfall_ko(diff_ex: int, div_to_ex: int = 80) -> str:
    if diff_ex <= 0:
        return "✅ 지금 바로 구매 가능!"
    if diff_ex >= div_to_ex:
        divs = max(1, int(math.ceil(diff_ex / float(div_to_ex))))
        return f"⏳ {divs} 디바인 더 모으기"
    return f"⏳ {diff_ex} 엑잘 더 모으기"


_ASC1_QUEST_KEYWORDS = (
    "힘을 향한 상승",
    "세케마의 시련",
    "발발라",
    "세케마의 바리아",
    "ascent to power",
    "trial of the sekhemas",
)
_ASC1_DONE_STEP_KEYS = ("act2_ascendancy1", "a2_ascendancy1", "a2_sekhema")
_ASC1_POST_TRIAL_ZONES = (
    "데샤르",
    "애도의 탑",
    "데샤르의 첨탑",
    "드레드노트",
    "3장",
    "지구라트 야영지",
    "모래바람 습지대",
    "밀림 유적",
    "아자크 늪지대",
)


def infer_first_ascendancy_status(
    level: int,
    active_quests: Optional[Sequence[Dict[str, Any]]] = None,
    visited_zones: Optional[Sequence[str]] = None,
    completed_quest_steps: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """활성 퀘스트 목록·방문 지역·완료 기록·레벨을 종합해 1차 전직(액트2 세케마의 시련) 완료 여부를 자동 판정합니다."""
    lv = max(1, int(level or 1))
    quests = list(active_quests or [])
    visited = {str(z or "").strip() for z in (visited_zones or []) if str(z or "").strip()}
    visited_lower = {z.lower() for z in visited}
    done_steps = {str(s or "").strip().lower() for s in (completed_quest_steps or []) if str(s or "").strip()}

    # 1) 활성 퀘스트에 '힘을 향한 상승 / 세케마의 시련 / 발발라'가 남아 있으면 아직 미완료 (최우선 판정)
    for q in quests:
        if isinstance(q, dict):
            blob = f"{q.get('title', '')} {q.get('objective', '')}".lower()
        else:
            blob = str(q or "").lower()
        if any(kw in blob for kw in _ASC1_QUEST_KEYWORDS):
            return {
                "done": False,
                "status": "in_progress",
                "badge": "🔥 전직 퀘스트 진행 중!",
                "reason": "활성 퀘스트 목록에 '힘을 향한 상승(세케마의 시련)'이 남아 있어 아직 1차 전직 미완료",
            }

    # 2) 명시적 전직 완료 기록 존재
    if any(k in done_steps for k in _ASC1_DONE_STEP_KEYS):
        return {
            "done": True,
            "status": "done",
            "badge": "✅ 1차 전직 완료!",
            "reason": "1차 전직 완료 단계 기록 감지",
        }

    # 3) '세케마의 시련' 방문 완료 + 전직 퀘스트가 목록에서 사라짐 (+ Lv.22+ 또는 후반 지역 진입)
    visited_sekhema = any("세케마의 시련" in z or "trial of the sekhemas" in z for z in visited_lower)
    visited_post = any(any(pz in z for pz in _ASC1_POST_TRIAL_ZONES) for z in visited)
    if visited_sekhema and (lv >= 22 or visited_post or len(quests) > 0):
        return {
            "done": True,
            "status": "done",
            "badge": "✅ 1차 전직 완료!",
            "reason": f"'세케마의 시련' 방문 완료 + 활성 퀘스트에서 전직 퀘스트 소멸 (Lv.{lv})",
        }

    # 4) 액트3 진입 또는 Lv.35+인데 활성 퀘스트에 전직 퀘스트가 없음
    visited_act3 = any(k in z for z in visited for k in ("3장", "지구라트 야영지", "모래바람 습지대", "밀림 유적"))
    if (lv >= 35 or visited_act3) and len(quests) > 0:
        return {
            "done": True,
            "status": "done",
            "badge": "✅ 1차 전직 완료!",
            "reason": f"Lv.{lv} 액트3+ 진행 + 활성 퀘스트에 전직 퀘스트 미노출",
        }

    # 5) 미완료: 레벨에 따라 도전 가능(ready) vs 도달 전(locked)
    if lv >= 22:
        return {
            "done": False,
            "status": "ready",
            "badge": "✅ 무료 진행 가능!",
            "reason": f"Lv.{lv} · 액트2 세케마의 시련 1차 전직 도전 가능",
        }
    return {
        "done": False,
        "status": "locked",
        "badge": "⏳ Lv.22 액트2 도달 후 진행",
        "reason": f"Lv.{lv} · 액트2 세케마의 시련(Lv.22+) 도달 전",
    }


def get_roadmap_recommendation(
    level: int,
    exalted: int,
    divine: int,
    target_build: str = "crit_eves_allrounder",
    div_to_ex: int = 80,
    currencies: Optional[Dict[str, Any]] = None,
    extra_wealth_ex: float = 0.0,
    active_quests: Optional[Sequence[Dict[str, Any]]] = None,
    visited_zones: Optional[Sequence[str]] = None,
    completed_quest_steps: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """현재 레벨과 보유 커런시(전체 화폐 총 환산 재산 기준)로 5단계 성장 로드맵과 즉시 실행 가이드를 계산합니다."""
    from currency_stash_scanner import compute_currency_net_worth

    lv = max(1, int(level or 1))
    ex = max(0, int(exalted or 0))
    dv = max(0, int(divine or 0))
    rate = max(1, int(div_to_ex or 80))
    liquid_ex = float(ex + dv * rate)

    merged_curr: Dict[str, Any] = dict(currencies or {})
    merged_curr["exalted"] = ex
    merged_curr["divine"] = dv
    net_worth = compute_currency_net_worth(merged_curr, rates={"divine": float(rate)})
    other_ex = float(net_worth["other_exalted"]) + max(0.0, float(extra_wealth_ex or 0.0))
    total_ex = round(liquid_ex + other_ex, 2)

    tb = _FINAL_BUILD_MAP.get(target_build) or FINAL_BUILD_TARGETS[0]
    asc1 = infer_first_ascendancy_status(
        lv,
        active_quests=active_quests,
        visited_zones=visited_zones,
        completed_quest_steps=completed_quest_steps,
    )

    # 현재 레벨에 해당하는 단계 인덱스(0~4)
    stage_idx = 0
    for idx, st in enumerate(BUILD_ROADMAP_STAGES):
        if int(st["min_level"]) <= lv <= int(st["max_level"]):
            stage_idx = idx
            break
    else:
        stage_idx = len(BUILD_ROADMAP_STAGES) - 1

    stages_built: List[Dict[str, Any]] = []
    for idx, st in enumerate(BUILD_ROADMAP_STAGES):
        st_copy = dict(st)
        if st["id"] == "stage5_endgame":
            st_copy["title"] = f"최종 졸업 · {tb['label']}"
            st_copy["save_target_ex"] = int(tb["budget_div"]) * rate
            st_copy["save_target_label"] = f"{tb['budget_div']} 디바인"
            raw_ups = list(tb["upgrades"])
        else:
            raw_ups = list(st["upgrades"])

        evaluated_ups: List[Dict[str, Any]] = []
        for u in raw_ups:
            u_copy = dict(u)
            cost_ex = int(u.get("cost_ex", 0) or 0)
            can_afford = total_ex >= float(cost_ex)
            u_copy["can_afford"] = can_afford
            shortfall = max(0, int(math.ceil(float(cost_ex) - total_ex)))
            u_copy["shortfall_ex"] = shortfall
            if cost_ex == 0 and "1차 전직" in str(u_copy.get("title") or ""):
                u_copy["completed"] = bool(asc1["done"])
                u_copy["ascendancy_status"] = asc1["status"]
                u_copy["shortfall_text"] = asc1["badge"]
                u_copy["can_afford"] = not bool(asc1["done"]) and asc1["status"] in ("ready", "in_progress")
                u_copy["desc"] = f"{u_copy.get('desc', '')} · 판정: {asc1['reason']}"
            elif cost_ex == 0:
                u_copy["shortfall_text"] = "✅ 무료 진행 가능!"
            elif liquid_ex >= float(cost_ex):
                u_copy["shortfall_text"] = "✅ 지금 바로 구매 가능!"
            elif total_ex >= float(cost_ex):
                u_copy["shortfall_text"] = "💡 화폐 정리 시 바로 구매 가능!"
            else:
                u_copy["shortfall_text"] = _format_shortfall_ko(shortfall, rate)
            evaluated_ups.append(u_copy)
        st_copy["upgrades"] = evaluated_ups
        if idx < stage_idx:
            st_copy["status"] = "done"
        elif idx == stage_idx:
            st_copy["status"] = "current"
        elif idx == stage_idx + 1:
            st_copy["status"] = "next"
        else:
            st_copy["status"] = "final" if idx == len(BUILD_ROADMAP_STAGES) - 1 else "upcoming"
        stages_built.append(st_copy)

    cur_stage = stages_built[stage_idx]
    next_stage = stages_built[stage_idx + 1] if stage_idx + 1 < len(stages_built) else None
    cur_ups = cur_stage["upgrades"]

    save_target_ex = max(1, int(cur_stage["save_target_ex"]))
    progress_pct = min(100, int(round((total_ex / float(save_target_ex)) * 100.0)))
    if other_ex > 0:
        save_target_text = f"보유 총 재산 {total_ex:.1f} 엑잘 / 목표 {cur_stage['save_target_label']} ({progress_pct}%)"
    else:
        cur_cur_text = f"{dv} 디바인 {ex} 엑잘" if dv > 0 else f"{ex} 엑잘"
        save_target_text = f"보유 {cur_cur_text} / 목표 {cur_stage['save_target_label']} ({progress_pct}%)"

    # 유료 업그레이드 중 구매 가능한 최우선 항목 탐색
    paid_ups = [u for u in cur_ups if int(u.get("cost_ex", 0)) > 0]
    affordable_paid = [u for u in paid_ups if u["can_afford"]]
    if affordable_paid:
        top = affordable_paid[0]
        if liquid_ex >= float(top["cost_ex"]):
            action_headline = (
                f"✅ 지금 바로 {top['title']} 구매 가능! (남은 목표: {cur_stage['save_target_label']} 저축)"
            )
        else:
            action_headline = (
                f"💡 기타 화폐 정리 시 {top['title']} 바로 구매 가능! (총 재산 {total_ex:.1f} 엑잘)"
            )
    elif paid_ups:
        cheapest = min(paid_ups, key=lambda u: int(u.get("cost_ex", 0)))
        diff_txt = _format_shortfall_ko(int(cheapest["shortfall_ex"]), rate).replace("⏳ ", "")
        next_label = next_stage["short_title"] if next_stage else "최종 졸업"
        action_headline = (
            f"💰 저축 구간! 다음 업그레이드({cheapest['title']})까지 {diff_txt} · {next_label} 목표 {cur_stage['save_target_label']}"
        )
    else:
        action_headline = f"🏆 {cur_stage['title']} 단계 진행 중! ({save_target_text})"

    return {
        "level": lv,
        "exalted": ex,
        "divine": dv,
        "liquid_ex": liquid_ex,
        "other_ex": other_ex,
        "total_ex": total_ex,
        "net_worth": net_worth,
        "target_build": tb["id"],
        "target_build_label": tb["label"],
        "current_stage_idx": stage_idx,
        "current_stage": cur_stage,
        "next_stage": next_stage,
        "stages": stages_built,
        "upgrades": cur_ups,
        "save_target_ex": save_target_ex,
        "save_progress_pct": progress_pct,
        "save_target_text": save_target_text,
        "action_headline": action_headline,
        "ascendancy_1": asc1,
    }


class _BuildRoadmapGraphWidget(QtWidgets.QWidget):
    """5단계 성장 로드맵을 QPainter 가로 플로우 그래프로 시각화하는 위젯 (노드 클릭 시 단계 미리보기)."""

    stage_selected = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._stages: List[Dict[str, Any]] = []
        self._selected_idx: int = 0
        self._hovered_idx: Optional[int] = None
        self._node_rects: List[QtCore.QRectF] = []
        self.setMinimumHeight(118)
        self.setMaximumHeight(132)
        self.setMouseTracking(True)

    def set_stages(self, stages: Sequence[Dict[str, Any]], selected_idx: int = 0) -> None:
        self._stages = [dict(s) for s in stages]
        self._selected_idx = max(0, min(len(self._stages) - 1, int(selected_idx))) if self._stages else 0
        self.update()

    def _compute_rects(self) -> List[QtCore.QRectF]:
        n = max(1, len(self._stages))
        w = max(500.0, float(self.width() or 680))
        h = float(self.height() or 108)
        pad_x, pad_y = 10.0, 8.0
        gap_x = 20.0
        box_w = max(84.0, (w - pad_x * 2.0 - gap_x * (n - 1)) / float(n))
        box_h = max(40.0, h - pad_y * 2.0)
        return [QtCore.QRectF(pad_x + i * (box_w + gap_x), pad_y, box_w, box_h) for i in range(n)]

    def _hit_test(self, pos: QtCore.QPointF) -> Optional[int]:
        for idx, r in enumerate(self._node_rects):
            if r.contains(pos):
                return idx
        return None

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_idx:
            self._hovered_idx = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit is not None:
                self._selected_idx = hit
                self.stage_selected.emit(hit)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QtGui.QPen(QtGui.QColor("#24364C"), 1.0))
        painter.setBrush(QtGui.QColor("#0B121D"))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)

        if not self._stages:
            return
        self._node_rects = self._compute_rects()

        # 연결 화살표
        for i in range(len(self._stages) - 1):
            ru = self._node_rects[i]
            rv = self._node_rects[i + 1]
            su = self._stages[i].get("status", "upcoming")
            sv = self._stages[i + 1].get("status", "upcoming")
            if su == "current" and sv == "next":
                col = QtGui.QColor("#38BDF8")
                pw = 2.8
            elif su == "done":
                col = QtGui.QColor("#22C55E")
                pw = 2.0
            else:
                col = QtGui.QColor("#475569")
                pw = 1.5
            painter.setPen(QtGui.QPen(col, pw))
            p1 = QtCore.QPointF(ru.right() + 2.0, ru.center().y())
            p2 = QtCore.QPointF(rv.left() - 2.0, rv.center().y())
            painter.drawLine(p1, p2)
            tri = QtGui.QPolygonF(
                [p2, QtCore.QPointF(p2.x() - 7.0, p2.y() - 4.5), QtCore.QPointF(p2.x() - 7.0, p2.y() + 4.5)]
            )
            painter.setBrush(col)
            painter.drawPolygon(tri)

        # 단계 노드 카드
        for i, st in enumerate(self._stages):
            r = self._node_rects[i]
            status = st.get("status", "upcoming")
            if status == "current":
                bg, border, bw, badge, tcol = QtGui.QColor("#26200D"), QtGui.QColor("#FACC15"), 2.4, "📍 현재", QtGui.QColor("#FEF08A")
            elif status == "next":
                bg, border, bw, badge, tcol = QtGui.QColor("#0E2538"), QtGui.QColor("#38BDF8"), 2.2, "▶ 다음", QtGui.QColor("#BAE6FD")
            elif status == "done":
                bg, border, bw, badge, tcol = QtGui.QColor("#0F291E"), QtGui.QColor("#22C55E"), 1.8, "✅ 완료", QtGui.QColor("#86EFAC")
            elif status == "final":
                bg, border, bw, badge, tcol = QtGui.QColor("#231636"), QtGui.QColor("#C084FC"), 1.8, "🏆 졸업", QtGui.QColor("#E9D5FF")
            else:
                bg, border, bw, badge, tcol = QtGui.QColor("#111927"), QtGui.QColor("#334155"), 1.2, "○ 예정", QtGui.QColor("#CBD5E1")

            if i == self._selected_idx:
                border = QtGui.QColor("#38BDF8") if status != "current" else QtGui.QColor("#FDE047")
                bw = 2.8
            elif i == self._hovered_idx:
                border = border.lighter(120)

            painter.setPen(QtGui.QPen(border, bw))
            painter.setBrush(bg)
            painter.drawRoundedRect(r, 7, 7)

            f_top = QtGui.QFont(self.font())
            f_top.setPointSize(8)
            f_top.setBold(True)
            painter.setFont(f_top)
            painter.setPen(tcol)
            painter.drawText(
                QtCore.QRectF(r.left() + 6, r.top() + 5, r.width() - 12, 18),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                f"{badge} · {st['level_range']}",
            )

            f_mid = QtGui.QFont(self.font())
            f_mid.setPointSize(9)
            f_mid.setBold(True)
            painter.setFont(f_mid)
            painter.setPen(QtGui.QColor("#F8FAFC"))
            fm = QtGui.QFontMetrics(f_mid)
            elided = fm.elidedText(str(st["short_title"]), QtCore.Qt.TextElideMode.ElideRight, int(r.width() - 12))
            painter.drawText(
                QtCore.QRectF(r.left() + 6, r.top() + 26, r.width() - 12, 22),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                elided,
            )

            f_bot = QtGui.QFont(self.font())
            f_bot.setPointSize(8)
            f_bot.setBold(False)
            painter.setFont(f_bot)
            painter.setPen(QtGui.QColor("#FCD34D"))
            painter.drawText(
                QtCore.QRectF(r.left() + 6, r.top() + 50, r.width() - 12, max(20.0, r.height() - 54.0)),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap,
                f"목표: {st['save_target_label']}",
            )


class InAppBuildRoadmapWidget(QtWidgets.QWidget):
    """📈 성장 로드맵 탭: 보유 커런시·레벨 기반 5단계 최종 빌드 전환 가이드 + 보관함 자동 스캔 연동."""

    def __init__(
        self,
        level: int = 1,
        exalted: int = 0,
        divine: int = 0,
        target_build: str = "crit_eves_allrounder",
        league: str = "",
        currencies: Optional[Dict[str, Any]] = None,
        active_quests: Optional[Sequence[Dict[str, Any]]] = None,
        visited_zones: Optional[Sequence[str]] = None,
        completed_quest_steps: Optional[Sequence[str]] = None,
        on_state_changed: Optional[Callable[[int, int, str], None]] = None,
        on_scan_stash_requested: Optional[Callable[[], None]] = None,
        on_open_trade_url: Optional[Callable[[str], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._level = max(1, int(level or 1))
        self._exalted = max(0, int(exalted or 0))
        self._divine = max(0, int(divine or 0))
        self._currencies: Dict[str, Any] = dict(currencies or {})
        self._active_quests: List[Dict[str, Any]] = list(active_quests or [])
        self._visited_zones: List[str] = list(visited_zones or [])
        self._completed_quest_steps: List[str] = list(completed_quest_steps or [])
        self._target_build = target_build if target_build in _FINAL_BUILD_MAP else FINAL_BUILD_TARGETS[0]["id"]
        self._league = (league or "").strip()
        self._on_state_changed = on_state_changed
        self._on_scan_stash_requested = on_scan_stash_requested
        self._on_open_trade_url = on_open_trade_url or (lambda u: open_trade_url_single_tab(u))
        self._selected_stage_idx: Optional[int] = None
        self._rec: Dict[str, Any] = {}
        self._hero_upgrade: Optional[Dict[str, Any]] = None
        self.upgrade_cards: List[QtWidgets.QFrame] = []

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        # ── 1. 1순위(초대형 · 19px Bold): 🎯 지금 당장 할 일 히어로 카드 ──
        hero_card = QtWidgets.QFrame()
        hero_card.setStyleSheet(
            "QFrame { background-color: #0E2233; border: 2px solid #38BDF8; border-radius: 11px; }"
        )
        h_v = QtWidgets.QVBoxLayout(hero_card)
        h_v.setContentsMargins(16, 14, 16, 14)
        h_v.setSpacing(10)

        self.lbl_stage_title = QtWidgets.QLabel("🎯 지금 당장 할 일")
        self.lbl_stage_title.setStyleSheet("color: #FDE68A; font-size: 11px; font-weight: bold; border: none;")
        h_v.addWidget(self.lbl_stage_title)

        hero_main = QtWidgets.QHBoxLayout()
        hero_main.setSpacing(12)
        self.lbl_action_headline = QtWidgets.QLabel("")
        self.lbl_action_headline.setWordWrap(True)
        self.lbl_action_headline.setStyleSheet(
            "color: #FFFFFF; font-size: 19px; font-weight: bold; border: none;"
        )
        hero_main.addWidget(self.lbl_action_headline, 1)

        self.btn_hero_action = QtWidgets.QPushButton("🔍 거래소 바로 열기")
        self.btn_hero_action.setMinimumHeight(40)
        self.btn_hero_action.setFixedHeight(40)
        self.btn_hero_action.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_hero_action.setStyleSheet(
            "QPushButton { background-color: #0284C7; color: #FFFFFF; border: 1.5px solid #7DD3FC; "
            "border-radius: 8px; padding: 0 16px; font-weight: bold; font-size: 13px; } "
            "QPushButton:hover { background-color: #0369A1; }"
        )
        self.btn_hero_action.clicked.connect(self._handle_hero_action_clicked)
        hero_main.addWidget(self.btn_hero_action, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        h_v.addLayout(hero_main)

        prog_row = QtWidgets.QHBoxLayout()
        prog_row.setSpacing(10)
        self.pb_save_progress = QtWidgets.QProgressBar()
        self.pb_save_progress.setRange(0, 100)
        self.pb_save_progress.setFixedHeight(14)
        self.pb_save_progress.setStyleSheet(
            "QProgressBar { background-color: #0B121D; border: 1px solid #2A4360; border-radius: 6px; "
            "color: #F8FAFC; font-size: 10px; text-align: center; } "
            "QProgressBar::chunk { background-color: #22C55E; border-radius: 5px; }"
        )
        prog_row.addWidget(self.pb_save_progress, 1)
        self.lbl_save_target = QtWidgets.QLabel("")
        self.lbl_save_target.setStyleSheet("color: #86EFAC; font-size: 11px; font-weight: bold; border: none;")
        prog_row.addWidget(self.lbl_save_target)
        h_v.addLayout(prog_row)
        outer.addWidget(hero_card)

        # ── 2. 1줄 슬림 설정 바 (레벨 · 엑잘 · 디바인 · 목표 빌드 · 스캔) ──
        top_card = QtWidgets.QFrame()
        top_card.setStyleSheet(
            "QFrame { background-color: #101926; border: 1px solid #24364C; border-radius: 8px; }"
        )
        row1 = QtWidgets.QHBoxLayout(top_card)
        row1.setContentsMargins(10, 7, 10, 7)
        row1.setSpacing(8)

        self.lbl_level_badge = QtWidgets.QLabel(f"Lv.{self._level}")
        self.lbl_level_badge.setStyleSheet(
            "background-color: #1B3049; color: #FDE68A; border: 1px solid #38BDF8; "
            "border-radius: 5px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
        )
        row1.addWidget(self.lbl_level_badge)

        lbl_ex = QtWidgets.QLabel("💰 엑잘")
        lbl_ex.setStyleSheet("color: #CBD5E1; font-size: 10px; font-weight: bold; border: none;")
        row1.addWidget(lbl_ex)
        self.spin_exalted = QtWidgets.QSpinBox()
        self.spin_exalted.setRange(0, 99999)
        self.spin_exalted.setValue(self._exalted)
        self.spin_exalted.setReadOnly(True)
        self.spin_exalted.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spin_exalted.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.spin_exalted.setStyleSheet(
            "QSpinBox { background-color: #0F172A; color: #FDE68A; border: 1px solid #334155; "
            "border-radius: 5px; padding: 2px 6px; font-weight: bold; font-size: 12px; }"
        )
        self.spin_exalted.setToolTip("화폐 보관함을 열면 고해상도 스캔으로 자동 갱신됩니다")
        self.spin_exalted.setMinimumWidth(84)
        self.spin_exalted.setFixedWidth(84)
        self.spin_exalted.valueChanged.connect(self._on_controls_changed)
        row1.addWidget(self.spin_exalted)

        lbl_dv = QtWidgets.QLabel("💎 디바인")
        lbl_dv.setStyleSheet("color: #CBD5E1; font-size: 10px; font-weight: bold; border: none;")
        row1.addWidget(lbl_dv)
        self.spin_divine = QtWidgets.QSpinBox()
        self.spin_divine.setRange(0, 9999)
        self.spin_divine.setValue(self._divine)
        self.spin_divine.setReadOnly(True)
        self.spin_divine.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spin_divine.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.spin_divine.setStyleSheet(
            "QSpinBox { background-color: #0F172A; color: #7DD3FC; border: 1px solid #334155; "
            "border-radius: 5px; padding: 2px 6px; font-weight: bold; font-size: 12px; }"
        )
        self.spin_divine.setToolTip("화폐 보관함을 열면 고해상도 스캔으로 자동 갱신됩니다")
        self.spin_divine.setMinimumWidth(78)
        self.spin_divine.setFixedWidth(78)
        self.spin_divine.valueChanged.connect(self._on_controls_changed)
        row1.addWidget(self.spin_divine)

        self.cmb_target_build = QtWidgets.QComboBox()
        self.combo_target_build = self.cmb_target_build
        for tb in FINAL_BUILD_TARGETS:
            self.cmb_target_build.addItem(tb["label"], tb["id"])
        idx_tb = next((i for i, tb in enumerate(FINAL_BUILD_TARGETS) if tb["id"] == self._target_build), 0)
        self.cmb_target_build.setCurrentIndex(idx_tb)
        self.cmb_target_build.currentIndexChanged.connect(self._on_controls_changed)
        row1.addWidget(self.cmb_target_build, 1)

        self.btn_scan_stash = QtWidgets.QPushButton("📸 스캔")
        self.btn_scan_stash.setFixedHeight(28)
        self.btn_scan_stash.setToolTip("POE2 화폐 보관함을 지금 스캔해 보유 커런시를 자동 갱신합니다.")
        self.btn_scan_stash.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_scan_stash.setStyleSheet(
            "QPushButton { background-color: #1B3049; color: #E0F2FE; border: 1px solid #38BDF8; "
            "border-radius: 5px; padding: 0 10px; font-weight: bold; font-size: 10px; } "
            "QPushButton:hover { background-color: #244061; }"
        )
        self.btn_scan_stash.clicked.connect(self._handle_scan_clicked)
        row1.addWidget(self.btn_scan_stash)
        outer.addWidget(top_card)

        # ── 3. 2순위(중간 · 11~12px): 5단계 진행 바 + 1줄 슬림 업그레이드 3개 ──
        self.roadmap_graph = _BuildRoadmapGraphWidget()
        self.roadmap_graph.setMinimumHeight(106)
        self.roadmap_graph.setMaximumHeight(116)
        self.roadmap_graph.stage_selected.connect(self._on_stage_clicked)
        outer.addWidget(self.roadmap_graph)

        self.lbl_list_header = QtWidgets.QLabel("📋 이번 단계 핵심 3개 (마우스 오버 = 상세 설명)")
        self.lbl_list_header.setStyleSheet("color: #A7F3D0; font-size: 12px; font-weight: bold;")
        outer.addWidget(self.lbl_list_header)

        self._upgrades_box = QtWidgets.QVBoxLayout()
        self._upgrades_box.setSpacing(6)
        outer.addLayout(self._upgrades_box)

        self.lbl_current_level_guide = QtWidgets.QLabel("")
        self.lbl_current_level_guide.setWordWrap(True)
        self.lbl_current_level_guide.setStyleSheet(
            "background-color: #0E1B2B; color: #BAE6FD; border: 1px solid #2A4B6C; "
            "border-radius: 7px; padding: 7px 10px; font-size: 11px; font-weight: bold;"
        )
        outer.addWidget(self.lbl_current_level_guide)

        # ── 4. 3순위(소형 · 9~10px + 기본 접힘): 상세 정보 토글 ──
        self.btn_toggle_details = QtWidgets.QPushButton("▶ 상세 정보 펼치기 (보유 화폐 내역 · 돈 아끼는 팁 · 선택 빌드 스킬/콤보)")
        self.btn_toggle_details.setCheckable(True)
        self.btn_toggle_details.setChecked(False)
        self.btn_toggle_details.setFixedHeight(30)
        self.btn_toggle_details.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_details.setStyleSheet(
            "QPushButton { background-color: #101826; color: #94A3B8; border: 1px solid #26364D; "
            "border-radius: 6px; padding: 0 10px; text-align: left; font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { color: #E2E8F0; border-color: #38BDF8; }"
        )
        self.btn_toggle_details.toggled.connect(self._on_details_toggled)
        outer.addWidget(self.btn_toggle_details)

        self.details_container = QtWidgets.QWidget()
        det_v = QtWidgets.QVBoxLayout(self.details_container)
        det_v.setContentsMargins(0, 2, 0, 0)
        det_v.setSpacing(8)

        self.lbl_scan_status = QtWidgets.QLabel("📸 화폐 보관함을 열면 전체 보유 화폐를 자동 스캔합니다.")
        self.lbl_scan_status.setStyleSheet("color: #93C5FD; font-size: 10px; border: none;")
        det_v.addWidget(self.lbl_scan_status)

        self.lbl_currency_breakdown = QtWidgets.QLabel("")
        self.lbl_currency_breakdown.setWordWrap(True)
        self.lbl_currency_breakdown.setStyleSheet(
            "background-color: #0B1522; color: #A7F3D0; border: 1px solid #1E3A52; "
            "border-radius: 6px; padding: 5px 8px; font-size: 10px;"
        )
        det_v.addWidget(self.lbl_currency_breakdown)

        self.lbl_caution_tip = QtWidgets.QLabel("")
        self.lbl_caution_tip.setWordWrap(True)
        self.lbl_caution_tip.setStyleSheet(
            "background-color: #2A1B0A; color: #FDBA74; border: 1px solid #B45309; "
            "border-radius: 6px; padding: 5px 8px; font-size: 10px; font-weight: bold;"
        )
        det_v.addWidget(self.lbl_caution_tip)

        self.skill_rotation_card = QtWidgets.QFrame()
        self.skill_rotation_card.setStyleSheet(
            "QFrame { background-color: #101A2B; border: 1px solid #2A3F5B; border-radius: 8px; }"
        )
        rot_v = QtWidgets.QVBoxLayout(self.skill_rotation_card)
        rot_v.setContentsMargins(10, 8, 10, 8)
        rot_v.setSpacing(6)

        self.lbl_rotation_title = QtWidgets.QLabel("")
        self.lbl_rotation_title.setWordWrap(True)
        self.lbl_rotation_title.setStyleSheet(
            "color: #F8FAFC; font-size: 11px; font-weight: bold; border: none;"
        )
        rot_v.addWidget(self.lbl_rotation_title)

        self.lbl_rotation_skills = QtWidgets.QLabel("")
        self.lbl_rotation_skills.setWordWrap(True)
        self.lbl_rotation_skills.setStyleSheet(
            "background-color: #0B1320; color: #E2E8F0; border: 1px solid #1E293B; "
            "border-radius: 5px; padding: 6px 8px; font-size: 10px;"
        )
        rot_v.addWidget(self.lbl_rotation_skills)

        self.lbl_rotation_auras = QtWidgets.QLabel("")
        self.lbl_rotation_auras.setWordWrap(True)
        self.lbl_rotation_auras.setStyleSheet(
            "background-color: #0E1F2F; color: #7DD3FC; border: 1px solid #1E3A5F; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10px; font-weight: bold;"
        )
        rot_v.addWidget(self.lbl_rotation_auras)

        self.lbl_rotation_mapping = QtWidgets.QLabel("")
        self.lbl_rotation_mapping.setWordWrap(True)
        self.lbl_rotation_mapping.setStyleSheet(
            "background-color: #0F291E; color: #86EFAC; border: 1px solid #15803D; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10px; font-weight: bold;"
        )
        rot_v.addWidget(self.lbl_rotation_mapping)

        self.lbl_rotation_boss = QtWidgets.QLabel("")
        self.lbl_rotation_boss.setWordWrap(True)
        self.lbl_rotation_boss.setStyleSheet(
            "background-color: #2A1618; color: #FCA5A5; border: 1px solid #B91C1C; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10px; font-weight: bold;"
        )
        rot_v.addWidget(self.lbl_rotation_boss)

        det_v.addWidget(self.skill_rotation_card)
        self.details_container.setVisible(False)
        outer.addWidget(self.details_container)
        outer.addStretch(1)

        self._refresh_ui()

    def _on_details_toggled(self, checked: bool) -> None:
        self.details_container.setVisible(bool(checked))
        self.btn_toggle_details.setText(
            "▼ 상세 정보 접기 (보유 화폐 내역 · 돈 아끼는 팁 · 선택 빌드 스킬/콤보)"
            if checked
            else "▶ 상세 정보 펼치기 (보유 화폐 내역 · 돈 아끼는 팁 · 선택 빌드 스킬/콤보)"
        )

    def _handle_hero_action_clicked(self) -> None:
        if self._hero_upgrade is not None and (self._hero_upgrade.get("slot") or self._hero_upgrade.get("query")):
            self._open_upgrade_trade(self._hero_upgrade)
        else:
            self._handle_scan_clicked()

    def _handle_scan_clicked(self) -> None:
        self.lbl_scan_status.setText("📸 POE2 화폐 보관함 스캔 중...")
        if callable(self._on_scan_stash_requested):
            self._on_scan_stash_requested()

    def _on_controls_changed(self) -> None:
        self._exalted = int(self.spin_exalted.value())
        self._divine = int(self.spin_divine.value())
        tb_id = str(self.cmb_target_build.currentData() or FINAL_BUILD_TARGETS[0]["id"])
        self._target_build = tb_id
        self._refresh_ui()
        if callable(self._on_state_changed):
            self._on_state_changed(self._exalted, self._divine, self._target_build)

    def _on_stage_clicked(self, idx: int) -> None:
        self._selected_stage_idx = idx
        self._refresh_ui()

    def update_state(
        self,
        level: Optional[int] = None,
        exalted: Optional[int] = None,
        divine: Optional[int] = None,
        target_build: Optional[str] = None,
        league: Optional[str] = None,
        currencies: Optional[Dict[str, Any]] = None,
        active_quests: Optional[Sequence[Dict[str, Any]]] = None,
        visited_zones: Optional[Sequence[str]] = None,
        completed_quest_steps: Optional[Sequence[str]] = None,
    ) -> None:
        if level is not None:
            self._level = max(1, int(level or 1))
            self._selected_stage_idx = None  # 레벨 변경 시 현재 단계로 자동 포커스
        if currencies is not None:
            self._currencies = dict(currencies)
        if active_quests is not None:
            self._active_quests = list(active_quests)
        if visited_zones is not None:
            self._visited_zones = list(visited_zones)
        if completed_quest_steps is not None:
            self._completed_quest_steps = list(completed_quest_steps)
        if exalted is not None:
            self._exalted = max(0, int(exalted or 0))
            self.spin_exalted.blockSignals(True)
            self.spin_exalted.setValue(self._exalted)
            self.spin_exalted.blockSignals(False)
        if divine is not None:
            self._divine = max(0, int(divine or 0))
            self.spin_divine.blockSignals(True)
            self.spin_divine.setValue(self._divine)
            self.spin_divine.blockSignals(False)
        if target_build and target_build in _FINAL_BUILD_MAP:
            self._target_build = target_build
            idx_tb = next((i for i, tb in enumerate(FINAL_BUILD_TARGETS) if tb["id"] == target_build), 0)
            self.cmb_target_build.blockSignals(True)
            self.cmb_target_build.setCurrentIndex(idx_tb)
            self.cmb_target_build.blockSignals(False)
        if league is not None:
            self._league = (league or "").strip()
        self._refresh_ui()

    def update_currency(
        self,
        exalted: int,
        divine: int,
        source: str = "보관함 자동 인식",
        currencies: Optional[Dict[str, Any]] = None,
    ) -> None:
        """보관함 자동 스캔 또는 수동 스캔 결과를 반영해 스핀박스·총 재산·진행 바·상태 라벨을 즉시 갱신합니다."""
        from datetime import datetime

        self.update_state(exalted=exalted, divine=divine, currencies=currencies)
        now_hms = datetime.now().strftime("%H:%M:%S")
        tot_ex = float(self._rec.get("total_ex", 0.0))
        self.lbl_scan_status.setText(
            f"📸 보관함 자동 갱신 (엑잘 {self._exalted} · 디바인 {self._divine} · 총 ≈ {tot_ex:.1f} 엑잘 · {now_hms} · {source})"
        )

    @staticmethod
    def _clear_layout(lay: QtWidgets.QLayout) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                InAppBuildRoadmapWidget._clear_layout(item.layout())

    def _open_upgrade_trade(self, upgrade: Dict[str, Any]) -> None:
        slot = str(upgrade.get("slot") or "").strip()
        unique_name = str(upgrade.get("unique_name") or "").strip()
        lg = self._league or _TRADE_DEFAULT_LEAGUE
        url = ""
        if slot:
            try:
                url = resolve_slot_trade_url(
                    slot,
                    level=self._level,
                    recommended_unique=unique_name,
                    league=lg,
                )
            except Exception:
                url = ""
        if not url:
            q_txt = str(upgrade.get("query") or unique_name or upgrade.get("title") or "").strip()
            lq = urllib.parse.quote(lg, safe="")
            payload = {"query": {"status": {"option": "securable"}, "term": q_txt}, "sort": {"price": "asc"}}
            try:
                req = urllib.request.Request(
                    f"{_KAKAO_TRADE_API_SEARCH_BASE}/{lq}",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "Poe2GuideOverlay/1.0"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                sid = str((data or {}).get("id") or "").strip()
                if sid:
                    url = f"{_KAKAO_TRADE_BASE}/{lq}/{sid}"
            except Exception:
                url = ""
            if not url:
                q_str = urllib.parse.quote(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                url = f"{_KAKAO_TRADE_BASE}/{lq}?q={q_str}"
        try:
            self._on_open_trade_url(url)
        except Exception:
            try:
                open_trade_url_single_tab(url)
            except Exception:
                pass

    def _refresh_ui(self) -> None:
        rec = get_roadmap_recommendation(
            level=self._level,
            exalted=self._exalted,
            divine=self._divine,
            target_build=self._target_build,
            currencies=self._currencies,
            active_quests=self._active_quests,
            visited_zones=self._visited_zones,
            completed_quest_steps=self._completed_quest_steps,
        )
        self._rec = rec
        nw = rec.get("net_worth") or {}
        chip_txt = str(nw.get("chip_text") or "").strip()
        if chip_txt:
            self.lbl_currency_breakdown.setText(f"💼 보유 화폐 정리 내역: {chip_txt}")
            self.lbl_currency_breakdown.setVisible(True)
        else:
            self.lbl_currency_breakdown.setText("💼 보유 화폐 정리 내역: 엑잘/디바인을 입력하거나 화폐 보관함을 열어 스캔하세요.")
            self.lbl_currency_breakdown.setVisible(True)
        cur_idx = int(rec["current_stage_idx"])
        view_idx = cur_idx if self._selected_stage_idx is None else max(0, min(len(rec["stages"]) - 1, self._selected_stage_idx))
        cur_stage = rec["current_stage"]
        view_stage = rec["stages"][view_idx]

        self.lbl_level_badge.setText(f"Lv.{self._level}")
        self.lbl_stage_title.setText(f"🎯 지금 당장 할 일  ·  {cur_stage['short_title']} ({cur_stage['level_range']})")

        # 히어로 1줄 초간결 액션 + 큰 CTA 버튼 동기화
        paid_ups = [u for u in cur_stage["upgrades"] if int(u.get("cost_ex", 0)) > 0]
        aff_ups = [u for u in paid_ups if u.get("can_afford")]
        if aff_ups:
            top_u = aff_ups[0]
            self._hero_upgrade = top_u
            self.lbl_action_headline.setText(f"지금 바로: {top_u['title']} 구매 ({top_u['price_label']})")
            self.btn_hero_action.setText("🔍 거래소 바로 열기")
        else:
            self._hero_upgrade = None
            remain_ex = max(0, int(math.ceil(float(rec["save_target_ex"]) - float(rec["total_ex"]))))
            if remain_ex > 0:
                rem_txt = f"{max(1, int(math.ceil(remain_ex / 80.0)))} 디바인" if remain_ex >= 80 else f"{remain_ex} 엑잘"
                self.lbl_action_headline.setText(f"지금 할 일: {cur_stage['save_target_label']}까지 저축 ({rem_txt} 남음)")
            else:
                self.lbl_action_headline.setText(f"다음 단계 준비 완료! ({cur_stage['short_title']})")
            self.btn_hero_action.setText("📸 보관함 스캔")

        self.pb_save_progress.setValue(int(rec["save_progress_pct"]))
        self.lbl_save_target.setText(rec["save_target_text"])
        self.lbl_caution_tip.setText(f"⚠️ 돈 아끼는 팁: {cur_stage['caution_tip']}")
        self.roadmap_graph.set_stages(rec["stages"], selected_idx=view_idx)

        tag_view = "이번 단계 핵심 3개" if view_idx == cur_idx else f"미리보기 · {view_stage['short_title']}"
        self.lbl_list_header.setText(f"📋 {tag_view} (마우스 오버 = 상세 설명)")

        self._clear_layout(self._upgrades_box)
        self.upgrade_cards.clear()
        for up in view_stage["upgrades"]:
            card = QtWidgets.QFrame()
            is_done = bool(up.get("completed", False))
            can_buy = bool(up.get("can_afford", False))
            b_col = "#334155" if is_done else ("#16A34A" if can_buy else "#2B3B52")
            bg_col = "#0C151F" if is_done else "#101826"
            card.setStyleSheet(
                f"QFrame {{ background-color: {bg_col}; border: 1px solid {b_col}; border-radius: 7px; }}"
            )
            card.setToolTip(f"{up['title']} ({up['price_label']})\n• {up['desc']}\n• 상태: {up['shortfall_text']}")
            c_lay = QtWidgets.QHBoxLayout(card)
            c_lay.setContentsMargins(10, 7, 10, 7)
            c_lay.setSpacing(8)

            lbl_pri = QtWidgets.QLabel("✅ 완료" if is_done else f"[{up['priority']}]")
            lbl_pri.setStyleSheet(
                (
                    "background-color: #0F291E; color: #86EFAC; border-radius: 4px; padding: 2px 6px; "
                    "font-size: 10px; font-weight: bold;"
                )
                if is_done
                else (
                    "background-color: #1B3049; color: #7DD3FC; border-radius: 4px; padding: 2px 6px; "
                    "font-size: 10px; font-weight: bold;"
                )
            )
            c_lay.addWidget(lbl_pri)

            lbl_t = QtWidgets.QLabel(str(up["title"]))
            lbl_t.setStyleSheet(
                "color: #94A3B8; font-size: 12px; font-weight: normal; text-decoration: line-through; border: none;"
                if is_done
                else "color: #F8FAFC; font-size: 12px; font-weight: bold; border: none;"
            )
            c_lay.addWidget(lbl_t, 1)

            lbl_pr = QtWidgets.QLabel(str(up["price_label"]))
            lbl_pr.setStyleSheet("color: #FCD34D; font-size: 11px; font-weight: bold; border: none;")
            c_lay.addWidget(lbl_pr)

            lbl_aff = QtWidgets.QLabel(str(up["shortfall_text"]))
            aff_css = (
                "background-color: #0F291E; color: #86EFAC; border: 1px solid #22C55E;"
                if is_done
                else (
                    "background-color: #0F291E; color: #4ADE80; border: 1px solid #16A34A;"
                    if can_buy
                    else "background-color: #1E293B; color: #CBD5E1; border: 1px solid #475569;"
                )
            )
            lbl_aff.setStyleSheet(f"{aff_css} border-radius: 4px; padding: 2px 7px; font-size: 10px; font-weight: bold;")
            c_lay.addWidget(lbl_aff)

            if up.get("slot") or up.get("query"):
                btn_tr = QtWidgets.QPushButton("🔍 거래소")
                btn_tr.setFixedHeight(26)
                btn_tr.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                btn_tr.setStyleSheet(
                    "QPushButton { background-color: #162B42; color: #BAE6FD; border: 1px solid #38BDF8; "
                    "border-radius: 5px; padding: 0 9px; font-weight: bold; font-size: 10px; } "
                    "QPushButton:hover { background-color: #214164; }"
                )
                btn_tr.clicked.connect(lambda _=False, _u=up: self._open_upgrade_trade(_u))
                c_lay.addWidget(btn_tr)

            self._upgrades_box.addWidget(card)
            self.upgrade_cards.append(card)

        cur_derived = derive_default_deadeye_skills(self._level)
        if self._level < 80:
            self.lbl_current_level_guide.setText(
                f"현재 Lv.{self._level} ({cur_derived['stage_range']}) 기준 운용: "
                f"{cur_derived['short_summary']}\n"
                f"{cur_derived['combo_guide']}"
            )
        else:
            self.lbl_current_level_guide.setText(
                f"현재 Lv.{self._level} ({cur_derived['stage_range']}) 엔드게임 운용: "
                f"{cur_derived['short_summary']}\n"
                f"{cur_derived['combo_guide']}"
            )

        rot = get_target_build_skill_guide(self._target_build)
        self.lbl_rotation_title.setText(f"목표 최종 빌드 (Lv.80+ 참고): {rot['title']}")
        skills_lines = "\n".join(f"• {s}" for s in rot["active_skills"])
        self.lbl_rotation_skills.setText(f"🎯 목표 최종 빌드 액티브 스킬과 보조 젬\n{skills_lines}")
        self.lbl_rotation_auras.setText(f"💠 정신력 오라 (자동 발동): {rot['spirit_auras']}")
        self.lbl_rotation_mapping.setText(f"🗺️ {rot['mapping_howto']}")
        self.lbl_rotation_boss.setText(f"💀 {rot['boss_howto']}")
