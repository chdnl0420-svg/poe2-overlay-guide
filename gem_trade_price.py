"""POE2 스킬젬·보조젬·정신력젬·메타젬·미가공젬 공식 거래소(api/trade2) 실시간 시세 조회 모듈.

- 외부 라이브러리 없이 Python 표준 라이브러리만 사용하며 PySide6 UI에 의존하지 않습니다.
- 한글 젬명 -> 영문 공식 거래소 타입명 3단계 변환:
  1) data/skill_gem_guide.json 의 name_ko / aliases -> name_en
  2) 미가공 젬 (Uncut Skill / Support / Spirit Gem)
  3) 내장 POE2 한글->영문 사전 + 공식 /api/trade2/data/items 정적 젬 카탈로그 검증/보정
- 매물이 0건이면 퀄리티 -> 홈·레벨 순으로 필터를 완화해 재검색해 "시세 미등록"을 최소화합니다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import statistics
import threading
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from gem_guide import _norm, load_skill_gem_guide, parse_gem_clipboard
from rare_trade_search import (
    DEFAULT_LEAGUE,
    TRADE2_API_BASE,
    TRADE2_WEB_BASE,
    _default_http_request,
    _format_amount,
    currency_to_ko,
)

# 미가공 젬 종류 -> 공식 거래소 영문 기본 타입명
UNCUT_KIND_TO_EN: Dict[str, str] = {
    "skill": "Uncut Skill Gem",
    "support": "Uncut Support Gem",
    "spirit": "Uncut Spirit Gem",
}

# POE2 패치로 영문 공식명이 바뀐 구 명칭(skill_gem_guide.json 별칭 등) -> 공식 거래소 최신 타입명
# 공식 거래소 API의 type 필드는 정확히 일치하지 않으면 HTTP 400을 반환하므로 사전에 보정합니다.
LEGACY_EN_TO_OFFICIAL_TRADE2: Dict[str, str] = {
    "martial tempo": "Rapid Attacks I",
    "rapid attacks": "Rapid Attacks I",
    "scattershot": "Multishot I",
    "multishot": "Multishot I",
    "primal armament": "Elemental Armament I",
    "elemental armament": "Elemental Armament I",
    "cold infusion": "Cold Attunement",
    "lightning infusion": "Lightning Attunement",
    "fire infusion": "Fire Attunement",
    "inspiration": "Efficiency I",
    "efficiency": "Efficiency I",
    "magnified effect": "Magnified Area I",
    "overcharge": "Overcharge",
    "supercritical": "Supercritical",
}

# skill_gem_guide.json 외 자주 거래되는 POE2 스킬/정신력/보조/메타 젬 한글 -> 영문 사전
BUILTIN_KO_TO_EN_GEMS: Dict[str, str] = {
    # 미가공 젬
    "미가공 스킬 젬": "Uncut Skill Gem",
    "미가공 보조 젬": "Uncut Support Gem",
    "미가공 정신력 젬": "Uncut Spirit Gem",
    # 주요 원소/주문/활/근접/소환 스킬 젬
    "화염구": "Fireball",
    "불꽃": "Spark",
    "혜성": "Comet",
    "얼음 벽": "Frost Wall",
    "서리 폭탄": "Frost Bomb",
    "얼음 회오리": "Frost Bomb",
    "화염 벽": "Flame Wall",
    "화염 폭풍": "Firestorm",
    "전기불꽃": "Arc",
    "번개 도관": "Lightning Conduit",
    "구체 번개": "Ball Lightning",
    "가스 화살": "Gas Arrow",
    "독성 성장": "Toxic Growth",
    "폭발 화살": "Explosive Shot",
    "냉기 파편": "Glacial Bolt",
    "폭풍 파도": "Storm Wave",
    "폭풍의 종": "Tempest Bell",
    "얼음 타격": "Ice Strike",
    "낙뢰": "Falling Thunder",
    "충격파 토템": "Shockwave Totem",
    "방패 돌진": "Shield Charge",
    "도약 강타": "Leap Slam",
    "대지 강타": "Earthshatter",
    "지진": "Earthquake",
    "파쇄": "Sunder",
    "회오리바람": "Whirlwind",
    "좀비 소환": "Raise Zombie",
    "해골 저격수": "Skeletal Sniper",
    "해골 방화범": "Skeletal Arsonist",
    "격노의 유령": "Raging Spirits",
    "전염": "Contagion",
    "정수 흡수": "Essence Drain",
    "뼈 감옥": "Bone Cage",
    "저격수의 징표": "Sniper's Mark",
    "전압의 징표": "Voltaic Mark",
    # 주요 정신력·메타 젬
    "대마법사": "Archmage",
    "점멸": "Blink",
    "동결 시 시전": "Cast on Freeze",
    "감전 시 시전": "Cast on Shock",
    "치명타 시 시전": "Cast on Critical",
    "점화 시 시전": "Cast on Ignite",
    "하수인 사망 시 시전": "Cast on Minion Death",
    "재의 전령": "Herald of Ash",
    "얼음의 전령": "Herald of Ice",
    "천둥의 전령": "Herald of Thunder",
    "역병의 전령": "Herald of Plague",
    "바람 무희": "Wind Dancer",
    "혼의 춤": "Ghost Dance",
    "전투 격분": "Combat Frenzy",
    "신성모독": "Blasphemy",
    "불굴의 의지": "Grim Feast",
    # 주요 보조 젬
    "빠른 공격 I": "Rapid Attacks I",
    "빠른 공격 II": "Rapid Attacks II",
    "다중 사격 I": "Multishot I",
    "다중 사격 II": "Multishot II",
    "원소 무장 I": "Elemental Armament I",
    "원소 무장 II": "Elemental Armament II",
    "효율 I": "Efficiency I",
    "냉기 조율": "Cold Attunement",
    "번개 조율": "Lightning Attunement",
    "화염 조율": "Fire Attunement",
    "원소 집중": "Elemental Focus",
    "집중 유지": "Concentrated Effect",
    "과증폭": "Overcharge",
    "초치명타": "Supercritical",
    "살을 에는 서리": "Biting Frost",
    "결빙": "Glaciation",
}

_BUILTIN_NORM_MAP: Dict[str, str] = {_norm(k): v for k, v in BUILTIN_KO_TO_EN_GEMS.items() if _norm(k)}


@dataclass
class GemTradeListing:
    amount: float
    currency: str
    currency_ko: str
    item_name: str = ""


@dataclass
class GemSearchCriteria:
    gem_name_en: str
    gem_name_ko: str
    is_uncut: bool = False
    uncut_kind: Optional[str] = None
    gem_level: Optional[int] = None
    quality: int = 0
    gem_sockets: Optional[int] = None
    corrupted: bool = False
    use_term_fallback: bool = False
    # 미가공 젬을 'Uncut Skill Gem (Level 19)' 대신 기본 type + gem_level 필터로 조회할 때 False로 전환
    use_uncut_level_in_type: bool = True


@dataclass
class GemTradeEstimate:
    """젬 거래소 시세 결과. PriceQuote(trade_price.py)와 호환되는 필드를 모두 제공합니다."""

    found: bool
    summary: str
    min_amount: Optional[float]
    median_amount: Optional[float]
    currency: str
    currency_ko: str
    total_count: int
    sample_count: int
    listings: List[GemTradeListing]
    trade_url: str
    league: str
    source: str = "공식 거래소"
    divine_value: Optional[float] = None
    exalt_value: Optional[float] = None
    applied_filters: List[str] = field(default_factory=list)
    resolved_name_en: str = ""
    error: str = ""


def _match_official_catalog(candidate_en: str, official_types: Optional[Iterable[str]]) -> str:
    """후보 영문 젬명을 공식 거래소 카탈로그(대소문자·티어 로마자 포함)와 대조해 정확한 타입명으로 보정합니다."""
    cand = (candidate_en or "").strip()
    if not cand:
        return ""

    # 1) 구 영문명 -> POE2 1.0 공식 영문명 우선 보정
    remapped = LEGACY_EN_TO_OFFICIAL_TRADE2.get(cand.lower(), cand)
    if not official_types:
        return remapped

    exact_map = {t.lower(): t for t in official_types if t}
    if remapped.lower() in exact_map:
        return exact_map[remapped.lower()]
    if cand.lower() in exact_map:
        return exact_map[cand.lower()]

    # 2) 티어 접미사(I/II) 자동 매칭: 예) 'Rapid Attacks' -> 'Rapid Attacks I'
    for suffix in (" i", " ii", " iii"):
        if (remapped.lower() + suffix) in exact_map:
            return exact_map[remapped.lower() + suffix]

    return remapped


def resolve_gem_name_en(
    gem_name: str,
    uncut_kind: Optional[str] = None,
    guide_path: Optional[Path] = None,
    official_types: Optional[Iterable[str]] = None,
) -> str:
    """한글/영문 젬명을 POE2 공식 거래소 영문 타입명으로 3단계 변환합니다."""
    # 2차(최우선 단축): 미가공 젬은 종류(skill/support/spirit)만으로 영문 공식명이 확정됨
    if uncut_kind and uncut_kind in UNCUT_KIND_TO_EN:
        return UNCUT_KIND_TO_EN[uncut_kind]

    raw = (gem_name or "").strip()
    if not raw:
        return ""

    # '(레벨 N)' / '(Level N)' 꼬리표 제거 후 비교
    cleaned = re.sub(r"\s*\((?:레벨|level)\s*[:.]?\s*\d+\)\s*", "", raw, flags=re.IGNORECASE).strip()
    norm_key = _norm(cleaned)

    # 1차: data/skill_gem_guide.json 의 name_ko / name_en / aliases 매칭
    guide = load_skill_gem_guide(guide_path)
    for g in guide.get("gems", []):
        name_en = str(g.get("name_en", "")).strip()
        if not name_en:
            continue
        candidates = [g.get("name_ko", ""), name_en] + list(g.get("aliases", []))
        for c in candidates:
            if _norm(str(c)) == norm_key:
                return _match_official_catalog(name_en, official_types)

    # 2차: 미가공 젬 키워드 텍스트 감지
    low = cleaned.lower()
    if "미가공" in cleaned or "uncut" in low:
        if "보조" in cleaned or "support" in low:
            return "Uncut Support Gem"
        if "정신력" in cleaned or "spirit" in low:
            return "Uncut Spirit Gem"
        return "Uncut Skill Gem"

    # 3차: 내장 POE2 한글->영문 사전
    if norm_key in _BUILTIN_NORM_MAP:
        return _match_official_catalog(_BUILTIN_NORM_MAP[norm_key], official_types)

    # 3차 보완: 입력 자체가 영문이면 카탈로그 대조 후 반환
    if re.search(r"[A-Za-z]", cleaned) and not re.search(r"[\uac00-\ud7a3]", cleaned):
        return _match_official_catalog(cleaned, official_types)

    return ""


def extract_gem_search_criteria(
    raw_text: str,
    gem_info: Optional[Dict[str, Any]] = None,
    guide_path: Optional[Path] = None,
    official_types: Optional[Iterable[str]] = None,
) -> Optional[GemSearchCriteria]:
    """Ctrl+C 젬 클립보드(또는 evaluate_gem_clipboard 결과)에서 거래소 검색 조건을 생성합니다."""
    parsed = parse_gem_clipboard(raw_text) if raw_text else None
    if parsed is None and not gem_info:
        return None

    src = parsed or {}
    info = gem_info or {}

    gem_name_ko = str(src.get("gem_name") or info.get("raw_gem_name") or info.get("gem_name") or "").strip()
    is_uncut = bool(src.get("is_uncut") if parsed is not None else info.get("is_uncut", False))
    uncut_kind = src.get("uncut_kind") if parsed is not None else info.get("uncut_kind")
    gem_level = src.get("gem_level") if parsed is not None else info.get("gem_level")
    quality = int(src.get("quality") if parsed is not None else (info.get("quality") or 0))
    gem_sockets = src.get("gem_sockets") if parsed is not None else info.get("gem_sockets")
    corrupted = bool(src.get("corrupted") if parsed is not None else info.get("corrupted", False))

    # 이미 gem_info에 name_en이 있으면 우선 보정, 없으면 3단계 매핑 수행
    hint_en = str(info.get("name_en") or "").strip()
    if is_uncut and uncut_kind in UNCUT_KIND_TO_EN:
        gem_name_en = UNCUT_KIND_TO_EN[uncut_kind]
    elif hint_en:
        gem_name_en = _match_official_catalog(hint_en, official_types)
    else:
        gem_name_en = resolve_gem_name_en(
            gem_name_ko,
            uncut_kind=uncut_kind,
            guide_path=guide_path,
            official_types=official_types,
        )

    use_term_fallback = not bool(gem_name_en)
    return GemSearchCriteria(
        gem_name_en=gem_name_en,
        gem_name_ko=gem_name_ko,
        is_uncut=is_uncut,
        uncut_kind=uncut_kind,
        gem_level=int(gem_level) if gem_level is not None else None,
        quality=max(0, quality),
        gem_sockets=int(gem_sockets) if gem_sockets is not None else None,
        corrupted=corrupted,
        use_term_fallback=use_term_fallback,
        use_uncut_level_in_type=True,
    )


def build_gem_trade2_payload(criteria: GemSearchCriteria) -> Dict[str, Any]:
    """GemSearchCriteria를 POE2 공식 거래소 POST /search/poe2/{league} JSON으로 변환합니다."""
    query: Dict[str, Any] = {
        "status": {"option": "online"},
    }
    type_filters: Dict[str, Any] = {}
    misc_filters: Dict[str, Any] = {}

    if criteria.is_uncut:
        base_en = criteria.gem_name_en or UNCUT_KIND_TO_EN.get(criteria.uncut_kind or "skill", "Uncut Skill Gem")
        # 실측(2026-12): 공식 POE2 거래소에서 미가공 젬은 'Uncut Skill Gem (Level 19)'처럼
        # 레벨이 type 문자열에 포함된 형태로 등록되어 있어야 매물이 정상 검색됩니다.
        if criteria.gem_level is not None and criteria.use_uncut_level_in_type:
            query["type"] = f"{base_en} (Level {criteria.gem_level})"
        else:
            query["type"] = base_en
            if criteria.gem_level is not None:
                misc_filters["gem_level"] = {"min": criteria.gem_level, "max": criteria.gem_level}
    else:
        if criteria.gem_name_en and not criteria.use_term_fallback:
            query["type"] = criteria.gem_name_en
        else:
            # 영문 타입명을 확정하지 못한 한글 젬은 term 자유 검색으로 안전 폴백합니다.
            query["term"] = criteria.gem_name_en or criteria.gem_name_ko

        # 가공된 젬 지능형 필터:
        # - quality는 공식 거래소 스키마상 type_filters.filters.quality 에 위치합니다.
        # - gem_level / gem_sockets 는 misc_filters.filters 에 위치합니다.
        if criteria.quality >= 15:
            type_filters["quality"] = {"min": criteria.quality}
        if criteria.gem_level is not None and criteria.gem_level >= 18:
            misc_filters["gem_level"] = {"min": criteria.gem_level}
        if criteria.gem_sockets is not None and criteria.gem_sockets >= 4:
            misc_filters["gem_sockets"] = {"min": criteria.gem_sockets}

    filters_obj: Dict[str, Any] = {}
    if type_filters:
        filters_obj["type_filters"] = {"filters": type_filters}
    if misc_filters:
        filters_obj["misc_filters"] = {"filters": misc_filters}
    if filters_obj:
        query["filters"] = filters_obj

    return {
        "query": query,
        "sort": {"price": "asc"},
    }


def _describe_applied_filters(criteria: GemSearchCriteria) -> List[str]:
    labels: List[str] = []
    if criteria.is_uncut:
        if criteria.gem_level is not None:
            labels.append(f"레벨 {criteria.gem_level}")
    else:
        if criteria.gem_level is not None and criteria.gem_level >= 18:
            labels.append(f"레벨 ≥ {criteria.gem_level}")
        if criteria.quality >= 15:
            labels.append(f"퀄리티 ≥ {criteria.quality}%")
        if criteria.gem_sockets is not None and criteria.gem_sockets >= 4:
            labels.append(f"홈 ≥ {criteria.gem_sockets}")
    return labels


class GemTradeSearcher:
    """POE2 공식 거래소 API(api/trade2)로 스킬/보조/정신력/메타/미가공 젬 시세를 조회합니다."""

    def __init__(
        self,
        timeout: float = 8.0,
        cache_ttl_sec: float = 300.0,
        league_ttl_sec: float = 3600.0,
        catalog_ttl_sec: float = 3600.0,
        http_request: Optional[Callable[[str, Optional[Dict[str, Any]], float], Any]] = None,
    ) -> None:
        self.timeout = float(timeout)
        self.cache_ttl_sec = float(cache_ttl_sec)
        self.league_ttl_sec = float(league_ttl_sec)
        self.catalog_ttl_sec = float(catalog_ttl_sec)
        self._http = http_request or _default_http_request
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, GemTradeEstimate]] = {}
        self._league_cache: Tuple[float, str] = (0.0, DEFAULT_LEAGUE)
        self._catalog_cache: Tuple[float, Set[str]] = (0.0, set())

    def get_active_league(self) -> str:
        """공식 거래소 /data/leagues에서 현재 POE2 메인 챌린지 리그명을 가져옵니다."""
        now = time.monotonic()
        with self._lock:
            ts, cached_league = self._league_cache
            if ts > 0 and (now - ts) < self.league_ttl_sec:
                return cached_league

        league = DEFAULT_LEAGUE
        try:
            data = self._http(f"{TRADE2_API_BASE}/data/leagues", None, self.timeout)
            entries = data.get("result") or []
            poe2_leagues = [
                str(x.get("id", "")).strip()
                for x in entries
                if isinstance(x, dict) and x.get("realm") == "poe2" and x.get("id")
            ]
            non_perm = [
                lg for lg in poe2_leagues
                if lg.lower() not in ("standard", "hardcore") and not lg.lower().startswith("hc ")
            ]
            if non_perm:
                league = non_perm[0]
            elif poe2_leagues:
                league = poe2_leagues[0]
        except Exception:
            league = DEFAULT_LEAGUE

        with self._lock:
            self._league_cache = (now, league)
        return league

    def get_official_gem_catalog(self) -> Set[str]:
        """공식 거래소 /data/items의 gem 카테고리 영문 타입 목록을 1시간 캐시해 반환합니다."""
        now = time.monotonic()
        with self._lock:
            ts, cached = self._catalog_cache
            if ts > 0 and (now - ts) < self.catalog_ttl_sec:
                return cached

        gem_types: Set[str] = set()
        try:
            data = self._http(f"{TRADE2_API_BASE}/data/items", None, self.timeout)
            for cat in data.get("result") or []:
                if isinstance(cat, dict) and cat.get("id") == "gem":
                    for entry in cat.get("entries") or []:
                        if isinstance(entry, dict) and entry.get("type"):
                            gem_types.add(str(entry["type"]).strip())
                    break
        except Exception:
            gem_types = set()

        with self._lock:
            self._catalog_cache = (now, gem_types)
        return gem_types

    def _run_search_and_fetch(
        self,
        criteria: GemSearchCriteria,
        league: str,
        max_listings: int,
    ) -> Tuple[str, int, List[GemTradeListing]]:
        payload = build_gem_trade2_payload(criteria)
        encoded_league = urllib.parse.quote(league, safe="")
        search_url = f"{TRADE2_API_BASE}/search/poe2/{encoded_league}"
        srch = self._http(search_url, payload, self.timeout)

        query_id = str(srch.get("id") or "")
        total = int(srch.get("total") or 0)
        result_ids = [str(x) for x in (srch.get("result") or [])[:max_listings] if x]

        if not result_ids or not query_id:
            return query_id, total, []

        fetch_url = (
            f"{TRADE2_API_BASE}/fetch/{','.join(result_ids)}"
            f"?query={urllib.parse.quote(query_id, safe='')}"
        )
        fetched = self._http(fetch_url, None, self.timeout)
        listings: List[GemTradeListing] = []
        for entry in fetched.get("result") or []:
            if not isinstance(entry, dict):
                continue
            price = (entry.get("listing") or {}).get("price")
            if not isinstance(price, dict):
                continue
            amount_raw = price.get("amount")
            currency = str(price.get("currency") or "").strip().lower()
            if amount_raw is None or not currency:
                continue
            try:
                amount = float(amount_raw)
            except (TypeError, ValueError):
                continue
            if amount <= 0:
                continue
            item_obj = entry.get("item") or {}
            item_name = str(item_obj.get("typeLine") or item_obj.get("name") or "").strip()
            listings.append(
                GemTradeListing(
                    amount=amount,
                    currency=currency,
                    currency_ko=currency_to_ko(currency),
                    item_name=item_name,
                )
            )
        return query_id, total, listings

    def _build_relaxation_plan(self, criteria: GemSearchCriteria) -> List[GemSearchCriteria]:
        """매물 0건 시 단계적으로 조건을 완화할 검색 후보 목록을 생성합니다."""
        plan: List[GemSearchCriteria] = [criteria]

        if criteria.is_uncut:
            if criteria.gem_level is not None:
                # 1단계 완화: 기본 type + misc_filters.gem_level
                plan.append(
                    GemSearchCriteria(
                        gem_name_en=criteria.gem_name_en,
                        gem_name_ko=criteria.gem_name_ko,
                        is_uncut=True,
                        uncut_kind=criteria.uncut_kind,
                        gem_level=criteria.gem_level,
                        use_uncut_level_in_type=False,
                    )
                )
                # 2단계 완화: 레벨 필터 없이 전체 미가공 젬
                plan.append(
                    GemSearchCriteria(
                        gem_name_en=criteria.gem_name_en,
                        gem_name_ko=criteria.gem_name_ko,
                        is_uncut=True,
                        uncut_kind=criteria.uncut_kind,
                        gem_level=None,
                        use_uncut_level_in_type=False,
                    )
                )
            return plan

        # 가공된 젬: 퀄리티 제거 -> 홈·레벨 모두 제거(기본 젬 시세)
        has_q = criteria.quality >= 15
        has_lv_or_sock = (criteria.gem_level is not None and criteria.gem_level >= 18) or (
            criteria.gem_sockets is not None and criteria.gem_sockets >= 4
        )
        if has_q:
            plan.append(
                GemSearchCriteria(
                    gem_name_en=criteria.gem_name_en,
                    gem_name_ko=criteria.gem_name_ko,
                    is_uncut=False,
                    gem_level=criteria.gem_level,
                    quality=0,
                    gem_sockets=criteria.gem_sockets,
                    corrupted=criteria.corrupted,
                    use_term_fallback=criteria.use_term_fallback,
                )
            )
        if has_lv_or_sock:
            plan.append(
                GemSearchCriteria(
                    gem_name_en=criteria.gem_name_en,
                    gem_name_ko=criteria.gem_name_ko,
                    is_uncut=False,
                    gem_level=None,
                    quality=0,
                    gem_sockets=None,
                    corrupted=False,
                    use_term_fallback=criteria.use_term_fallback,
                )
            )
        return plan

    def search_gem_price(
        self,
        raw_text: str,
        gem_info: Optional[Dict[str, Any]] = None,
        league: Optional[str] = None,
        max_listings: int = 5,
        guide_path: Optional[Path] = None,
    ) -> GemTradeEstimate:
        """젬 Ctrl+C 텍스트로 POE2 공식 거래소 실시간 매물 시세를 조회합니다."""
        active_league = (league or "").strip() or self.get_active_league()
        encoded_league = urllib.parse.quote(active_league, safe="")
        base_web_url = f"{TRADE2_WEB_BASE}/{encoded_league}"

        official_types = self.get_official_gem_catalog()
        criteria = extract_gem_search_criteria(
            raw_text,
            gem_info=gem_info,
            guide_path=guide_path,
            official_types=official_types,
        )
        if criteria is None:
            return GemTradeEstimate(
                found=False,
                summary="젬 정보를 판별할 수 없어 거래소 검색을 건너뛰었습니다.",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                error="not_a_gem",
            )

        cache_key = hashlib.sha1(
            json.dumps(
                {"league": active_league, "payload": build_gem_trade2_payload(criteria)},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and (now - cached[0]) < self.cache_ttl_sec:
                return cached[1]

        plan = self._build_relaxation_plan(criteria)
        applied_criteria = criteria
        query_id = ""
        total = 0
        listings: List[GemTradeListing] = []

        try:
            for idx, cand in enumerate(plan):
                try:
                    query_id, total, listings = self._run_search_and_fetch(
                        cand, active_league, max_listings=max_listings
                    )
                    applied_criteria = cand
                except urllib.error.HTTPError as e:
                    # HTTP 400 (Unknown item type 등): type 검색이 거절되면 term 검색으로 1회 안전 폴백
                    if e.code == 400 and not cand.use_term_fallback and not cand.is_uncut:
                        term_cand = GemSearchCriteria(
                            gem_name_en=cand.gem_name_en,
                            gem_name_ko=cand.gem_name_ko,
                            is_uncut=False,
                            gem_level=None,
                            quality=0,
                            gem_sockets=None,
                            use_term_fallback=True,
                        )
                        query_id, total, listings = self._run_search_and_fetch(
                            term_cand, active_league, max_listings=max_listings
                        )
                        applied_criteria = term_cand
                    else:
                        raise

                if total > 0 and listings:
                    break
                # 매물이 0건이면 다음 완화 조건으로 자동 재검색
                if idx + 1 < len(plan):
                    continue
        except urllib.error.HTTPError as e:
            err_msg = f"HTTP {e.code}"
            return GemTradeEstimate(
                found=False,
                summary=f"공식 거래소 조회 일시 제한 ({err_msg})",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                resolved_name_en=criteria.gem_name_en,
                error=err_msg,
            )
        except Exception as e:
            return GemTradeEstimate(
                found=False,
                summary="공식 거래소 연결 실패 (잠시 후 다시 시도)",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                resolved_name_en=criteria.gem_name_en,
                error=str(e),
            )

        trade_url = f"{base_web_url}/{query_id}" if query_id else base_web_url
        applied_labels = _describe_applied_filters(applied_criteria)

        if not listings:
            est = GemTradeEstimate(
                found=False,
                summary="매물 없음 (0건)",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=total,
                sample_count=0,
                listings=[],
                trade_url=trade_url,
                league=active_league,
                applied_filters=applied_labels,
                resolved_name_en=applied_criteria.gem_name_en,
            )
        else:
            min_listing = listings[0]
            mid_listing = listings[len(listings) // 2]
            same_curr = [x.amount for x in listings if x.currency == mid_listing.currency]
            med_amount = float(statistics.median(same_curr)) if same_curr else mid_listing.amount

            min_fmt = _format_amount(min_listing.amount)
            med_fmt = _format_amount(med_amount)
            if min_listing.currency == mid_listing.currency and min_fmt == med_fmt:
                summary = f"약 {min_fmt} {min_listing.currency_ko} (매물 {total:,}건)"
            elif min_listing.currency == mid_listing.currency:
                summary = f"약 {min_fmt}~{med_fmt} {min_listing.currency_ko} (매물 {total:,}건)"
            else:
                summary = (
                    f"최저 {min_fmt} {min_listing.currency_ko} · "
                    f"중앙 {med_fmt} {mid_listing.currency_ko} (매물 {total:,}건)"
                )

            exalt_val = round(min_listing.amount, 2) if min_listing.currency == "exalted" else None
            divine_val = round(min_listing.amount, 2) if min_listing.currency == "divine" else None

            est = GemTradeEstimate(
                found=True,
                summary=summary,
                min_amount=min_listing.amount,
                median_amount=med_amount,
                currency=min_listing.currency,
                currency_ko=min_listing.currency_ko,
                total_count=total,
                sample_count=len(listings),
                listings=listings,
                trade_url=trade_url,
                league=active_league,
                divine_value=divine_val,
                exalt_value=exalt_val,
                applied_filters=applied_labels,
                resolved_name_en=applied_criteria.gem_name_en,
            )

        with self._lock:
            self._cache[cache_key] = (now, est)
        return est


_SHARED_GEM_SEARCHER_LOCK = threading.Lock()
_SHARED_GEM_SEARCHER: Optional[GemTradeSearcher] = None


def _get_shared_gem_searcher() -> GemTradeSearcher:
    global _SHARED_GEM_SEARCHER
    with _SHARED_GEM_SEARCHER_LOCK:
        if _SHARED_GEM_SEARCHER is None:
            _SHARED_GEM_SEARCHER = GemTradeSearcher()
        return _SHARED_GEM_SEARCHER


def fetch_gem_trade_price(
    raw_text: str,
    gem_info: Optional[Dict[str, Any]] = None,
    league: Optional[str] = None,
    max_listings: int = 5,
    guide_path: Optional[Path] = None,
) -> GemTradeEstimate:
    """overlay_ui.py 연동용 젬 실시간 거래소 시세 조회 헬퍼."""
    return _get_shared_gem_searcher().search_gem_price(
        raw_text=raw_text,
        gem_info=gem_info,
        league=league,
        max_listings=max_listings,
        guide_path=guide_path,
    )
