"""POE2 거래소 실시간 시세 조회 모듈 (api.poe2scout.com + 공식 거래소 링크).

- 카카오게임즈 한글/영문 Ctrl+C 아이템명 지원
- 메모리 TTL 캐시(기본 10분) + 타임아웃(기본 3초)으로 UI 블로킹 방지
- 네트워크 오류 시 크래시 없이 공식 거래소 검색 URL과 안전 안내 반환
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

API_BASE = "https://api.poe2scout.com"
TRADE_BASE = "https://www.pathofexile.com/trade2/search/poe2"
DEFAULT_LEAGUE = "Conquerors of Wraeclast"
DEFAULT_USER_AGENT = "poe2-overlay-guide/1.0 (local desktop overlay)"

# 카카오 POE2 한글 <-> 영문 주요 고유 아이템 & 화폐 매핑
KO_TO_EN_UNIQUES: Dict[str, str] = {
    "히리의 진노": "Hyrri's Ire",
    "헤드헌터": "Headhunter",
    "머리사냥꾼": "Headhunter",
    "열기 전율": "Heatshiver",
    "카디로의 도박": "Cadiro's Gambit",
    "인제뉴이티": "Ingenuity",
    "기발함": "Ingenuity",
    "독창성": "Ingenuity",
    "위도우헤일": "Widowhail",
    "과부의 우박": "Widowhail",
    "어둠에 맞서": "Against the Darkness",
    "우물의 심장": "Heart of the Well",
    "신념의 프리즘": "Prism of Belief",
    "겨울의 손아귀": "Grip of Winter",
    "지혜와 행동의 손": "Hand of Wisdom and Action",
    "폴시르켈른": "Polcirkeln",
    "꿈의 조각": "Dream Fragments",
    "아스트라멘티스": "Astramentis",
    "별의 보석": "Astramentis",
    "도둑의 고통": "Thief's Torment",
    "벤토의 도박": "Ventor's Gamble",
    "마법사의 피": "Mageblood",
    "죽음의 하프": "Death's Harp",
    "퀼 레인": "Quill Rain",
}

KO_TO_EN_CURRENCIES: Dict[str, str] = {
    "신성한 오브": "Divine Orb",
    "고귀한 오브": "Exalted Orb",
    "엑잘티드 오브": "Exalted Orb",
    "카오스 오브": "Chaos Orb",
    "칼란드라의 거울": "Mirror of Kalandra",
    "거울": "Mirror of Kalandra",
    "바알 오브": "Vaal Orb",
    "연금술의 오브": "Orb of Alchemy",
    "제왕의 오브": "Regal Orb",
    "소멸의 오브": "Orb of Annulment",
    "기회의 오브": "Orb of Chance",
    "분열의 오브": "Fracturing Orb",
    "변화의 오브": "Orb of Transmutation",
    "확장의 오브": "Orb of Augmentation",
    "완벽한 쥬얼러 오브": "Perfect Jeweller's Orb",
    "상급 쥬얼러 오브": "Greater Jeweller's Orb",
    "하급 쥬얼러 오브": "Lesser Jeweller's Orb",
    "히네코라의 자물쇠": "Hinekora's Lock",
    "대장장이의 숫돌": "Blacksmith's Whetstone",
    "방어구 장인의 고철": "Armourer's Scrap",
    "아르티피서 오브": "Artificer's Orb",
    "장인의 오브": "Artificer's Orb",
    "세공사의 프리즘": "Gemcutter's Prism",
    "유리직공의 방울": "Glassblower's Bauble",
    "신비학자의 식각액": "Arcanist's Etcher",
}

KO_TO_EN_ALL: Dict[str, str] = {**KO_TO_EN_UNIQUES, **KO_TO_EN_CURRENCIES}
KO_TO_EN_PRICE_NAMES: Dict[str, str] = KO_TO_EN_ALL

SLOT_TO_UNIQUE_CATEGORIES: Dict[str, List[str]] = {
    "bow": ["weapon"],
    "weapon": ["weapon"],
    "quiver": ["armour", "weapon", "accessory"],
    "helmet": ["armour"],
    "body": ["armour"],
    "gloves": ["armour"],
    "boots": ["armour"],
    "ring": ["accessory"],
    "amulet": ["accessory"],
    "belt": ["accessory"],
    "jewel": ["jewel"],
    "flask": ["flask"],
}

ALL_UNIQUE_CATEGORIES: List[str] = ["accessory", "armour", "weapon", "jewel", "flask"]


@dataclass
class PriceQuote:
    found: bool
    summary: str
    divine_value: Optional[float]
    exalt_value: Optional[float]
    source: str
    trade_url: str
    league: str


def _default_http_get_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def format_price_summary(
    exalt_value: Optional[float],
    divine_value: Optional[float],
) -> str:
    """엑잘/디바인 가격을 읽기 쉬운 한글 요약 문자열로 변환."""
    if exalt_value is None and divine_value is None:
        return "시세 정보 없음"
    if divine_value is not None and divine_value >= 1.0:
        div_str = f"{divine_value:,.1f}" if divine_value < 100 else f"{divine_value:,.0f}"
        if exalt_value is not None:
            return f"약 {div_str} 디바인 (≈ {exalt_value:,.0f} 엑잘)"
        return f"약 {div_str} 디바인"
    if exalt_value is not None:
        if exalt_value >= 10:
            return f"약 {exalt_value:,.0f} 엑잘"
        return f"약 {exalt_value:.1f} 엑잘"
    return f"약 {divine_value:.2f} 디바인"


class TradePriceClient:
    """POE2 실시간 시세 조회 클라이언트 (스레드 안전, TTL 캐시 내장)."""

    def __init__(
        self,
        timeout: float = 3.0,
        cache_ttl: float = 600.0,
        default_league: str = DEFAULT_LEAGUE,
        fetcher: Optional[Callable[[str, float], Any]] = None,
    ) -> None:
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.default_league = default_league
        self._fetcher = fetcher or _default_http_get_json
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Any]] = {}

    def _cache_get(self, key: str) -> Tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                expires_at, value = entry
                if now < expires_at:
                    return True, value
                self._cache.pop(key, None)
        return False, None

    def _cache_set(self, key: str, value: Any) -> None:
        with self._lock:
            self._cache[key] = (time.monotonic() + self.cache_ttl, value)

    def translate_name(self, item_name: str) -> str:
        """한글 고유/화폐명을 영문명으로 변환 (매핑 없으면 원문 유지)."""
        cleaned = (item_name or "").strip()
        if not cleaned:
            return ""
        if cleaned in KO_TO_EN_ALL:
            return KO_TO_EN_ALL[cleaned]
        # 앞줄/부분 매칭 지원 (예: "히리의 진노\n가죽 갑옷" 또는 접두 공백)
        first_line = cleaned.splitlines()[0].strip()
        if first_line in KO_TO_EN_ALL:
            return KO_TO_EN_ALL[first_line]
        for ko, en in KO_TO_EN_ALL.items():
            if ko in first_line:
                return en
        return first_line

    def get_current_league_info(self) -> Tuple[str, Optional[float]]:
        """최신 POE2 소프트코어 리그명과 1디바인당 엑잘 시세 조회."""
        hit, cached = self._cache_get("league_info")
        if hit:
            return cached

        try:
            leagues = self._fetcher(f"{API_BASE}/poe2/Leagues", self.timeout)
            if isinstance(leagues, list) and leagues:
                current = [l for l in leagues if isinstance(l, dict) and l.get("IsCurrent")]
                pool = current or [l for l in leagues if isinstance(l, dict)]
                chosen = next(
                    (l for l in pool if not str(l.get("Value", "")).startswith("HC ")),
                    pool[0],
                )
                league_name = str(chosen.get("Value") or self.default_league)
                div_price = chosen.get("DivinePrice")
                div_float = float(div_price) if isinstance(div_price, (int, float)) and div_price > 0 else None
                result = (league_name, div_float)
                self._cache_set("league_info", result)
                return result
        except Exception:
            pass

        return (self.default_league, None)

    def build_trade_url(
        self,
        item_name: str,
        rarity: str = "",
        league: Optional[str] = None,
    ) -> str:
        """클릭 시 POE2 공식 거래소 해당 아이템 검색 페이지로 이동하는 URL 생성."""
        lg = league or self.default_league
        league_seg = urllib.parse.quote(lg, safe="")
        base_url = f"{TRADE_BASE}/{league_seg}"

        en_name = self.translate_name(item_name)
        if not en_name:
            return base_url

        rarity_low = (rarity or "").strip().lower()
        is_unique = rarity_low in ("고유", "unique") or en_name in KO_TO_EN_UNIQUES.values()
        is_currency = rarity_low in ("화폐", "currency") or en_name in KO_TO_EN_CURRENCIES.values()

        if is_unique:
            payload = {"query": {"name": en_name, "status": {"option": "online"}}}
        elif is_currency:
            payload = {"query": {"type": en_name, "status": {"option": "online"}}}
        else:
            # 레어/마법/일반 아이템은 이름 검색 대신 기본 거래소 검색(또는 타입 검색) 연결
            payload = {"query": {"term": en_name, "status": {"option": "online"}}}

        q_param = urllib.parse.quote(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return f"{base_url}?q={q_param}"

    def _get_currency_table(self, league: str) -> List[Dict[str, Any]]:
        cache_key = f"currency_table:{league}"
        hit, cached = self._cache_get(cache_key)
        if hit:
            return cached

        lq = urllib.parse.quote(league, safe="")
        url = f"{API_BASE}/poe2/Leagues/{lq}/Currencies/ByCategory?category=currency&perPage=100"
        data = self._fetcher(url, self.timeout)
        items = data.get("Items", []) if isinstance(data, dict) else []
        self._cache_set(cache_key, items)
        return items

    def _search_unique(
        self,
        league: str,
        en_name: str,
        slot_key: str,
    ) -> Optional[Dict[str, Any]]:
        cache_key = f"unique:{league}:{en_name.lower()}"
        hit, cached = self._cache_get(cache_key)
        if hit:
            return cached

        lq = urllib.parse.quote(league, safe="")
        sq = urllib.parse.quote(en_name, safe="")

        preferred = SLOT_TO_UNIQUE_CATEGORIES.get((slot_key or "").strip().lower(), [])
        categories = list(dict.fromkeys(preferred + ALL_UNIQUE_CATEGORIES))

        best_match: Optional[Dict[str, Any]] = None
        target_low = en_name.lower()

        for cat in categories:
            url = (
                f"{API_BASE}/poe2/Leagues/{lq}/Uniques/ByCategory"
                f"?category={urllib.parse.quote(cat, safe='')}&search={sq}&perPage=5"
            )
            data = self._fetcher(url, self.timeout)
            items = data.get("Items", []) if isinstance(data, dict) else []
            for item in items:
                name = str(item.get("Name") or item.get("Text") or "").strip()
                if name.lower() == target_low:
                    self._cache_set(cache_key, item)
                    return item
                if target_low in name.lower() and best_match is None:
                    best_match = item
            if best_match is not None:
                self._cache_set(cache_key, best_match)
                return best_match

        return None

    def lookup(
        self,
        item_name: str,
        rarity: str = "",
        item_class: str = "",
        slot_key: str = "",
        raw_text: str = "",
    ) -> PriceQuote:
        """아이템 시세 조회 메인 진입점 (예외 미발생 보장)."""
        league, divine_rate = self.get_current_league_info()
        trade_url = self.build_trade_url(item_name, rarity=rarity, league=league)

        en_name = self.translate_name(item_name)
        if not en_name:
            return PriceQuote(
                found=False,
                summary="아이템 이름을 인식하지 못했습니다",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        rarity_low = (rarity or "").strip().lower()
        class_low = (item_class or "").strip().lower()

        # 1) 일반/마법/희귀 장비: 원문(raw_text)이 있으면 공식 거래소(api/trade2) 유사 매물 실시간 조회
        if rarity_low in ("희귀", "rare", "마법", "magic", "일반", "normal"):
            if (raw_text or "").strip():
                try:
                    import rare_trade_search

                    rare_res = rare_trade_search.fetch_rare_trade_price(
                        raw_text,
                        slot=slot_key,
                        league=league,
                        divine_rate=divine_rate,
                    )
                    if rare_res.get("found"):
                        return PriceQuote(
                            found=True,
                            summary=str(rare_res.get("summary") or ""),
                            divine_value=rare_res.get("divine_value"),
                            exalt_value=rare_res.get("exalted_value"),
                            source=str(rare_res.get("source") or "official_trade2"),
                            trade_url=str(rare_res.get("trade_url") or trade_url),
                            league=str(rare_res.get("league") or league),
                        )
                except Exception:
                    pass
            return PriceQuote(
                found=False,
                summary="희귀/일반 장비는 옵션별 시세 상이 (위 빌드 점수·장착 비교 참고)",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        is_currency = (
            rarity_low in ("화폐", "currency")
            or "화폐" in class_low
            or "currency" in class_low
            or en_name in KO_TO_EN_CURRENCIES.values()
        )

        # 2) 화폐 시세 조회
        if is_currency:
            if en_name.lower() == "exalted orb":
                div_val = round(1.0 / divine_rate, 4) if divine_rate else None
                return PriceQuote(
                    found=True,
                    summary="1.0 엑잘 (기준 화폐)",
                    divine_value=div_val,
                    exalt_value=1.0,
                    source="poe2scout 실시간",
                    trade_url=trade_url,
                    league=league,
                )
            try:
                items = self._get_currency_table(league)
                target_low = en_name.lower()
                matched = next(
                    (
                        it
                        for it in items
                        if str(it.get("Text", "")).strip().lower() == target_low
                    ),
                    None,
                )
                if matched is None:
                    matched = next(
                        (
                            it
                            for it in items
                            if target_low in str(it.get("Text", "")).strip().lower()
                        ),
                        None,
                    )
                if matched and isinstance(matched.get("CurrentPrice"), (int, float)):
                    ex_val = float(matched["CurrentPrice"])
                    div_val = (ex_val / divine_rate) if divine_rate else None
                    if target_low == "divine orb":
                        div_val = 1.0
                    return PriceQuote(
                        found=True,
                        summary=format_price_summary(ex_val, div_val),
                        divine_value=round(div_val, 2) if div_val is not None else None,
                        exalt_value=round(ex_val, 2),
                        source="poe2scout 실시간",
                        trade_url=trade_url,
                        league=league,
                    )
            except Exception:
                return PriceQuote(
                    found=False,
                    summary="실시간 시세 조회 실패 — 공식 거래소에서 확인",
                    divine_value=None,
                    exalt_value=None,
                    source="공식 거래소 링크",
                    trade_url=trade_url,
                    league=league,
                )

        # 3) 고유 아이템 시세 조회 (희귀도가 비어있는 일반 장비는 옵션별 시세 상이로 안내)
        is_unique = rarity_low in ("고유", "unique") or en_name in KO_TO_EN_UNIQUES.values()
        if not is_unique and slot_key in SLOT_TO_UNIQUE_CATEGORIES:
            return PriceQuote(
                found=False,
                summary="희귀/일반 장비는 옵션별 시세 상이 (위 빌드 점수·장착 비교 참고)",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        try:
            matched_unique = self._search_unique(league, en_name, slot_key=slot_key)
            if matched_unique and isinstance(matched_unique.get("CurrentPrice"), (int, float)):
                ex_val = float(matched_unique["CurrentPrice"])
                div_val = (ex_val / divine_rate) if divine_rate else None
                return PriceQuote(
                    found=True,
                    summary=format_price_summary(ex_val, div_val),
                    divine_value=round(div_val, 2) if div_val is not None else None,
                    exalt_value=round(ex_val, 2),
                    source="poe2scout 실시간",
                    trade_url=trade_url,
                    league=league,
                )
        except Exception:
            return PriceQuote(
                found=False,
                summary="실시간 시세 조회 실패 — 공식 거래소에서 확인",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        return PriceQuote(
            found=False,
            summary="시세 데이터 미등록 — 공식 거래소에서 직접 확인",
            divine_value=None,
            exalt_value=None,
            source="공식 거래소 링크",
            trade_url=trade_url,
            league=league,
        )
