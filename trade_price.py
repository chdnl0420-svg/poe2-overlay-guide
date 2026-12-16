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
TRADE_BASE = "https://poe2.kakaogames.com/trade/search/poe2"
KAKAO_TRADE_API_BASE = "https://poe2.kakaogames.com/api/trade"
KAKAO_CURRENCY_KO: Dict[str, str] = {
    "exalted": "엑잘티드",
    "divine": "신성한 오브",
    "chaos": "카오스",
    "regal": "제왕의 오브",
    "alch": "연금술의 오브",
    "aug": "확장의 오브",
    "transmute": "진화의 오브",
    "vaal": "바알 오브",
    "vaals": "바알 오브",
    "chance": "기회의 오브",
}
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
    "금테": "Goldrim",
    "방랑벽": "Wanderlust",
    "여우의 그늘": "Foxshade",
    "유령의 몸부림": "Ghostwrithe",
    "기둥의 우리": "Pillar of the Caged God",
    "검은 태양 문장": "Black Sun Crest",
    "영원의 시선": "The Everlasting Gaze",
    "심연의 눈": "Eye of Chayula",
    "천둥주먹": "Thunderfist",
    "서리숨결": "Frostbreath",
    "아츠리의 경멸": "Atziri's Disdain",
    "생명의 줄기": "Lifesprig",
    "붉은부리": "Redbeak",
    "은가지": "Silverbranch",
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
    # 룬 (Runes)
    "철 룬": "Iron Rune",
    "빙하 룬": "Glacial Rune",
    "폭풍 룬": "Storm Rune",
    "사막 룬": "Desert Rune",
    "영감의 룬": "Inspiration Rune",
    "육신의 룬": "Body Rune",
    "정신의 룬": "Mind Rune",
    "환생의 룬": "Rebirth Rune",
    "돌 룬": "Stone Rune",
    "시야의 룬": "Vision Rune",
    # 에센스 (Essences)
    "생명력의 에센스": "Essence of the Body",
    "마나의 에센스": "Essence of the Mind",
    "강화의 에센스": "Essence of Enhancement",
    "고통의 에센스": "Essence of Torment",
    "화염의 에센스": "Essence of Flames",
    "얼음의 에센스": "Essence of Ice",
    "전기의 에센스": "Essence of Electricity",
    "파멸의 에센스": "Essence of Ruin",
    "전투의 에센스": "Essence of Battle",
    "마법의 에센스": "Essence of Sorcery",
    "신속의 에센스": "Essence of Haste",
    "무한의 에센스": "Essence of the Infinite",
    # 영혼핵 (Soul Cores)
    "타카티의 영혼핵": "Soul Core of Tacati",
    "오필로티의 영혼핵": "Soul Core of Opiloti",
    "지콰니의 영혼핵": "Soul Core of Jiquani",
    "잘라틀의 영혼핵": "Soul Core of Zalatl",
    "시타콸로틀의 영혼핵": "Soul Core of Citaqualotl",
    "푸후아르테의 영혼핵": "Soul Core of Puhuarte",
    "짜폴로틀의 영혼핵": "Soul Core of Tzamoto",
    "초포텍의 영혼핵": "Soul Core of Xopec",
    "아즈카파의 영혼핵": "Soul Core of Azcapa",
    "토포탄테의 영혼핵": "Soul Core of Topotante",
    "퀴폴라틀의 영혼핵": "Soul Core of Quipolatl",
    "티카바의 영혼핵": "Soul Core of Ticaba",
    "아토모카의 영혼핵": "Soul Core of Atmohua",
    "촐로틀의 영혼핵": "Soul Core of Cholotl",
    "자모틀의 영혼핵": "Soul Core of Zantipi",
    # 증류된 감정 (Distilled Emotions)
    "증류된 분노": "Distilled Ire",
    "증류된 죄책감": "Distilled Guilt",
    "증류된 탐욕": "Distilled Greed",
    "증류된 편집증": "Distilled Paranoia",
    "증류된 시기심": "Distilled Envy",
    "증류된 혐오감": "Distilled Disgust",
    "증류된 절망": "Distilled Despair",
    "증류된 두려움": "Distilled Fear",
    "증류된 고통": "Distilled Suffering",
    "증류된 고립": "Distilled Isolation",
}

_NON_TRADEABLE_CLASS_KEYWORDS: Tuple[str, ...] = (
    "플라스크",
    "flask",
    "부적",
    "charm",
    "퀘스트",
    "quest",
)

_TRADEABLE_NORMAL_CLASS_KEYWORDS: Tuple[str, ...] = (
    "화폐",
    "currency",
    "소켓 가능",
    "socketable",
    "룬",
    "rune",
    "영혼핵",
    "soul core",
    "에센스",
    "essence",
    "징조",
    "omen",
    "경로석",
    "waystone",
    "서판",
    "tablet",
    "촉매",
    "catalyst",
    "증류",
    "distilled",
)


def is_non_tradeable_item(rarity: str = "", item_class: str = "") -> bool:
    """일반·마법 장비, 플라스크, 부적, 퀘스트 아이템 등 거래소 시세 조회 비대상인지 판별합니다."""
    rarity_low = (rarity or "").strip().lower()
    class_low = (item_class or "").strip().lower()
    if any(kw in class_low for kw in _NON_TRADEABLE_CLASS_KEYWORDS):
        return True
    if rarity_low in ("일반", "normal", "마법", "magic"):
        if any(kw in class_low for kw in _TRADEABLE_NORMAL_CLASS_KEYWORDS):
            return False
        return True
    return False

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
        trade2_http: Optional[Callable[[str, Optional[Dict[str, Any]], float], Any]] = None,
    ) -> None:
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.default_league = default_league
        self._fetcher = fetcher or _default_http_get_json
        if trade2_http is not None:
            self._trade2_http: Optional[Callable[[str, Optional[Dict[str, Any]], float], Any]] = trade2_http
        elif fetcher is None:
            # 실사용 환경에서는 poe2scout 누락 아이템을 공식 POE2 Trade2 API로 2차 조회
            from rare_trade_search import _default_http_request

            self._trade2_http = _default_http_request
        else:
            # 단위 테스트에서 fetcher만 모킹한 경우 의도치 않은 실네트워크 호출 방지
            self._trade2_http = None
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

    def _lookup_kakao_trade_live(
        self,
        item_name: str,
        base_type: str = "",
        rarity: str = "",
        league: str = "",
        divine_rate: Optional[float] = None,
    ) -> Optional[PriceQuote]:
        """한글 이름 그대로 카카오 POE2 공식 거래소 API를 조회해 실시간 최저가 시세를 반환합니다."""
        if self._trade2_http is None:
            return None
        clean_name = (item_name or "").splitlines()[0].strip() if item_name else ""
        if not clean_name:
            return None
        clean_league = (league or self.default_league).strip() or self.default_league
        rarity_low = (rarity or "").strip().lower()
        is_unique = rarity_low in ("고유", "unique")

        cache_key = f"kakao_live:{clean_league}:{int(is_unique)}:{clean_name.lower()}"
        hit, cached = self._cache_get(cache_key)
        if hit:
            return cached

        lq = urllib.parse.quote(clean_league, safe="")
        search_url = f"{KAKAO_TRADE_API_BASE}/search/poe2/{lq}"
        candidates: List[Dict[str, Any]] = []
        if is_unique:
            candidates.append(
                {"query": {"name": clean_name, "status": {"option": "online"}}, "sort": {"price": "asc"}}
            )
        candidates.append(
            {"query": {"term": clean_name, "status": {"option": "online"}}, "sort": {"price": "asc"}}
        )

        search_id = ""
        total = 0
        result_ids: List[str] = []
        for payload in candidates:
            try:
                srch = self._trade2_http(search_url, payload, max(self.timeout, 6.0))
                if isinstance(srch, dict):
                    sid = str(srch.get("id") or "")
                    tot = int(srch.get("total") or 0)
                    rids = [str(x) for x in (srch.get("result") or [])[:3] if x]
                    if tot > 0 and rids and sid:
                        search_id, total, result_ids = sid, tot, rids
                        break
            except Exception:
                continue

        if not search_id or not result_ids or total <= 0:
            self._cache_set(cache_key, None)
            return None

        try:
            fetch_url = (
                f"{KAKAO_TRADE_API_BASE}/fetch/{','.join(result_ids[:3])}"
                f"?query={urllib.parse.quote(search_id, safe='')}"
            )
            fetched = self._trade2_http(fetch_url, None, max(self.timeout, 6.0))
            best_price: Optional[Tuple[float, str]] = None
            for entry in (fetched.get("result") or []) if isinstance(fetched, dict) else []:
                if not isinstance(entry, dict):
                    continue
                price = (entry.get("listing") or {}).get("price")
                if not isinstance(price, dict):
                    continue
                amt_raw = price.get("amount")
                curr = str(price.get("currency") or "").strip().lower()
                if amt_raw is None or not curr:
                    continue
                try:
                    amt = float(amt_raw)
                except (TypeError, ValueError):
                    continue
                if amt > 0:
                    best_price = (amt, curr)
                    break

            if best_price is None:
                self._cache_set(cache_key, None)
                return None

            min_amt, min_curr = best_price
            from rare_trade_search import _format_amount, currency_to_ko

            amount_str = _format_amount(min_amt)
            cur_ko = KAKAO_CURRENCY_KO.get(min_curr, currency_to_ko(min_curr))
            ex_val: Optional[float] = None
            div_val: Optional[float] = None
            if min_curr == "divine":
                div_val = round(min_amt, 2)
                if divine_rate and divine_rate > 0:
                    ex_val = round(min_amt * divine_rate, 2)
            elif min_curr == "exalted":
                ex_val = round(min_amt, 2)
                if divine_rate and divine_rate > 0:
                    div_val = round(min_amt / divine_rate, 2)

            quote = PriceQuote(
                found=True,
                summary=f"최저 {amount_str} {cur_ko} (총 {total:,}건)",
                divine_value=div_val,
                exalt_value=ex_val,
                source="카카오 거래소 실시간",
                trade_url=f"https://poe2.kakaogames.com/trade/search/poe2/{lq}/{search_id}",
                league=clean_league,
            )
            self._cache_set(cache_key, quote)
            return quote
        except Exception:
            return None

    def _search_official_trade2(
        self,
        league: str,
        en_name: str,
        is_unique: bool,
        divine_rate: Optional[float],
    ) -> Optional[PriceQuote]:
        """poe2scout에 없는 고유·화폐·룬·에센스 등을 공식 POE2 Trade2 API로 2차 실시간 조회합니다."""
        if self._trade2_http is None or not en_name:
            return None

        cache_key = f"trade2_sec:{league}:{int(is_unique)}:{en_name.lower()}"
        hit, cached = self._cache_get(cache_key)
        if hit:
            return cached

        from rare_trade_search import TRADE2_API_BASE, _format_amount, currency_to_ko
        import statistics

        lq = urllib.parse.quote(league, safe="")
        search_url = f"{TRADE2_API_BASE}/search/poe2/{lq}"
        primary_query = (
            {"status": {"option": "online"}, "name": en_name}
            if is_unique
            else {"status": {"option": "online"}, "type": en_name}
        )
        candidates = [
            {"query": primary_query, "sort": {"price": "asc"}},
            {"query": {"status": {"option": "online"}, "term": en_name}, "sort": {"price": "asc"}},
        ]

        query_id = ""
        total = 0
        result_ids: List[str] = []
        for payload in candidates:
            try:
                srch = self._trade2_http(search_url, payload, max(self.timeout, 5.0))
                if isinstance(srch, dict):
                    query_id = str(srch.get("id") or "")
                    total = int(srch.get("total") or 0)
                    result_ids = [str(x) for x in (srch.get("result") or [])[:5] if x]
                    if result_ids and query_id:
                        break
            except Exception:
                continue

        if not result_ids or not query_id:
            self._cache_set(cache_key, None)
            return None

        try:
            fetch_url = (
                f"{TRADE2_API_BASE}/fetch/{','.join(result_ids)}"
                f"?query={urllib.parse.quote(query_id, safe='')}"
            )
            fetched = self._trade2_http(fetch_url, None, max(self.timeout, 5.0))
            prices: List[Tuple[float, str]] = []
            for entry in (fetched.get("result") or []) if isinstance(fetched, dict) else []:
                if not isinstance(entry, dict):
                    continue
                price = (entry.get("listing") or {}).get("price")
                if not isinstance(price, dict):
                    continue
                amt_raw = price.get("amount")
                curr = str(price.get("currency") or "").strip().lower()
                if amt_raw is None or not curr:
                    continue
                try:
                    amt = float(amt_raw)
                except (TypeError, ValueError):
                    continue
                if amt > 0:
                    prices.append((amt, curr))

            if not prices:
                self._cache_set(cache_key, None)
                return None

            min_amt, min_curr = prices[0]
            mid_amt, mid_curr = prices[len(prices) // 2]
            same_curr = [a for a, c in prices if c == mid_curr]
            med_amt = float(statistics.median(same_curr)) if same_curr else mid_amt

            min_ko = currency_to_ko(min_curr)
            mid_ko = currency_to_ko(mid_curr)
            min_fmt = _format_amount(min_amt)
            med_fmt = _format_amount(med_amt)
            if min_curr == mid_curr and min_fmt == med_fmt:
                summary = f"약 {min_fmt} {min_ko} (매물 {total:,}건)"
            elif min_curr == mid_curr:
                summary = f"약 {min_fmt}~{med_fmt} {min_ko} (매물 {total:,}건)"
            else:
                summary = f"최저 {min_fmt} {min_ko} · 중앙 {med_fmt} {mid_ko} (매물 {total:,}건)"

            ex_val: Optional[float] = None
            div_val: Optional[float] = None
            if min_curr == "divine":
                div_val = round(min_amt, 2)
                if divine_rate and divine_rate > 0:
                    ex_val = round(min_amt * divine_rate, 2)
            elif min_curr == "exalted":
                ex_val = round(min_amt, 2)
                if divine_rate and divine_rate > 0:
                    div_val = round(min_amt / divine_rate, 2)

            quote = PriceQuote(
                found=True,
                summary=summary,
                divine_value=div_val,
                exalt_value=ex_val,
                source="공식 거래소",
                trade_url=f"{TRADE_BASE}/{lq}/{query_id}",
                league=league,
            )
            self._cache_set(cache_key, quote)
            return quote
        except Exception:
            return None

    def lookup(
        self,
        item_name: str,
        rarity: str = "",
        item_class: str = "",
        slot_key: str = "",
        raw_text: str = "",
    ) -> PriceQuote:
        """아이템 시세 조회 메인 진입점 (예외 미발생 보장, '시세 데이터 미등록' 문구 미노출)."""
        rarity_low = (rarity or "").strip().lower()
        class_low = (item_class or "").strip().lower()

        # 0) 일반·마법 장비, 플라스크, 부적, 퀘스트 아이템은 거래소 시세 조회 비대상 -> 빈 요약 반환(UI 시세 줄 숨김)
        if is_non_tradeable_item(rarity=rarity, item_class=item_class):
            return PriceQuote(
                found=False,
                summary="",
                divine_value=None,
                exalt_value=None,
                source="거래 비대상",
                trade_url=f"{TRADE_BASE}/{urllib.parse.quote(self.default_league, safe='')}",
                league=self.default_league,
            )

        league, divine_rate = self.get_current_league_info()
        trade_url = self.build_trade_url(item_name, rarity=rarity, league=league)

        en_name = self.translate_name(item_name)
        if not en_name:
            return PriceQuote(
                found=False,
                summary="",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        # 1) 희귀 장비: 원문(raw_text)이 있으면 공식 거래소(api/trade2) 유사 매물 실시간 조회
        if rarity_low in ("희귀", "rare"):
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
                    summary="거래소 유사 매물 없음 (직접 착용·상점 분해 권장)",
                    divine_value=None,
                    exalt_value=None,
                    source="공식 거래소 링크",
                    trade_url=trade_url,
                    league=league,
                )
            return PriceQuote(
                found=False,
                summary="희귀 장비는 옵션별 시세 상이 (위 빌드 점수·장착 비교 참고)",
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
            or any(kw in class_low for kw in _TRADEABLE_NORMAL_CLASS_KEYWORDS)
            or en_name in KO_TO_EN_CURRENCIES.values()
        )

        # 2) 화폐·룬·에센스·영혼핵 시세 조회 (1차 poe2scout -> 2차 공식 Trade2 API)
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
                pass

            kakao_quote = self._lookup_kakao_trade_live(
                item_name=item_name,
                base_type=item_class,
                rarity=rarity,
                league=league,
                divine_rate=divine_rate,
            )
            if kakao_quote is not None:
                return kakao_quote

            sec_quote = self._search_official_trade2(
                league=league, en_name=en_name, is_unique=False, divine_rate=divine_rate
            )
            if sec_quote is not None:
                return sec_quote

            return PriceQuote(
                found=False,
                summary="",
                divine_value=None,
                exalt_value=None,
                source="공식 거래소 링크",
                trade_url=trade_url,
                league=league,
            )

        # 3) 고유 아이템 시세 조회 (1차 poe2scout -> 2차 공식 Trade2 API)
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
            pass

        kakao_quote = self._lookup_kakao_trade_live(
            item_name=item_name,
            base_type=item_class,
            rarity=rarity,
            league=league,
            divine_rate=divine_rate,
        )
        if kakao_quote is not None:
            return kakao_quote

        sec_quote = self._search_official_trade2(
            league=league, en_name=en_name, is_unique=is_unique, divine_rate=divine_rate
        )
        if sec_quote is not None:
            return sec_quote

        # 매물이 정말 0건이거나 오프라인이면 빈 요약 반환 (인게임 시세 줄 숨김, '시세 데이터 미등록' 금지)
        return PriceQuote(
            found=False,
            summary="",
            divine_value=None,
            exalt_value=None,
            source="공식 거래소 링크",
            trade_url=trade_url,
            league=league,
        )
