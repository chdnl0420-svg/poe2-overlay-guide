"""POE2 공식 거래소 API(api/trade2) 기반 희귀·마법 장비 실시간 유사 매물 시세 조회 모듈.

- 외부 라이브러리 없이 Python 표준 라이브러리(urllib.request, json)만 사용합니다.
- 장비 부위(category)와 핵심 유효 옵션의 80% 하한 필터로 공식 거래소 유사 매물 TOP 5를 조회해
  실제 최저가·중앙값·총 매물 수를 계산합니다.
- 메모리 TTL 캐시(기본 5분)와 타임아웃으로 UI 블로킹 및 과도한 API 호출을 방지합니다.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

TRADE2_API_BASE = "https://poe2.kakaogames.com/api/trade"
TRADE2_WEB_BASE = "https://poe2.kakaogames.com/trade/search/poe2"
DEFAULT_LEAGUE = "Conquerors of Wraeclast"
DEFAULT_USER_AGENT = (
    "OAuth poe2-overlay-guide/1.0.16 "
    "(contact: poe2-overlay-guide@users.noreply.github.com)"
)

# 부위(slot_key) -> 공식 거래소 type_filters.category 매핑
SLOT_TO_TRADE_CATEGORY: Dict[str, str] = {
    "bow": "weapon.bow",
    "crossbow": "weapon.crossbow",
    "quiver": "armour.quiver",
    "boots": "armour.boots",
    "helmet": "armour.helmet",
    "body": "armour.chest",
    "chest": "armour.chest",
    "gloves": "armour.gloves",
    "ring": "accessory.ring",
    "amulet": "accessory.amulet",
    "belt": "accessory.belt",
    "shield": "armour.shield",
    "wand": "weapon.wand",
    "staff": "weapon.staff",
    "sceptre": "weapon.sceptre",
    "jewel": "jewel",
}

# 아이템 종류(한글/영문) -> 부위 추론 키워드
ITEM_CLASS_TO_SLOT: Tuple[Tuple[str, str], ...] = (
    ("활", "bow"),
    ("bows", "bow"),
    ("석궁", "crossbow"),
    ("crossbows", "crossbow"),
    ("화살통", "quiver"),
    ("quivers", "quiver"),
    ("장화", "boots"),
    ("신발", "boots"),
    ("boots", "boots"),
    ("투구", "helmet"),
    ("helmets", "helmet"),
    ("갑옷", "body"),
    ("body armours", "body"),
    ("장갑", "gloves"),
    ("gloves", "gloves"),
    ("반지", "ring"),
    ("rings", "ring"),
    ("목걸이", "amulet"),
    ("amulets", "amulet"),
    ("허리띠", "belt"),
    ("belts", "belt"),
    ("방패", "shield"),
    ("shields", "shield"),
    ("주얼", "jewel"),
    ("jewels", "jewel"),
    ("에메랄드", "jewel"),
    ("루비", "jewel"),
    ("사파이어", "jewel"),
)

# 공식 거래소 화폐 코드 -> 한국어 표기 및 대략적 정렬 가중치(엑잘 기준 상대값)
CURRENCY_KO_MAP: Dict[str, str] = {
    "divine": "디바인",
    "exalted": "엑잘",
    "chaos": "카오스",
    "alch": "연금술",
    "regal": "제왕",
    "vaal": "바알",
    "annul": "소멸",
    "chance": "기회",
    "mirror": "거울",
    "transmute": "변화",
    "aug": "확장",
}

# 공식 POE2 거래소 스탯 ID (실측 확인)
STAT_MOVEMENT_SPEED = "pseudo.pseudo_increased_movement_speed"
STAT_MAX_LIFE = "explicit.stat_3299347043"
STAT_MAX_ES = "explicit.stat_3489782002"
STAT_SPIRIT = "explicit.stat_3981240776"
STAT_FIRE_RES = "pseudo.pseudo_total_fire_resistance"
STAT_COLD_RES = "pseudo.pseudo_total_cold_resistance"
STAT_LIGHTNING_RES = "pseudo.pseudo_total_lightning_resistance"
STAT_ALL_ELE_RES = "pseudo.pseudo_total_all_elemental_resistances"
STAT_CHAOS_RES = "pseudo.pseudo_total_chaos_resistance"
STAT_ATTACK_SPEED = "explicit.stat_681332047"
STAT_PROJ_SKILL_LVL = "explicit.stat_1202301673"

# 정규식 패턴 (한글 + 영문 POE2 Ctrl+C 클립보드)
_ITEM_CLASS_RE = re.compile(r"^(?:아이템\s*종류|Item Class):\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_RARITY_RE = re.compile(r"^(?:아이템\s*희귀도|희귀도|Rarity):\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_PHYS_DMG_RE = re.compile(r"(?:물리\s*피해|Physical\s+Damage):\s*(\d+)\s*[-~]\s*(\d+)", re.IGNORECASE)
_ELEM_DMG_RE = re.compile(r"(?:원소\s*피해|Elemental\s+Damage):\s*(.+)", re.IGNORECASE)
_SINGLE_ELEM_DMG_RE = re.compile(
    r"(?:화염\s*피해|냉기\s*피해|번개\s*피해|Fire\s+Damage|Cold\s+Damage|Lightning\s+Damage):\s*(\d+)\s*[-~]\s*(\d+)",
    re.IGNORECASE,
)
_APS_RE = re.compile(r"(?:초당\s*공격\s*횟수|Attacks\s+per\s+Second):\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RANGE_PAIR_RE = re.compile(r"(\d+)\s*[-~]\s*(\d+)")

_MOVE_SPEED_RE = re.compile(
    r"(?:이동\s*속도\s*\+?(\d+)%\s*증가|\+?(\d+)%\s*increased\s+Movement\s+Speed)",
    re.IGNORECASE,
)
_MAX_LIFE_RE = re.compile(
    r"(?:최대\s*생명력\s*\+(\d+)|\+(\d+)\s*to\s+maximum\s+Life)",
    re.IGNORECASE,
)
_MAX_ES_RE = re.compile(
    r"(?:최대\s*에너지\s*보호막\s*\+(\d+)|\+(\d+)\s*to\s+maximum\s+Energy\s+Shield)",
    re.IGNORECASE,
)
_SPIRIT_RE = re.compile(
    r"(?:정신력\s*\+(\d+)|\+(\d+)\s*to\s+Spirit)",
    re.IGNORECASE,
)
_FIRE_RES_RE = re.compile(
    r"(?:화염\s*저항\s*\+(\d+)%|\+(\d+)%\s*to\s+Fire\s+Resistance)",
    re.IGNORECASE,
)
_COLD_RES_RE = re.compile(
    r"(?:냉기\s*저항\s*\+(\d+)%|\+(\d+)%\s*to\s+Cold\s+Resistance)",
    re.IGNORECASE,
)
_LIGHTNING_RES_RE = re.compile(
    r"(?:번개\s*저항\s*\+(\d+)%|\+(\d+)%\s*to\s+Lightning\s+Resistance)",
    re.IGNORECASE,
)
_ALL_ELE_RES_RE = re.compile(
    r"(?:모든\s*원소\s*저항\s*\+(\d+)%|\+(\d+)%\s*to\s+all\s+Elemental\s+Resistances)",
    re.IGNORECASE,
)
_CHAOS_RES_RE = re.compile(
    r"(?:카오스\s*저항\s*\+(\d+)%|\+(\d+)%\s*to\s+Chaos\s+Resistance)",
    re.IGNORECASE,
)
_ATTACK_SPEED_RE = re.compile(
    r"(?:공격\s*속도\s*\+?(\d+)%\s*증가|\+?(\d+)%\s*increased\s+Attack\s+Speed)",
    re.IGNORECASE,
)
_PROJ_LVL_RE = re.compile(
    r"(?:모든\s*투사체\s*스킬\s*레벨\s*\+(\d+)|\+(\d+)\s*to\s+Level\s+of\s+all\s+Projectile\s+Skills)",
    re.IGNORECASE,
)


@dataclass
class RareTradeListing:
    amount: float
    currency: str
    currency_ko: str
    item_name: str = ""


@dataclass
class RareSearchCriteria:
    category: str
    rarity: str = "rare"
    min_dps: Optional[int] = None
    stat_filters: List[Tuple[str, int, str]] = field(default_factory=list)
    # stat_filters 원소: (stat_id, min_value, human_label)


@dataclass
class RareTradeEstimate:
    found: bool
    summary: str
    min_amount: Optional[float]
    median_amount: Optional[float]
    currency: str
    currency_ko: str
    total_count: int
    sample_count: int
    listings: List[RareTradeListing]
    trade_url: str
    league: str
    applied_filters: List[str] = field(default_factory=list)
    error: str = ""
    matched_mod_count: int = 0
    total_mod_count: int = 0
    match_stage_label: str = ""

    def format_summary(self) -> str:
        if self.match_stage_label and self.match_stage_label not in self.summary:
            return f"{self.summary} · {self.match_stage_label}"
        return self.summary


RarePriceResult = RareTradeEstimate


_NUM_TOKEN_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")
_MOD_TAG_SUFFIX_RE = re.compile(
    r"\s*\((?:implicit|fractured|desecrated|crafted|enchant|고정|분열|제작|인챈트)\)\s*$",
    re.IGNORECASE,
)


def normalize_mod_template(line: str) -> Tuple[str, Optional[float]]:
    """옵션 줄의 숫자를 '#'으로 치환한 정규화 템플릿과 첫 번째 수치를 추출합니다."""
    cleaned = _MOD_TAG_SUFFIX_RE.sub("", (line or "").strip())
    if not cleaned:
        return "", None
    m = _NUM_TOKEN_RE.search(cleaned)
    first_val: Optional[float] = None
    if m is not None:
        try:
            first_val = abs(float(m.group(0)))
        except ValueError:
            first_val = None
    tmpl = _NUM_TOKEN_RE.sub(lambda mm: "+#" if mm.group(0).startswith("+") else "#", cleaned)
    tmpl = re.sub(r"\s+", " ", tmpl).strip()
    return tmpl, first_val


def match_explicit_mod_filters(
    raw_text: str,
    stat_map: Dict[str, str],
) -> List[Tuple[str, int, str]]:
    """클립보드 옵션 줄을 공식 explicit.stat_* 맵과 대조해 80% 하한 필터 리스트를 반환합니다."""
    if not raw_text or not stat_map:
        return []
    norm_map: Dict[str, str] = {}
    for k, sid in stat_map.items():
        nk = re.sub(r"\s+", " ", (k or "").strip())
        if nk and sid:
            norm_map[nk] = sid
            norm_map.setdefault(nk.replace("+#", "#"), sid)

    sections = [s.strip() for s in re.split(r"-{4,}", raw_text) if s.strip()]
    cand_lines: List[str] = []
    if len(sections) >= 2:
        for sec in sections[1:]:
            for ln in sec.splitlines():
                s = ln.strip()
                if s and not s.startswith(("아이템 레벨", "요구 레벨", "Item Level", "Requires Level", "타락", "Corrupted")):
                    cand_lines.append(s)
    else:
        cand_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    out: List[Tuple[str, int, str]] = []
    seen_ids: set[str] = set()
    for ln in cand_lines:
        tmpl, val = normalize_mod_template(ln)
        if not tmpl:
            continue
        sid = norm_map.get(tmpl) or norm_map.get(tmpl.replace("+#", "#"))
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)
        min_val = _floor_80(val, minimum=1) if val is not None else 1
        out.append((sid, min_val, ln))
    return out


def _extract_first_int(pattern: re.Pattern[str], text: str) -> Optional[int]:
    m = pattern.search(text)
    if not m:
        return None
    for grp in m.groups():
        if grp is not None:
            try:
                return int(grp)
            except ValueError:
                pass
    return None


def _floor_80(value: float, minimum: int = 1) -> int:
    return max(minimum, int(math.floor(value * 0.8)))


def _format_amount(amount: float) -> str:
    if abs(amount - round(amount)) < 1e-6:
        return str(int(round(amount)))
    return f"{amount:.1f}"


def currency_to_ko(code: str) -> str:
    key = (code or "").strip().lower()
    return CURRENCY_KO_MAP.get(key, key or "화폐")


def infer_trade_category(raw_text: str, slot_key: str = "") -> str:
    """slot_key 또는 Ctrl+C 텍스트의 아이템 종류에서 공식 거래소 category를 추론합니다."""
    sk = (slot_key or "").strip().lower()
    if sk in SLOT_TO_TRADE_CATEGORY:
        return SLOT_TO_TRADE_CATEGORY[sk]

    m = _ITEM_CLASS_RE.search(raw_text or "")
    if m:
        item_class = m.group(1).strip().lower()
        for kw, mapped_slot in ITEM_CLASS_TO_SLOT:
            if kw in item_class:
                return SLOT_TO_TRADE_CATEGORY.get(mapped_slot, "")
    return ""


def _compute_weapon_dps(raw_text: str) -> Optional[float]:
    aps_m = _APS_RE.search(raw_text)
    if not aps_m:
        return None
    try:
        aps = float(aps_m.group(1))
    except ValueError:
        return None
    if aps <= 0:
        return None

    total_avg = 0.0
    pm = _PHYS_DMG_RE.search(raw_text)
    if pm:
        total_avg += (int(pm.group(1)) + int(pm.group(2))) / 2.0

    em = _ELEM_DMG_RE.search(raw_text)
    if em:
        for lo, hi in _RANGE_PAIR_RE.findall(em.group(1)):
            total_avg += (int(lo) + int(hi)) / 2.0
    else:
        for sm in _SINGLE_ELEM_DMG_RE.finditer(raw_text):
            total_avg += (int(sm.group(1)) + int(sm.group(2))) / 2.0

    if total_avg <= 0:
        return None
    return total_avg * aps


def extract_rare_search_criteria(
    raw_text: str,
    slot_key: str = "",
    max_stat_filters: int = 3,
) -> Optional[RareSearchCriteria]:
    """Ctrl+C 희귀/마법 장비 텍스트에서 80% 하한 공식 거래소 검색 조건을 추출합니다."""
    text = (raw_text or "").strip()
    if not text:
        return None

    category = infer_trade_category(text, slot_key=slot_key)
    if not category:
        return None

    rarity = "rare"
    rm = _RARITY_RE.search(text)
    if rm:
        rv = rm.group(1).strip().lower()
        if "마법" in rv or "magic" in rv:
            rarity = "magic"
        elif "희귀" in rv or "rare" in rv:
            rarity = "rare"

    min_dps: Optional[int] = None
    if category.startswith("weapon."):
        dps = _compute_weapon_dps(text)
        if dps is not None and dps >= 30:
            min_dps = _floor_80(dps, minimum=20)

    # 우선순위 순으로 핵심 유효 옵션 수집 (80% 하한 적용)
    candidates: List[Tuple[str, int, str]] = []

    if category == "armour.boots":
        ms = _extract_first_int(_MOVE_SPEED_RE, text)
        if ms and ms >= 10:
            v = _floor_80(ms, minimum=10)
            candidates.append((STAT_MOVEMENT_SPEED, v, f"이동속도 ≥ {v}%"))

    proj_lvl = _extract_first_int(_PROJ_LVL_RE, text)
    if proj_lvl and proj_lvl >= 1:
        v = proj_lvl if proj_lvl <= 2 else max(1, proj_lvl - 1)
        candidates.append((STAT_PROJ_SKILL_LVL, v, f"투사체 스킬 레벨 ≥ +{v}"))

    life = _extract_first_int(_MAX_LIFE_RE, text)
    if life and life >= 25:
        v = _floor_80(life, minimum=20)
        candidates.append((STAT_MAX_LIFE, v, f"최대 생명력 ≥ +{v}"))

    spirit = _extract_first_int(_SPIRIT_RE, text)
    if spirit and spirit >= 20:
        v = _floor_80(spirit, minimum=15)
        candidates.append((STAT_SPIRIT, v, f"정신력 ≥ +{v}"))

    if not category.startswith("weapon."):
        aspd = _extract_first_int(_ATTACK_SPEED_RE, text)
        if aspd and aspd >= 6:
            v = _floor_80(aspd, minimum=5)
            candidates.append((STAT_ATTACK_SPEED, v, f"공격속도 ≥ {v}%"))

    # 원소 저항: 모든 원소 저항 또는 가장 높은 단일 원소 저항 1~2개 반영
    all_res = _extract_first_int(_ALL_ELE_RES_RE, text)
    if all_res and all_res >= 8:
        v = _floor_80(all_res, minimum=6)
        candidates.append((STAT_ALL_ELE_RES, v, f"모든 원소 저항 ≥ {v}%"))
    else:
        res_list: List[Tuple[int, str, str]] = []
        for pat, stat_id, label_ko in (
            (_FIRE_RES_RE, STAT_FIRE_RES, "화염 저항"),
            (_COLD_RES_RE, STAT_COLD_RES, "냉기 저항"),
            (_LIGHTNING_RES_RE, STAT_LIGHTNING_RES, "번개 저항"),
        ):
            val = _extract_first_int(pat, text)
            if val and val >= 15:
                res_list.append((val, stat_id, label_ko))
        res_list.sort(key=lambda x: x[0], reverse=True)
        for val, stat_id, label_ko in res_list[:2]:
            v = _floor_80(val, minimum=12)
            candidates.append((stat_id, v, f"{label_ko} ≥ {v}%"))

    chaos_res = _extract_first_int(_CHAOS_RES_RE, text)
    if chaos_res and chaos_res >= 12:
        v = _floor_80(chaos_res, minimum=10)
        candidates.append((STAT_CHAOS_RES, v, f"카오스 저항 ≥ {v}%"))

    es = _extract_first_int(_MAX_ES_RE, text)
    if es and es >= 30 and not life:
        v = _floor_80(es, minimum=25)
        candidates.append((STAT_MAX_ES, v, f"에너지 보호막 ≥ +{v}"))

    return RareSearchCriteria(
        category=category,
        rarity=rarity,
        min_dps=min_dps,
        stat_filters=candidates[: max(0, int(max_stat_filters))],
    )


def build_trade2_query_payload(
    criteria: RareSearchCriteria,
    *,
    stat_type: str = "and",
    min_match: Optional[int] = None,
) -> Dict[str, Any]:
    """RareSearchCriteria를 POE2 공식 거래소 POST /search/poe2/{league} JSON으로 변환합니다."""
    type_filters: Dict[str, Any] = {
        "category": {"option": criteria.category},
    }
    if criteria.rarity in ("rare", "magic"):
        type_filters["rarity"] = {"option": criteria.rarity}

    filters_obj: Dict[str, Any] = {
        "type_filters": {"filters": type_filters},
    }
    if criteria.min_dps is not None and criteria.min_dps > 0:
        filters_obj["equipment_filters"] = {
            "filters": {"dps": {"min": criteria.min_dps}}
        }

    query: Dict[str, Any] = {
        "status": {"option": "online"},
        "filters": filters_obj,
    }
    if criteria.stat_filters:
        stat_block: Dict[str, Any] = {
            "type": stat_type,
            "filters": [
                {"id": stat_id, "value": {"min": min_val}}
                for stat_id, min_val, _ in criteria.stat_filters
            ],
        }
        if stat_type == "count" and min_match is not None:
            stat_block["value"] = {"min": int(min_match)}
        query["stats"] = [stat_block]

    return {
        "query": query,
        "sort": {"price": "asc"},
    }


def _default_http_request(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 8.0,
) -> Any:
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }
    data: Optional[bytes] = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
        method = "POST"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class RareTradeSearcher:
    """POE2 공식 거래소 API(api/trade2)로 희귀/마법 장비 실제 매물 시세를 조회합니다."""

    def __init__(
        self,
        timeout: float = 8.0,
        cache_ttl_sec: float = 300.0,
        league_ttl_sec: float = 3600.0,
        http_request: Optional[Callable[[str, Optional[Dict[str, Any]], float], Any]] = None,
        min_request_interval_sec: float = 0.65,
    ) -> None:
        self.timeout = float(timeout)
        self.cache_ttl_sec = float(cache_ttl_sec)
        self.league_ttl_sec = float(league_ttl_sec)
        self._http = http_request or _default_http_request
        self.min_request_interval_sec = max(0.0, float(min_request_interval_sec))
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, RareTradeEstimate]] = {}
        self._league_cache: Tuple[float, str] = (0.0, DEFAULT_LEAGUE)
        self._stat_map_cache: Optional[Dict[str, str]] = None
        self._last_request_ts: float = 0.0
        self._count_query_unsupported: bool = False
        self._cooldown_until: float = 0.0

    @staticmethod
    def _parse_retry_after_sec(err: urllib.error.HTTPError, default_sec: float = 30.0) -> float:
        headers = getattr(err, "headers", None)
        if headers is not None:
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None:
                try:
                    val = float(str(raw).strip())
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
        return float(default_sec)

    def _throttled_http(
        self,
        url: str,
        payload: Optional[Dict[str, Any]],
        timeout: float,
    ) -> Any:
        """요청 간 최소 간격을 보장하고 HTTP 429 Retry-After 자동 대기/쿨다운을 처리합니다."""
        def _pace() -> None:
            if self.min_request_interval_sec <= 0.0:
                return
            with self._lock:
                now = time.monotonic()
                wait = self.min_request_interval_sec - (now - self._last_request_ts)
                if self._last_request_ts > 0.0 and wait > 0.0:
                    sleep_for = wait
                else:
                    sleep_for = 0.0
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            with self._lock:
                self._last_request_ts = time.monotonic()

        _pace()
        try:
            return self._http(url, payload, timeout)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            retry_after = self._parse_retry_after_sec(e, default_sec=30.0)
            if retry_after <= 5.0:
                time.sleep(retry_after + 0.3)
                with self._lock:
                    self._last_request_ts = time.monotonic()
                try:
                    return self._http(url, payload, timeout)
                except urllib.error.HTTPError as e2:
                    if e2.code == 429:
                        ra2 = self._parse_retry_after_sec(e2, default_sec=30.0)
                        with self._lock:
                            self._cooldown_until = max(self._cooldown_until, time.monotonic() + ra2)
                    raise
            with self._lock:
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + retry_after)
            raise

    def get_explicit_stat_map(self) -> Dict[str, str]:
        """공식 거래소 /data/stats에서 explicit.stat_* 텍스트->ID 맵을 1회 조회·캐시합니다."""
        with self._lock:
            if self._stat_map_cache is not None:
                return self._stat_map_cache
        stat_map: Dict[str, str] = {}
        try:
            data = self._http(f"{TRADE2_API_BASE}/data/stats", None, self.timeout)
            for grp in (data.get("result") or []):
                if not isinstance(grp, dict):
                    continue
                for entry in (grp.get("entries") or []):
                    if not isinstance(entry, dict):
                        continue
                    sid = str(entry.get("id") or "").strip()
                    txt = str(entry.get("text") or "").strip()
                    if sid.startswith("explicit.stat_") and txt:
                        stat_map.setdefault(txt, sid)
        except Exception:
            stat_map = {}
        with self._lock:
            self._stat_map_cache = stat_map
        return stat_map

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
            # Standard/Hardcore가 아닌 최신 챌린지 리그 우선 선택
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

    def _run_search_and_fetch(
        self,
        criteria: RareSearchCriteria,
        league: str,
        max_listings: int,
        *,
        stat_type: str = "and",
        min_match: Optional[int] = None,
    ) -> Tuple[str, int, List[RareTradeListing]]:
        payload = build_trade2_query_payload(criteria, stat_type=stat_type, min_match=min_match)
        encoded_league = urllib.parse.quote(league, safe="")
        search_url = f"{TRADE2_API_BASE}/search/poe2/{encoded_league}"
        srch = self._throttled_http(search_url, payload, self.timeout)

        query_id = str(srch.get("id") or "")
        total = int(srch.get("total") or 0)
        result_ids = [str(x) for x in (srch.get("result") or [])[:max_listings] if x]

        if not result_ids or not query_id:
            return query_id, total, []

        fetch_url = (
            f"{TRADE2_API_BASE}/fetch/{','.join(result_ids)}"
            f"?query={urllib.parse.quote(query_id, safe='')}"
        )
        fetched = self._throttled_http(fetch_url, None, self.timeout)
        listings: List[RareTradeListing] = []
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
            item_name = str(item_obj.get("name") or item_obj.get("typeLine") or "").strip()
            listings.append(
                RareTradeListing(
                    amount=amount,
                    currency=currency,
                    currency_ko=currency_to_ko(currency),
                    item_name=item_name,
                )
            )
        return query_id, total, listings

    def search_similar_rare(
        self,
        raw_text: str,
        slot_key: str = "",
        league: Optional[str] = None,
        max_listings: int = 5,
    ) -> RareTradeEstimate:
        """희귀/마법 장비 Ctrl+C 텍스트로 공식 거래소 유사 매물 TOP 5 실거래 시세를 조회합니다."""
        active_league = (league or "").strip() or self.get_active_league()
        encoded_league = urllib.parse.quote(active_league, safe="")
        base_web_url = f"{TRADE2_WEB_BASE}/{encoded_league}"

        criteria = extract_rare_search_criteria(raw_text, slot_key=slot_key)
        if criteria is None:
            return RareTradeEstimate(
                found=False,
                summary="장비 부위를 판별할 수 없어 공식 거래소 검색을 건너뛰었습니다.",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                error="unknown_category",
            )

        # 주얼이거나 내장 스탯 패턴으로 추출된 옵션이 없는 경우 /data/stats 기반 한글 explicit 옵션 자동 매칭
        if criteria.category == "jewel" or not criteria.stat_filters:
            stat_map = self.get_explicit_stat_map()
            explicit_filters = match_explicit_mod_filters(raw_text, stat_map)
            if explicit_filters:
                existing_ids = {sf[0] for sf in criteria.stat_filters}
                merged = list(criteria.stat_filters)
                for ef in explicit_filters:
                    if ef[0] not in existing_ids:
                        merged.append(ef)
                        existing_ids.add(ef[0])
                criteria = RareSearchCriteria(
                    category=criteria.category,
                    rarity=criteria.rarity,
                    min_dps=criteria.min_dps,
                    stat_filters=merged,
                )

        # 캐시 키: 리그 + 조건 JSON 해시
        cache_key = hashlib.sha1(
            json.dumps(
                {"league": active_league, "payload": build_trade2_query_payload(criteria)},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and (now - cached[0]) < self.cache_ttl_sec:
                return cached[1]
            cooldown_rem = self._cooldown_until - now

        if cooldown_rem > 0.0:
            rem_sec = max(1, int(math.ceil(cooldown_rem)))
            return RareTradeEstimate(
                found=False,
                summary=f"공식 거래소 일시 제한 — 약 {rem_sec}초 후 자동 해제 (연타 시 제한 연장)",
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                error="HTTP 429",
            )

        applied_criteria = criteria
        total_mods = len(criteria.stat_filters)
        matched_mods = total_mods
        try:
            query_id, total, listings = self._run_search_and_fetch(
                applied_criteria, active_league, max_listings=max_listings
            )
            # 단계적 옵션 완화 검색: 최대 3단계(N-1 -> max(1, N-2) -> 필요 시 1)로 제한해 429 폭주 차단
            if total == 0 and total_mods >= 2:
                relax_ks: List[int] = []
                for cand_k in (total_mods - 1, max(1, total_mods - 2), 1):
                    if 1 <= cand_k < total_mods and cand_k not in relax_ks:
                        relax_ks.append(cand_k)
                for k in relax_ks[:3]:
                    if self._count_query_unsupported:
                        fallback_crit = RareSearchCriteria(
                            category=criteria.category,
                            rarity=criteria.rarity,
                            min_dps=criteria.min_dps,
                            stat_filters=criteria.stat_filters[:k],
                        )
                        q_id_k, tot_k, list_k = self._run_search_and_fetch(
                            fallback_crit,
                            active_league,
                            max_listings=max_listings,
                            stat_type="and",
                        )
                    else:
                        try:
                            q_id_k, tot_k, list_k = self._run_search_and_fetch(
                                criteria,
                                active_league,
                                max_listings=max_listings,
                                stat_type="count",
                                min_match=k,
                            )
                        except urllib.error.HTTPError as he:
                            if he.code != 400:
                                raise
                            # 비로그인 API가 count 쿼리에 400을 반환하면 영구 학습해 이후 count 생략
                            self._count_query_unsupported = True
                            fallback_crit = RareSearchCriteria(
                                category=criteria.category,
                                rarity=criteria.rarity,
                                min_dps=criteria.min_dps,
                                stat_filters=criteria.stat_filters[:k],
                            )
                            q_id_k, tot_k, list_k = self._run_search_and_fetch(
                                fallback_crit,
                                active_league,
                                max_listings=max_listings,
                                stat_type="and",
                            )
                    query_id, total, listings = q_id_k, tot_k, list_k
                    matched_mods = k
                    if total > 0:
                        break
        except urllib.error.HTTPError as e:
            err_msg = f"HTTP {e.code}"
            if e.code == 429:
                with self._lock:
                    rem = max(1.0, self._cooldown_until - time.monotonic())
                summary_msg = f"공식 거래소 일시 제한 — 약 {int(math.ceil(rem))}초 후 자동 해제 (연타 시 제한 연장)"
            else:
                summary_msg = f"공식 거래소 조회 일시 제한 ({err_msg})"
            return RareTradeEstimate(
                found=False,
                summary=summary_msg,
                min_amount=None,
                median_amount=None,
                currency="",
                currency_ko="",
                total_count=0,
                sample_count=0,
                listings=[],
                trade_url=base_web_url,
                league=active_league,
                error=err_msg,
            )
        except Exception as e:
            return RareTradeEstimate(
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
                error=str(e),
            )

        trade_url = f"{base_web_url}/{query_id}" if query_id else base_web_url
        applied_labels: List[str] = []
        if applied_criteria.min_dps:
            applied_labels.append(f"DPS ≥ {applied_criteria.min_dps}")
        applied_labels.extend(label for _, _, label in applied_criteria.stat_filters)

        if not listings:
            est = RareTradeEstimate(
                found=False,
                summary=f"유사 매물 없음 (0건)",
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
            )
        else:
            # 최저가는 첫 번째 매물(가격 오름차순), 중앙값은 동일 화폐 기준 또는 중간 인덱스 매물 사용
            min_listing = listings[0]
            mid_listing = listings[len(listings) // 2]

            same_curr = [x.amount for x in listings if x.currency == mid_listing.currency]
            med_amount = float(statistics.median(same_curr)) if same_curr else mid_listing.amount

            min_str = f"{_format_amount(min_listing.amount)} {min_listing.currency_ko}"
            med_str = f"{_format_amount(med_amount)} {mid_listing.currency_ko}"
            stage_label = ""
            if total_mods > 0:
                if matched_mods >= total_mods:
                    stage_label = f"완전 일치({total_mods}/{total_mods}옵션)"
                else:
                    excluded = total_mods - matched_mods
                    stage_label = f"유사 {matched_mods}/{total_mods}옵션 (-{excluded}개 제외)"
            if stage_label and matched_mods < total_mods:
                summary = f"실제 거래소 최저 {min_str} · 중앙 {med_str} ({total:,}건 · {stage_label})"
            else:
                summary = f"실제 거래소 최저 {min_str} · 중앙 {med_str} ({total:,}건)"

            est = RareTradeEstimate(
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
                applied_filters=applied_labels,
                matched_mod_count=matched_mods,
                total_mod_count=total_mods,
                match_stage_label=stage_label,
            )

        with self._lock:
            self._cache[cache_key] = (now, est)
        return est


_SHARED_SEARCHER_LOCK = threading.Lock()
_SHARED_SEARCHER: Optional[RareTradeSearcher] = None


def _get_shared_searcher() -> RareTradeSearcher:
    global _SHARED_SEARCHER
    with _SHARED_SEARCHER_LOCK:
        if _SHARED_SEARCHER is None:
            _SHARED_SEARCHER = RareTradeSearcher()
        return _SHARED_SEARCHER


def fetch_rare_trade_price(
    raw_text: str,
    slot: str = "",
    league: Optional[str] = None,
    max_listings: int = 5,
    divine_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """trade_price.py 연동용 희귀/마법 장비 공식 거래소 실거래 시세 조회 헬퍼."""
    est = _get_shared_searcher().search_similar_rare(
        raw_text=raw_text,
        slot_key=slot,
        league=league,
        max_listings=max_listings,
    )

    exalted_value: Optional[float] = None
    divine_value: Optional[float] = None
    if est.found and est.min_amount is not None:
        if est.currency == "divine":
            divine_value = round(est.min_amount, 2)
            if divine_rate and divine_rate > 0:
                exalted_value = round(est.min_amount * divine_rate, 2)
        elif est.currency == "exalted":
            exalted_value = round(est.min_amount, 2)
            if divine_rate and divine_rate > 0:
                divine_value = round(est.min_amount / divine_rate, 2)

    return {
        "found": est.found,
        "summary": est.summary,
        "exalted_value": exalted_value,
        "divine_value": divine_value,
        "trade_url": est.trade_url,
        "source": "official_trade2",
        "league": est.league,
        "total_count": est.total_count,
        "applied_filters": est.applied_filters,
        "error": est.error,
    }
