"""Zero-latency offline-first Game Knowledge Base for PoE2 currency rates, crafting bases, passives/gems, and endgame content."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


DEFAULT_CURRENCY_RATES_EX: Dict[str, float] = {
    "exalted": 1.0,
    "chaos": 0.15,
    "divine": 60.0,
    "regal": 0.20,
    "alchemy": 0.35,
    "transmutation": 0.03,
    "augmentation": 0.04,
    "chance": 0.50,
    "vaal": 0.80,
    "artificer": 0.25,
    "jeweller_lesser": 0.15,
    "jeweller_greater": 4.0,
    "jeweller_perfect": 45.0,
    "essence_lesser": 0.25,
    "essence_greater": 1.80,
    "annulment": 5.0,
    "mirror": 25000.0,
}

_CURRENCY_ALIASES: Dict[str, str] = {
    "exalt": "exalted",
    "exalted": "exalted",
    "exalted orb": "exalted",
    "엑잘": "exalted",
    "엑잘티드": "exalted",
    "엑잘티드 오브": "exalted",
    "chaos": "chaos",
    "chaos orb": "chaos",
    "카오스": "chaos",
    "카오스 오브": "chaos",
    "div": "divine",
    "divine": "divine",
    "divine orb": "divine",
    "디바인": "divine",
    "신성한 오브": "divine",
    "regal": "regal",
    "regal orb": "regal",
    "제왕": "regal",
    "제왕의 오브": "regal",
    "alchemy": "alchemy",
    "orb of alchemy": "alchemy",
    "연금술": "alchemy",
    "연금술의 오브": "alchemy",
    "transmutation": "transmutation",
    "변화의 오브": "transmutation",
    "augmentation": "augmentation",
    "확장의 오브": "augmentation",
    "chance": "chance",
    "orb of chance": "chance",
    "기회의 오브": "chance",
    "vaal": "vaal",
    "vaal orb": "vaal",
    "바알": "vaal",
    "바알 오브": "vaal",
    "artificer": "artificer",
    "artificer's orb": "artificer",
    "장인의 오브": "artificer",
    "essence_lesser": "essence_lesser",
    "하급 에센스": "essence_lesser",
    "essence_greater": "essence_greater",
    "상급 에센스": "essence_greater",
    "annulment": "annulment",
    "orb of annulment": "annulment",
    "소멸의 오브": "annulment",
}


def normalize_currency_key(currency: str) -> str:
    raw = str(currency or "").strip().lower()
    if not raw:
        return "exalted"
    return _CURRENCY_ALIASES.get(raw, raw)


@dataclass(frozen=True)
class CurrencyRateSnapshot:
    league: str
    rates_ex: Dict[str, float]
    source: str = "offline_fallback"  # "offline_fallback" | "cached" | "poe2scout_live"
    updated_at: str = ""

    def rate_of(self, currency: str, default: float = 0.0) -> float:
        key = normalize_currency_key(currency)
        val = self.rates_ex.get(key)
        if isinstance(val, (int, float)) and val > 0.0:
            return float(val)
        return float(default)

    def to_exalted(self, currency: str, amount: float) -> float:
        if amount <= 0.0:
            return 0.0
        return round(float(amount) * self.rate_of(currency, default=0.0), 4)


@dataclass(frozen=True)
class BaseItemMeta:
    base_id: str
    name_ko: str
    name_en: str
    slot: str
    min_ilvl_high_tier: int
    high_value_base: bool
    base_opportunity_cost_ex: float
    expected_good_craft_value_ex: float
    recommended_orbs: Tuple[str, ...]
    keywords: Tuple[str, ...] = ()
    notes_ko: str = ""


@dataclass(frozen=True)
class BaseEvaluationResult:
    base_name: str
    matched: bool
    slot: str
    ilvl: int
    is_high_value_base: bool
    ilvl_meets_high_tier: bool
    base_opportunity_cost_ex: float
    expected_good_craft_value_ex: float
    recommended_orbs: Tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class PassiveGemSynergyMeta:
    axis: str  # "dps" | "defense" | "clear_speed"
    weapon_family: str
    weapon_set: str  # "I" | "II" | "both"
    passive_nodes_ko: Tuple[str, ...]
    active_gems_ko: Tuple[str, ...]
    support_gems_ko: Tuple[str, ...]
    rationale_ko: str


@dataclass(frozen=True)
class EndgameContentMeta:
    content_type: str
    label_ko: str
    base_cph_ex: float
    risk_score: float  # 0.0 (safe) ~ 1.0 (very lethal)
    min_waystone_tier: int
    recommended_waystone_tier: int
    key_drops: Tuple[str, ...]
    strategy_tip_ko: str


_OFFLINE_BASE_CATALOG: Tuple[BaseItemMeta, ...] = (
    BaseItemMeta(
        base_id="dualstring_bow",
        name_ko="쌍줄 활",
        name_en="Dualstring Bow",
        slot="bow",
        min_ilvl_high_tier=78,
        high_value_base=True,
        base_opportunity_cost_ex=2.0,
        expected_good_craft_value_ex=18.0,
        recommended_orbs=("essence_greater", "exalted", "exalted"),
        keywords=("쌍줄 활", "쌍둥이 활", "dualstring bow", "gemini bow"),
        notes_ko="추가 화살 1발 암시 옵션으로 물리/냉기 원소 활 크래프팅 고가치 베이스",
    ),
    BaseItemMeta(
        base_id="warmonger_bow",
        name_ko="전쟁광 활",
        name_en="Warmonger Bow",
        slot="bow",
        min_ilvl_high_tier=80,
        high_value_base=True,
        base_opportunity_cost_ex=1.5,
        expected_good_craft_value_ex=14.0,
        recommended_orbs=("essence_lesser", "exalted", "exalted"),
        keywords=("전쟁광 활", "warmonger bow", "zealot bow", "열광자 활"),
        notes_ko="높은 기본 물리 피해와 치명타 기반 고티어 활 베이스",
    ),
    BaseItemMeta(
        base_id="crude_bow_widowhail",
        name_ko="조잡한 활 (과부우박 베이스)",
        name_en="Crude Bow",
        slot="bow",
        min_ilvl_high_tier=1,
        high_value_base=False,
        base_opportunity_cost_ex=0.5,
        expected_good_craft_value_ex=1.0,
        recommended_orbs=("chance",),
        keywords=("조잡한 활", "crude bow", "과부우박", "widowhail"),
        notes_ko="기회의 오브용 베이스 외 일반 레어 제작 가치는 낮음",
    ),
    BaseItemMeta(
        base_id="visceral_quiver",
        name_ko="직관의 화살통",
        name_en="Visceral Quiver",
        slot="quiver",
        min_ilvl_high_tier=78,
        high_value_base=True,
        base_opportunity_cost_ex=1.5,
        expected_good_craft_value_ex=15.0,
        recommended_orbs=("regal", "exalted", "exalted"),
        keywords=("직관의 화살통", "관통 화살통", "visceral quiver", "primed quiver"),
        notes_ko="투사체 스킬 레벨 +2 / 치명타 피해 보너스 고가치 화살통 베이스",
    ),
    BaseItemMeta(
        base_id="amethyst_ring",
        name_ko="자수정 반지",
        name_en="Amethyst Ring",
        slot="ring",
        min_ilvl_high_tier=75,
        high_value_base=True,
        base_opportunity_cost_ex=1.0,
        expected_good_craft_value_ex=11.0,
        recommended_orbs=("alchemy", "exalted", "exalted"),
        keywords=("자수정 반지", "amethyst ring", "프리즘 반지", "prismatic ring"),
        notes_ko="카오스/모든 원소 저항 암시로 생명력+저항 소액 제작 시 수익성이 높음",
    ),
    BaseItemMeta(
        base_id="solar_amulet",
        name_ko="태양 목걸이",
        name_en="Solar Amulet",
        slot="amulet",
        min_ilvl_high_tier=78,
        high_value_base=True,
        base_opportunity_cost_ex=1.5,
        expected_good_craft_value_ex=16.0,
        recommended_orbs=("regal", "exalted", "exalted"),
        keywords=("태양 목걸이", "solar amulet", "금 목걸이", "gold amulet"),
        notes_ko="정신력 암시 + 투사체 스킬 레벨 조합 시 고가 판매 가능",
    ),
    BaseItemMeta(
        base_id="sleek_jacket",
        name_ko="날렵한 재킷",
        name_en="Sleek Jacket",
        slot="body",
        min_ilvl_high_tier=78,
        high_value_base=True,
        base_opportunity_cost_ex=1.0,
        expected_good_craft_value_ex=10.0,
        recommended_orbs=("alchemy", "exalted"),
        keywords=("날렵한 재킷", "매끈한", "sleek jacket", "falconer's jacket"),
        notes_ko="순수 회피+정신력/생명력 베이스로 데드아이 생존 보강에 유리",
    ),
)

_OFFLINE_ITEM_PRICE_ESTIMATES_EX: Dict[str, float] = {
    "과부우박": 3.0,
    "widowhail": 3.0,
    "유황 창": 8.0,
    "여우 그림자": 15.0,
    "밤의 방랑자": 12.0,
    "검은 심장": 5.0,
    "헤드헌터": 4500.0,
    "headhunter": 4500.0,
}

_MOD_TIER_COST_MULTIPLIERS: Dict[str, float] = {
    "T1": 1.85,
    "T2": 1.20,
    "T3": 1.00,
    "T4": 0.80,
}

_OFFLINE_SYNERGY_CATALOG: Tuple[PassiveGemSynergyMeta, ...] = (
    PassiveGemSynergyMeta(
        axis="dps",
        weapon_family="bow",
        weapon_set="I",
        passive_nodes_ko=("살의가 깃든 일격", "예리한 시선", "치명적인 힘"),
        active_gems_ko=("저격", "폭풍 부르미 화살", "얼음 전령"),
        support_gems_ko=("냉기 주입", "원소 집중", "치명타 피해 증가"),
        rationale_ko="보스/희귀 단일 대상 폭딜 구간에는 무기 세트 I 치명타·냉기 관통 노드와 저격 연계가 효율적입니다.",
    ),
    PassiveGemSynergyMeta(
        axis="clear_speed",
        weapon_family="bow",
        weapon_set="II",
        passive_nodes_ko=("숙련된 본능", "깔끔한 사격", "흐르는 행동"),
        active_gems_ko=("얼음 화살", "번개 화살", "회오리 사격"),
        support_gems_ko=("다중 사격 I", "연쇄", "빠른 공격 I"),
        rationale_ko="일반 맵핑 잡몹 정리에는 무기 세트 II 투사체 속도·관통·이동 속도 노드가 시간당 커런시를 극대화합니다.",
    ),
    PassiveGemSynergyMeta(
        axis="defense",
        weapon_family="bow",
        weapon_set="both",
        passive_nodes_ko=("반사 신경", "향상된 반사 신경", "회피 숙련"),
        active_gems_ko=("질풍의 춤", "연기 지뢰"),
        support_gems_ko=("명료함", "활력"),
        rationale_ko="사망 1회당 경험치·시간 손실이 크므로 회피·원소 저항·질풍의 춤 방어 축을 먼저 확보합니다.",
    ),
)

_OFFLINE_ENDGAME_CONTENT_CATALOG: Tuple[EndgameContentMeta, ...] = (
    EndgameContentMeta(
        content_type="atlas_standard",
        label_ko="일반 아틀라스",
        base_cph_ex=35.0,
        risk_score=0.20,
        min_waystone_tier=1,
        recommended_waystone_tier=1,
        key_drops=("경로석", "엑잘티드 오브", "레어 베이스"),
        strategy_tip_ko="가장 안전하게 경로석을 수급하며 상위 티어로 올라가는 기본 루프입니다.",
    ),
    EndgameContentMeta(
        content_type="expedition",
        label_ko="탐험",
        base_cph_ex=70.0,
        risk_score=0.35,
        min_waystone_tier=2,
        recommended_waystone_tier=4,
        key_drops=("유물", "크래프팅 베이스", "일지"),
        strategy_tip_ko="생존 위험이 낮고 화폐·베이스 수급이 안정적이어서 중저스펙 성장 구간에 좋습니다.",
    ),
    EndgameContentMeta(
        content_type="ritual",
        label_ko="의식",
        base_cph_ex=82.0,
        risk_score=0.45,
        min_waystone_tier=3,
        recommended_waystone_tier=6,
        key_drops=("징조", "고유 아이템", "엑잘티드 오브"),
        strategy_tip_ko="좁은 제단 전투에서 회피·방어가 충분할 때 징조 보상을 노리기 좋습니다.",
    ),
    EndgameContentMeta(
        content_type="breach",
        label_ko="균열",
        base_cph_ex=120.0,
        risk_score=0.60,
        min_waystone_tier=4,
        recommended_waystone_tier=8,
        key_drops=("균열 파편", "촉매제", "다수 커런시 드롭"),
        strategy_tip_ko="광역 정리 속도(얼음 화살+연쇄)가 갖춰지면 가장 높은 시간당 커런시를 기대할 수 있습니다.",
    ),
    EndgameContentMeta(
        content_type="delirium",
        label_ko="환영",
        base_cph_ex=105.0,
        risk_score=0.72,
        min_waystone_tier=5,
        recommended_waystone_tier=10,
        key_drops=("감정", "시뮬라크럼 파편"),
        strategy_tip_ko="생존력과 딜이 모두 검증된 뒤에만 선택해 사망 시간 패널티를 피합니다.",
    ),
    EndgameContentMeta(
        content_type="boss",
        label_ko="보스",
        base_cph_ex=135.0,
        risk_score=0.85,
        min_waystone_tier=6,
        recommended_waystone_tier=12,
        key_drops=("고유 보스 드롭", "상위 경로석", "디바인급 보상"),
        strategy_tip_ko="단일 폭딜(무기 세트 I 저격)과 높은 사망 0회 안정성이 확인됐을 때 도전합니다.",
    ),
)


class GameKnowledgeBase:
    """Offline-first + live-cacheable PoE2 knowledge base for zero-trial-and-error AI decisions."""

    def __init__(
        self,
        data_dir: Optional[Path | str] = None,
        cache_path: Optional[Path | str] = None,
    ) -> None:
        self._lock = Lock()
        default_data_dir = Path(__file__).resolve().parent.parent / "data"
        self.data_dir = Path(data_dir) if data_dir is not None else default_data_dir
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._snapshot = CurrencyRateSnapshot(
            league="Standard",
            rates_ex=dict(DEFAULT_CURRENCY_RATES_EX),
            source="offline_fallback",
            updated_at="",
        )
        self._item_eval_rules: Dict[str, Any] = {}
        self._passive_progression: Dict[str, Any] = {}
        self._skill_gem_guide: Dict[str, Any] = {}
        self._load_bundled_json_guides()
        self._load_disk_cache()

    def _load_bundled_json_guides(self) -> None:
        targets = (
            ("item_eval_rules.json", "_item_eval_rules"),
            ("passive_progression.json", "_passive_progression"),
            ("skill_gem_guide.json", "_skill_gem_guide"),
        )
        for filename, attr in targets:
            p = self.data_dir / filename
            if not p.is_file():
                continue
            try:
                loaded = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(loaded, dict):
                    setattr(self, attr, loaded)
            except Exception:
                pass

    def _load_disk_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, dict) and isinstance(raw.get("rates_ex"), dict):
                merged = dict(DEFAULT_CURRENCY_RATES_EX)
                for k, v in raw["rates_ex"].items():
                    if isinstance(v, (int, float)) and v > 0.0:
                        merged[normalize_currency_key(k)] = float(v)
                self._snapshot = CurrencyRateSnapshot(
                    league=str(raw.get("league") or "Standard"),
                    rates_ex=merged,
                    source="cached",
                    updated_at=str(raw.get("updated_at") or ""),
                )
        except Exception:
            pass

    def _save_disk_cache(self, snap: CurrencyRateSnapshot) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "league": snap.league,
                        "rates_ex": snap.rates_ex,
                        "source": snap.source,
                        "updated_at": snap.updated_at,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(self.cache_path)
        except Exception:
            pass

    def get_rate_snapshot(self) -> CurrencyRateSnapshot:
        with self._lock:
            return self._snapshot

    def update_currency_rates(
        self,
        rates_ex: Dict[str, float],
        *,
        league: Optional[str] = None,
        source: str = "poe2scout_live",
    ) -> CurrencyRateSnapshot:
        with self._lock:
            merged = dict(self._snapshot.rates_ex)
            for k, v in (rates_ex or {}).items():
                if isinstance(v, (int, float)) and v > 0.0:
                    merged[normalize_currency_key(k)] = float(v)
            snap = CurrencyRateSnapshot(
                league=str(league or self._snapshot.league),
                rates_ex=merged,
                source=source,
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            self._snapshot = snap
        self._save_disk_cache(snap)
        return snap

    def refresh_rates(self, client: Any = None) -> CurrencyRateSnapshot:
        """Optionally refresh rates from TradePriceClient (poe2scout); keeps offline/cached rates on failure."""
        try:
            if client is None:
                from trade_price import TradePriceClient  # type: ignore

                client = TradePriceClient()
            league, divine_rate = client.get_current_league_info()
            updates: Dict[str, float] = {"exalted": 1.0}
            if isinstance(divine_rate, (int, float)) and divine_rate > 0.0:
                updates["divine"] = float(divine_rate)
            table = client._get_currency_table(league)
            if isinstance(table, list):
                for row in table:
                    if not isinstance(row, dict):
                        continue
                    txt = str(row.get("Text") or "").strip().lower()
                    cur_price = row.get("CurrentPrice")
                    if txt and isinstance(cur_price, (int, float)) and cur_price > 0.0:
                        key = normalize_currency_key(txt)
                        updates[key] = float(cur_price)
            return self.update_currency_rates(updates, league=league, source="poe2scout_live")
        except Exception:
            return self.get_rate_snapshot()

    def lookup_item_market_price_ex(
        self,
        item_name: str,
        *,
        market_quote: Optional[float] = None,
        client: Any = None,
        item_class: str = "",
        rarity: str = "",
    ) -> Tuple[Optional[float], str]:
        """Resolve an item's market price in Exalted via direct quote -> live client -> offline catalog."""
        if isinstance(market_quote, (int, float)) and market_quote >= 0.0:
            return float(market_quote), "provided_quote"

        if client is not None:
            try:
                q = client.lookup(item_name, item_class=item_class, rarity=rarity)
                ex_val = getattr(q, "exalt_value", None)
                if getattr(q, "found", False) and isinstance(ex_val, (int, float)) and ex_val >= 0.0:
                    return float(ex_val), str(getattr(q, "source", "live_client") or "live_client")
            except Exception:
                pass

        norm = str(item_name or "").strip().lower()
        for key, est in _OFFLINE_ITEM_PRICE_ESTIMATES_EX.items():
            if key.lower() in norm:
                return float(est), "offline_catalog"
        base_eval = self.evaluate_base_item(item_name)
        if base_eval.matched:
            return float(base_eval.base_opportunity_cost_ex), "offline_base_catalog"
        return None, "unknown"

    def evaluate_base_item(
        self,
        base_name: str,
        *,
        ilvl: int = 81,
        slot: Optional[str] = None,
    ) -> BaseEvaluationResult:
        """Evaluate whether a base item is worth crafting and estimate its opportunity cost."""
        norm = str(base_name or "").strip().lower()
        slot_low = str(slot or "").strip().lower()
        for meta in _OFFLINE_BASE_CATALOG:
            if slot_low and meta.slot != slot_low:
                continue
            if any(kw.lower() in norm for kw in meta.keywords):
                ilvl_ok = int(ilvl) >= int(meta.min_ilvl_high_tier)
                high_val = bool(meta.high_value_base and ilvl_ok)
                return BaseEvaluationResult(
                    base_name=meta.name_ko,
                    matched=True,
                    slot=meta.slot,
                    ilvl=int(ilvl),
                    is_high_value_base=high_val,
                    ilvl_meets_high_tier=ilvl_ok,
                    base_opportunity_cost_ex=meta.base_opportunity_cost_ex if ilvl_ok else round(meta.base_opportunity_cost_ex * 0.4, 4),
                    expected_good_craft_value_ex=meta.expected_good_craft_value_ex if ilvl_ok else round(meta.expected_good_craft_value_ex * 0.35, 4),
                    recommended_orbs=meta.recommended_orbs,
                    reason="high_value_crafting_base" if high_val else ("low_ilvl_base" if meta.high_value_base else "low_value_base"),
                )

        # Fallback to bundled item_eval_rules.json slot presence if available
        if slot_low and isinstance(self._item_eval_rules.get("slots"), dict) and slot_low in self._item_eval_rules["slots"]:
            ilvl_ok = int(ilvl) >= 75
            return BaseEvaluationResult(
                base_name=str(base_name or slot_low),
                matched=True,
                slot=slot_low,
                ilvl=int(ilvl),
                is_high_value_base=ilvl_ok,
                ilvl_meets_high_tier=ilvl_ok,
                base_opportunity_cost_ex=1.0 if ilvl_ok else 0.3,
                expected_good_craft_value_ex=8.0 if ilvl_ok else 2.5,
                recommended_orbs=("alchemy", "exalted"),
                reason="eval_rules_slot_match" if ilvl_ok else "low_ilvl_base",
            )

        return BaseEvaluationResult(
            base_name=str(base_name or "unknown"),
            matched=False,
            slot=slot_low or "unknown",
            ilvl=int(ilvl),
            is_high_value_base=False,
            ilvl_meets_high_tier=int(ilvl) >= 78,
            base_opportunity_cost_ex=0.5,
            expected_good_craft_value_ex=2.0,
            recommended_orbs=("alchemy",),
            reason="unknown_base",
        )

    def estimate_craft_expected_cost(
        self,
        orb_counts: Optional[Dict[str, float]] = None,
        *,
        target_tier: str = "T2",
        ilvl: int = 81,
        attempts_multiplier: Optional[float] = None,
    ) -> float:
        """Estimate expected Exalted crafting cost from orb recipes, live/offline rates, and mod-tier odds."""
        snap = self.get_rate_snapshot()
        recipe = dict(orb_counts) if orb_counts else {"alchemy": 1.0, "exalted": 2.0}
        raw_cost = sum(snap.to_exalted(orb, float(qty)) for orb, qty in recipe.items() if float(qty) > 0.0)
        tier_mult = float(
            attempts_multiplier
            if isinstance(attempts_multiplier, (int, float)) and attempts_multiplier > 0.0
            else _MOD_TIER_COST_MULTIPLIERS.get(str(target_tier or "T2").upper(), 1.0)
        )
        if int(ilvl) < 70 and str(target_tier or "").upper() == "T1":
            tier_mult *= 2.0  # low ilvl cannot cleanly hit T1
        return round(raw_cost * tier_mult, 4)

    def get_slot_good_mods(self, slot: str) -> List[Dict[str, Any]]:
        slots = self._item_eval_rules.get("slots") if isinstance(self._item_eval_rules, dict) else None
        if isinstance(slots, dict):
            entry = slots.get(str(slot or "").strip().lower())
            if isinstance(entry, dict) and isinstance(entry.get("good_mods"), list):
                return [dict(m) for m in entry["good_mods"] if isinstance(m, dict)]
        return []

    def get_passive_synergy_recommendations(
        self,
        *,
        axis: str = "dps",
        weapon_family: str = "bow",
        weapon_set: Optional[str] = None,
    ) -> List[PassiveGemSynergyMeta]:
        ax = str(axis or "dps").strip().lower()
        fam = str(weapon_family or "bow").strip().lower()
        ws = str(weapon_set).strip().upper() if weapon_set else None
        out = [
            item
            for item in _OFFLINE_SYNERGY_CATALOG
            if item.axis == ax
            and item.weapon_family == fam
            and (ws is None or item.weapon_set in (ws, "both"))
        ]
        if not out:
            out = [item for item in _OFFLINE_SYNERGY_CATALOG if item.axis == ax]
        # Enrich with skill_gem_guide.json active/support options if loaded on disk
        gems_list = self._skill_gem_guide.get("gems") if isinstance(self._skill_gem_guide, dict) else None
        if out and isinstance(gems_list, list):
            enriched: List[PassiveGemSynergyMeta] = []
            for item in out:
                extra_supports: List[str] = list(item.support_gems_ko)
                for g in gems_list:
                    if not isinstance(g, dict):
                        continue
                    if str(g.get("name_ko") or "") in item.active_gems_ko:
                        for sup in g.get("recommended_supports") or []:
                            if sup not in extra_supports:
                                extra_supports.append(str(sup))
                enriched.append(
                    PassiveGemSynergyMeta(
                        axis=item.axis,
                        weapon_family=item.weapon_family,
                        weapon_set=item.weapon_set,
                        passive_nodes_ko=item.passive_nodes_ko,
                        active_gems_ko=item.active_gems_ko,
                        support_gems_ko=tuple(extra_supports[:6]),
                        rationale_ko=item.rationale_ko,
                    )
                )
            return enriched
        return out

    def get_content_meta(self, content_type: str) -> Optional[EndgameContentMeta]:
        key = str(content_type or "").strip().lower()
        for item in _OFFLINE_ENDGAME_CONTENT_CATALOG:
            if item.content_type == key:
                return item
        return None

    def rank_contents_by_safety_and_profit(
        self,
        *,
        current_tier: int = 1,
        max_risk: float = 0.75,
    ) -> List[EndgameContentMeta]:
        candidates = [
            item
            for item in _OFFLINE_ENDGAME_CONTENT_CATALOG
            if item.min_waystone_tier <= max(1, int(current_tier)) and item.risk_score <= float(max_risk)
        ]
        if not candidates:
            candidates = [_OFFLINE_ENDGAME_CONTENT_CATALOG[0]]
        candidates.sort(key=lambda m: m.base_cph_ex * (1.0 - m.risk_score * 0.35), reverse=True)
        return candidates
