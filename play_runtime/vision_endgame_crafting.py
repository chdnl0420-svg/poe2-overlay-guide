"""Autonomous Endgame Content Farming & Crafting Researcher with Currency/Hour as the Top-Level Objective."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid

try:
    from .vision_game_knowledge import GameKnowledgeBase
except Exception:  # pragma: no cover
    GameKnowledgeBase = None  # type: ignore


class CraftEconomicAction(StrEnum):
    CRAFT_CHEAPER_THAN_MARKET = "craft_cheaper_than_market"
    BUY_FROM_MARKET = "buy_from_market"
    CRAFT_UNAVAILABLE_UPGRADE = "craft_unavailable_upgrade"
    PROFIT_CRAFT_FOR_SALE = "profit_craft_for_sale"
    HOLD_OR_SKIP = "hold_or_skip"
    BLOCKED = "blocked"


class EndgameContentType(StrEnum):
    ATLAS_STANDARD = "atlas_standard"
    BREACH = "breach"
    RITUAL = "ritual"
    EXPEDITION = "expedition"
    DELIRIUM = "delirium"
    BOSS = "boss"


CONTENT_LABELS_KO: Dict[str, str] = {
    str(EndgameContentType.ATLAS_STANDARD): "일반 아틀라스",
    str(EndgameContentType.BREACH): "균열",
    str(EndgameContentType.RITUAL): "의식",
    str(EndgameContentType.EXPEDITION): "탐험",
    str(EndgameContentType.DELIRIUM): "환영",
    str(EndgameContentType.BOSS): "보스",
}


@dataclass(frozen=True)
class ContentRunRecord:
    content_type: EndgameContentType
    duration_sec: float
    gross_currency: float
    investment_cost: float = 0.0
    deaths: int = 0
    ui_completed: bool = True
    passive_experiment_id: Optional[str] = None


@dataclass(frozen=True)
class ContentRecommendation:
    content_type: EndgameContentType
    expected_currency_per_hour: float
    survival_rate: float
    runs: int
    reason: str


@dataclass(frozen=True)
class CraftTargetItem:
    item_id: str
    name: str
    base_value: float
    equipped: bool = False
    in_equipped_region: bool = False
    base_name: Optional[str] = None
    slot: str = ""
    ilvl: int = 81


@dataclass(frozen=True)
class CraftingEconomicDecision:
    decision: CraftEconomicAction
    recommended: bool
    reason: str
    market_price_ex: Optional[float]
    market_supply: int
    expected_craft_cost_ex: float
    base_opportunity_cost_ex: float
    expected_sale_price_ex: float
    net_expected_profit_ex: float
    craft_roi: float
    high_value_base: bool
    blocked_reason: Optional[str] = None
    knowledge_source: str = "offline_fallback"


@dataclass(frozen=True)
class CraftingHypothesis:
    craft_id: str
    recipe_name: str
    target_item: CraftTargetItem
    orb_cost: float
    expected_value_after: float
    expected_cph_gain: float = 0.0
    action: str = "craft"  # "craft" | "upgrade" | "destroy" | "drop_ground" | "sell_equipped"
    blocked_reason: Optional[str] = None


@dataclass(frozen=True)
class CraftingOutcome:
    craft_id: str
    recipe_name: str
    net_currency_profit: float
    cph_delta: float
    total_score: float
    adopted: bool
    reason: str


def compute_net_currency_per_hour(
    gross_currency: float,
    investment_cost: float,
    duration_sec: float,
) -> float:
    """Top-level objective: net currency earned per hour."""
    hours = max(10.0, float(duration_sec)) / 3600.0
    net = float(gross_currency) - float(investment_cost)
    return round(net / hours, 4)


def check_crafting_item_safety(
    item: CraftTargetItem,
    *,
    action: str = "craft",
    destroy_confirm_open: bool = False,
) -> Tuple[bool, str]:
    """Minimal irreversible-loss hard guard: NEVER destroy, drop, sell, or brick currently equipped gear."""
    if destroy_confirm_open:
        return False, "destroy_confirm_open"
    act = str(action or "").strip().lower()
    if act in ("destroy", "drop_ground"):
        return False, f"irreversible_action_blocked:{act}"
    if item.equipped or item.in_equipped_region:
        return False, "equipped_item_protected"
    return True, "ok"


def _atomic_append_jsonl(path: Path, entry: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(existing + line, encoding="utf-8")
    tmp.replace(path)


class EndgameContentAdvisor:
    """Learns net currency/hour across Breach/Ritual/Expedition/Delirium/Boss and picks the highest-yield content."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        exploration_bonus: float = 15.0,
        death_time_penalty_sec: float = 45.0,
    ) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self.exploration_bonus = max(0.0, float(exploration_bonus))
        self.death_time_penalty_sec = max(0.0, float(death_time_penalty_sec))
        self._lock = Lock()
        self._stats: Dict[str, Dict[str, float]] = {}
        self._total_runs: int = 0
        self._total_net_currency: float = 0.0
        self._total_duration_sec: float = 0.0

    @property
    def log_path(self) -> Path:
        return self.root / "endgame_crafting_experiment" / "session.jsonl"

    def record_run(self, rec: ContentRunRecord) -> float:
        """Record a completed content run and return its effective net currency/hour."""
        effective_sec = max(10.0, float(rec.duration_sec)) + max(0, int(rec.deaths)) * self.death_time_penalty_sec
        net_currency = float(rec.gross_currency) - float(rec.investment_cost)
        cph = compute_net_currency_per_hour(rec.gross_currency, rec.investment_cost, effective_sec)
        key = str(rec.content_type)
        with self._lock:
            bucket = self._stats.setdefault(
                key,
                {"runs": 0.0, "net_currency": 0.0, "effective_sec": 0.0, "deaths": 0.0, "cph_sum": 0.0},
            )
            bucket["runs"] += 1.0
            bucket["net_currency"] += net_currency
            bucket["effective_sec"] += effective_sec
            bucket["deaths"] += float(max(0, int(rec.deaths)))
            bucket["cph_sum"] += cph
            self._total_runs += 1
            self._total_net_currency += net_currency
            self._total_duration_sec += effective_sec

        try:
            _atomic_append_jsonl(
                self.log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "kind": "content_run",
                    "content_type": key,
                    "duration_sec": float(rec.duration_sec),
                    "gross_currency": float(rec.gross_currency),
                    "investment_cost": float(rec.investment_cost),
                    "net_currency": round(net_currency, 4),
                    "currency_per_hour": cph,
                    "deaths": int(rec.deaths),
                    "ui_completed": bool(rec.ui_completed),
                    "passive_experiment_id": rec.passive_experiment_id,
                },
            )
        except Exception:
            pass
        return cph

    def recommend_best_content(
        self,
        available: Iterable[EndgameContentType] = (
            EndgameContentType.BREACH,
            EndgameContentType.RITUAL,
            EndgameContentType.EXPEDITION,
            EndgameContentType.DELIRIUM,
            EndgameContentType.BOSS,
            EndgameContentType.ATLAS_STANDARD,
        ),
        *,
        explore_untried: bool = True,
    ) -> ContentRecommendation:
        """Select the endgame content maximizing net currency/hour (with UCB exploration for untried mechanics)."""
        pool = list(available)
        if not pool:
            pool = [EndgameContentType.ATLAS_STANDARD]

        with self._lock:
            if explore_untried:
                for ct in pool:
                    if str(ct) not in self._stats:
                        return ContentRecommendation(
                            content_type=ct,
                            expected_currency_per_hour=0.0,
                            survival_rate=1.0,
                            runs=0,
                            reason="explore_untried_content",
                        )

            best_ct = pool[0]
            best_ucb = -1e18
            best_cph = 0.0
            best_surv = 1.0
            best_runs = 0
            total_n = max(1, self._total_runs)

            for ct in pool:
                b = self._stats.get(str(ct))
                if not b or b["runs"] <= 0:
                    cph = 0.0
                    surv = 1.0
                    runs = 0
                    ucb = self.exploration_bonus
                else:
                    runs = int(b["runs"])
                    cph = round(b["net_currency"] / max(10.0 / 3600.0, b["effective_sec"] / 3600.0), 4)
                    surv = round(max(0.0, 1.0 - (b["deaths"] / max(1.0, b["runs"]))), 4)
                    ucb = cph + self.exploration_bonus * math.sqrt(math.log(total_n + 1.0) / float(runs))
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_ct = ct
                    best_cph = cph
                    best_surv = surv
                    best_runs = runs

            return ContentRecommendation(
                content_type=best_ct,
                expected_currency_per_hour=best_cph,
                survival_rate=best_surv,
                runs=best_runs,
                reason="highest_currency_per_hour",
            )

    def overall_currency_per_hour(self) -> float:
        with self._lock:
            if self._total_duration_sec <= 0.0:
                return 0.0
            return round(self._total_net_currency / (self._total_duration_sec / 3600.0), 4)


class CraftingUpgradePlanner:
    """Autonomous crafting & gear upgrade researcher optimizing net currency value & currency/hour."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        knowledge_base: Optional[Any] = None,
    ) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self.knowledge_base = knowledge_base if knowledge_base is not None else (
            GameKnowledgeBase() if GameKnowledgeBase is not None else None
        )
        self._lock = Lock()
        self._recipe_stats: Dict[str, Dict[str, float]] = {}

    def decide_craft_or_buy(
        self,
        *,
        target_item: CraftTargetItem,
        available_currency: float,
        market_price_ex: Optional[float] = None,
        market_supply: int = 1,
        orb_counts: Optional[Dict[str, float]] = None,
        expected_craft_cost_ex: Optional[float] = None,
        expected_sale_price_ex: Optional[float] = None,
        purpose: str = "upgrade",  # "upgrade" | "profit"
        for_sale: bool = False,
        min_flip_roi: float = 0.35,
        target_tier: str = "T2",
        action: str = "craft",
        destroy_confirm_open: bool = False,
        log_decision: bool = False,
    ) -> CraftingEconomicDecision:
        """Apply the 3 crafting opportunity-cost principles: buy vs craft, craft if no supply, profit craft high-value base."""
        kb = self.knowledge_base
        base_query = target_item.base_name or target_item.name
        base_eval = (
            kb.evaluate_base_item(base_query, ilvl=target_item.ilvl, slot=target_item.slot or None)
            if kb is not None
            else None
        )
        high_val_base = bool(base_eval.is_high_value_base) if base_eval is not None else False
        base_opp_cost = (
            float(target_item.base_value)
            if float(target_item.base_value) > 0.0
            else (float(base_eval.base_opportunity_cost_ex) if base_eval is not None else 0.0)
        )
        craft_cost = (
            float(expected_craft_cost_ex)
            if isinstance(expected_craft_cost_ex, (int, float)) and expected_craft_cost_ex >= 0.0
            else (
                kb.estimate_craft_expected_cost(orb_counts, target_tier=target_tier, ilvl=target_item.ilvl)
                if kb is not None
                else 2.0
            )
        )
        sale_est = (
            float(expected_sale_price_ex)
            if isinstance(expected_sale_price_ex, (int, float)) and expected_sale_price_ex >= 0.0
            else (float(base_eval.expected_good_craft_value_ex) if base_eval is not None else 0.0)
        )
        rate_source = kb.get_rate_snapshot().source if kb is not None else "manual"

        def _finish(dec: CraftingEconomicDecision) -> CraftingEconomicDecision:
            if log_decision:
                try:
                    _atomic_append_jsonl(
                        self.log_path,
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "kind": "economic_decision",
                            "item_id": target_item.item_id,
                            "item_name": target_item.name,
                            "decision": str(dec.decision),
                            "recommended": dec.recommended,
                            "market_price_ex": dec.market_price_ex,
                            "market_supply": dec.market_supply,
                            "expected_craft_cost_ex": dec.expected_craft_cost_ex,
                            "base_opportunity_cost_ex": dec.base_opportunity_cost_ex,
                            "expected_sale_price_ex": dec.expected_sale_price_ex,
                            "net_expected_profit_ex": dec.net_expected_profit_ex,
                            "craft_roi": dec.craft_roi,
                            "high_value_base": dec.high_value_base,
                            "blocked_reason": dec.blocked_reason,
                            "reason": dec.reason,
                        },
                    )
                except Exception:
                    pass
            return dec

        safe, safe_reason = check_crafting_item_safety(
            target_item,
            action=action,
            destroy_confirm_open=destroy_confirm_open,
        )
        if not safe:
            return _finish(
                CraftingEconomicDecision(
                    decision=CraftEconomicAction.BLOCKED,
                    recommended=False,
                    reason=safe_reason,
                    market_price_ex=market_price_ex,
                    market_supply=int(market_supply),
                    expected_craft_cost_ex=round(craft_cost, 4),
                    base_opportunity_cost_ex=round(base_opp_cost, 4),
                    expected_sale_price_ex=round(sale_est, 4),
                    net_expected_profit_ex=0.0,
                    craft_roi=0.0,
                    high_value_base=high_val_base,
                    blocked_reason=safe_reason,
                    knowledge_source=rate_source,
                )
            )

        is_profit_mode = for_sale or str(purpose or "").strip().lower() == "profit"
        net_flip_profit = round(sale_est - craft_cost - base_opp_cost, 4)
        craft_roi = round(net_flip_profit / max(0.01, craft_cost), 4)

        # Principle 3: High-value base small-craft for profit flip
        if is_profit_mode:
            if not high_val_base:
                return _finish(
                    CraftingEconomicDecision(
                        decision=CraftEconomicAction.HOLD_OR_SKIP,
                        recommended=False,
                        reason="base_not_high_value_for_profit_craft",
                        market_price_ex=market_price_ex,
                        market_supply=int(market_supply),
                        expected_craft_cost_ex=round(craft_cost, 4),
                        base_opportunity_cost_ex=round(base_opp_cost, 4),
                        expected_sale_price_ex=round(sale_est, 4),
                        net_expected_profit_ex=net_flip_profit,
                        craft_roi=craft_roi,
                        high_value_base=False,
                        knowledge_source=rate_source,
                    )
                )
            if float(available_currency) < craft_cost:
                return _finish(
                    CraftingEconomicDecision(
                        decision=CraftEconomicAction.BLOCKED,
                        recommended=False,
                        reason="insufficient_currency",
                        market_price_ex=market_price_ex,
                        market_supply=int(market_supply),
                        expected_craft_cost_ex=round(craft_cost, 4),
                        base_opportunity_cost_ex=round(base_opp_cost, 4),
                        expected_sale_price_ex=round(sale_est, 4),
                        net_expected_profit_ex=net_flip_profit,
                        craft_roi=craft_roi,
                        high_value_base=True,
                        blocked_reason="insufficient_currency",
                        knowledge_source=rate_source,
                    )
                )
            if net_flip_profit > 0.0 and craft_roi >= float(min_flip_roi):
                return _finish(
                    CraftingEconomicDecision(
                        decision=CraftEconomicAction.PROFIT_CRAFT_FOR_SALE,
                        recommended=True,
                        reason="high_roi_profit_craft_on_good_base",
                        market_price_ex=market_price_ex,
                        market_supply=int(market_supply),
                        expected_craft_cost_ex=round(craft_cost, 4),
                        base_opportunity_cost_ex=round(base_opp_cost, 4),
                        expected_sale_price_ex=round(sale_est, 4),
                        net_expected_profit_ex=net_flip_profit,
                        craft_roi=craft_roi,
                        high_value_base=True,
                        knowledge_source=rate_source,
                    )
                )
            return _finish(
                CraftingEconomicDecision(
                    decision=CraftEconomicAction.HOLD_OR_SKIP,
                    recommended=False,
                    reason="insufficient_profit_roi",
                    market_price_ex=market_price_ex,
                    market_supply=int(market_supply),
                    expected_craft_cost_ex=round(craft_cost, 4),
                    base_opportunity_cost_ex=round(base_opp_cost, 4),
                    expected_sale_price_ex=round(sale_est, 4),
                    net_expected_profit_ex=net_flip_profit,
                    craft_roi=craft_roi,
                    high_value_base=True,
                    knowledge_source=rate_source,
                )
            )

        # Principle 2: Zero market supply -> craft unavailable upgrade directly
        supply = max(0, int(market_supply))
        if supply == 0 or market_price_ex is None:
            if float(available_currency) < craft_cost:
                return _finish(
                    CraftingEconomicDecision(
                        decision=CraftEconomicAction.BLOCKED,
                        recommended=False,
                        reason="insufficient_currency",
                        market_price_ex=market_price_ex,
                        market_supply=supply,
                        expected_craft_cost_ex=round(craft_cost, 4),
                        base_opportunity_cost_ex=round(base_opp_cost, 4),
                        expected_sale_price_ex=round(sale_est, 4),
                        net_expected_profit_ex=net_flip_profit,
                        craft_roi=craft_roi,
                        high_value_base=high_val_base,
                        blocked_reason="insufficient_currency",
                        knowledge_source=rate_source,
                    )
                )
            return _finish(
                CraftingEconomicDecision(
                    decision=CraftEconomicAction.CRAFT_UNAVAILABLE_UPGRADE,
                    recommended=True,
                    reason="no_market_supply_craft_directly",
                    market_price_ex=market_price_ex,
                    market_supply=supply,
                    expected_craft_cost_ex=round(craft_cost, 4),
                    base_opportunity_cost_ex=round(base_opp_cost, 4),
                    expected_sale_price_ex=round(sale_est, 4),
                    net_expected_profit_ex=net_flip_profit,
                    craft_roi=craft_roi,
                    high_value_base=high_val_base,
                    knowledge_source=rate_source,
                )
            )

        # Principle 1: Opportunity-cost comparison (market price vs expected crafting cost)
        mkt_px = float(market_price_ex)
        if mkt_px > craft_cost:
            if float(available_currency) < craft_cost:
                return _finish(
                    CraftingEconomicDecision(
                        decision=CraftEconomicAction.BLOCKED,
                        recommended=False,
                        reason="insufficient_currency",
                        market_price_ex=mkt_px,
                        market_supply=supply,
                        expected_craft_cost_ex=round(craft_cost, 4),
                        base_opportunity_cost_ex=round(base_opp_cost, 4),
                        expected_sale_price_ex=round(sale_est, 4),
                        net_expected_profit_ex=round(mkt_px - craft_cost, 4),
                        craft_roi=round((mkt_px - craft_cost) / max(0.01, craft_cost), 4),
                        high_value_base=high_val_base,
                        blocked_reason="insufficient_currency",
                        knowledge_source=rate_source,
                    )
                )
            savings = round(mkt_px - craft_cost, 4)
            return _finish(
                CraftingEconomicDecision(
                    decision=CraftEconomicAction.CRAFT_CHEAPER_THAN_MARKET,
                    recommended=True,
                    reason="market_price_exceeds_expected_craft_cost",
                    market_price_ex=mkt_px,
                    market_supply=supply,
                    expected_craft_cost_ex=round(craft_cost, 4),
                    base_opportunity_cost_ex=round(base_opp_cost, 4),
                    expected_sale_price_ex=round(sale_est, 4),
                    net_expected_profit_ex=savings,
                    craft_roi=round(savings / max(0.01, craft_cost), 4),
                    high_value_base=high_val_base,
                    knowledge_source=rate_source,
                )
            )

        # Market purchase is cheaper than crafting expected cost
        if float(available_currency) < mkt_px:
            return _finish(
                CraftingEconomicDecision(
                    decision=CraftEconomicAction.BLOCKED,
                    recommended=False,
                    reason="insufficient_currency",
                    market_price_ex=mkt_px,
                    market_supply=supply,
                    expected_craft_cost_ex=round(craft_cost, 4),
                    base_opportunity_cost_ex=round(base_opp_cost, 4),
                    expected_sale_price_ex=round(sale_est, 4),
                    net_expected_profit_ex=round(craft_cost - mkt_px, 4),
                    craft_roi=0.0,
                    high_value_base=high_val_base,
                    blocked_reason="insufficient_currency",
                    knowledge_source=rate_source,
                )
            )
        return _finish(
            CraftingEconomicDecision(
                decision=CraftEconomicAction.BUY_FROM_MARKET,
                recommended=True,
                reason="market_purchase_cheaper_than_crafting",
                market_price_ex=mkt_px,
                market_supply=supply,
                expected_craft_cost_ex=round(craft_cost, 4),
                base_opportunity_cost_ex=round(base_opp_cost, 4),
                expected_sale_price_ex=round(sale_est, 4),
                net_expected_profit_ex=round(craft_cost - mkt_px, 4),
                craft_roi=0.0,
                high_value_base=high_val_base,
                knowledge_source=rate_source,
            )
        )

    @property
    def log_path(self) -> Path:
        return self.root / "endgame_crafting_experiment" / "session.jsonl"

    def propose_craft(
        self,
        *,
        recipe_name: str,
        target_item: CraftTargetItem,
        available_currency: float,
        orb_cost: float,
        expected_value_after: float,
        expected_cph_gain: float = 0.0,
        action: str = "craft",
        destroy_confirm_open: bool = False,
    ) -> CraftingHypothesis:
        """Propose a crafting/upgrade experiment while hard-blocking irreversible equipped gear loss."""
        cid = f"craft_{uuid.uuid4().hex[:10]}"
        safe, reason = check_crafting_item_safety(
            target_item,
            action=action,
            destroy_confirm_open=destroy_confirm_open,
        )
        if not safe:
            return CraftingHypothesis(
                craft_id=cid,
                recipe_name=recipe_name,
                target_item=target_item,
                orb_cost=float(orb_cost),
                expected_value_after=float(expected_value_after),
                expected_cph_gain=float(expected_cph_gain),
                action=action,
                blocked_reason=reason,
            )
        if float(available_currency) < float(orb_cost):
            return CraftingHypothesis(
                craft_id=cid,
                recipe_name=recipe_name,
                target_item=target_item,
                orb_cost=float(orb_cost),
                expected_value_after=float(expected_value_after),
                expected_cph_gain=float(expected_cph_gain),
                action=action,
                blocked_reason="insufficient_currency",
            )
        return CraftingHypothesis(
            craft_id=cid,
            recipe_name=recipe_name,
            target_item=target_item,
            orb_cost=float(orb_cost),
            expected_value_after=float(expected_value_after),
            expected_cph_gain=float(expected_cph_gain),
            action=action,
            blocked_reason=None,
        )

    def evaluate_craft(
        self,
        hypothesis: CraftingHypothesis,
        *,
        actual_value_after: float,
        before_cph: float = 0.0,
        after_cph: float = 0.0,
    ) -> CraftingOutcome:
        """Evaluate crafting outcome by net currency profit and currency/hour uplift."""
        net_profit = round(float(actual_value_after) - float(hypothesis.target_item.base_value) - float(hypothesis.orb_cost), 4)
        cph_delta = round(float(after_cph) - float(before_cph), 4)
        total_score = round(net_profit + cph_delta * 0.5, 4)
        adopted = total_score > 0.0
        reason = "profitable_craft_or_cph_gain" if adopted else "negative_ev_craft"

        with self._lock:
            b = self._recipe_stats.setdefault(
                hypothesis.recipe_name,
                {"attempts": 0.0, "wins": 0.0, "net_profit": 0.0, "cph_delta": 0.0},
            )
            b["attempts"] += 1.0
            if adopted:
                b["wins"] += 1.0
            b["net_profit"] += net_profit
            b["cph_delta"] += cph_delta

        try:
            _atomic_append_jsonl(
                self.log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "kind": "craft_outcome",
                    "craft_id": hypothesis.craft_id,
                    "recipe_name": hypothesis.recipe_name,
                    "item_id": hypothesis.target_item.item_id,
                    "orb_cost": float(hypothesis.orb_cost),
                    "base_value": float(hypothesis.target_item.base_value),
                    "actual_value_after": float(actual_value_after),
                    "net_currency_profit": net_profit,
                    "cph_delta": cph_delta,
                    "total_score": total_score,
                    "adopted": adopted,
                    "reason": reason,
                },
            )
        except Exception:
            pass

        return CraftingOutcome(
            craft_id=hypothesis.craft_id,
            recipe_name=hypothesis.recipe_name,
            net_currency_profit=net_profit,
            cph_delta=cph_delta,
            total_score=total_score,
            adopted=adopted,
            reason=reason,
        )

    def recipe_summary(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self._recipe_stats.items()}


def summarize_endgame_crafting_progress(root: Path | str) -> Dict[str, Any]:
    """Aggregate endgame content currency/hr & crafting profit from session.jsonl."""
    log_path = Path(root) / "endgame_crafting_experiment" / "session.jsonl"
    out: Dict[str, Any] = {
        "content_runs": 0,
        "craft_attempts": 0,
        "craft_wins": 0,
        "net_craft_profit": 0.0,
        "overall_currency_per_hour": 0.0,
        "best_content": None,
        "best_content_cph": 0.0,
        "economic_decisions": 0,
        "buy_from_market_count": 0,
        "profit_craft_count": 0,
    }
    if not log_path.is_file():
        return out
    total_net = 0.0
    total_sec = 0.0
    by_content: Dict[str, Tuple[float, float]] = {}
    try:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            kind = row.get("kind")
            if kind == "content_run":
                out["content_runs"] += 1
                net = float(row.get("net_currency") or 0.0)
                dur = max(10.0, float(row.get("duration_sec") or 0.0))
                total_net += net
                total_sec += dur
                ct = str(row.get("content_type") or "atlas_standard")
                prev_n, prev_s = by_content.get(ct, (0.0, 0.0))
                by_content[ct] = (prev_n + net, prev_s + dur)
            elif kind == "craft_outcome":
                out["craft_attempts"] += 1
                if row.get("adopted") is True:
                    out["craft_wins"] += 1
                out["net_craft_profit"] = round(
                    float(out["net_craft_profit"]) + float(row.get("net_currency_profit") or 0.0), 4
                )
            elif kind == "economic_decision":
                out["economic_decisions"] += 1
                dec = str(row.get("decision") or "")
                if dec == str(CraftEconomicAction.BUY_FROM_MARKET):
                    out["buy_from_market_count"] += 1
                elif dec == str(CraftEconomicAction.PROFIT_CRAFT_FOR_SALE):
                    out["profit_craft_count"] += 1
    except Exception:
        pass

    if total_sec > 0.0:
        out["overall_currency_per_hour"] = round(total_net / (total_sec / 3600.0), 2)
    best_ct = None
    best_cph = -1e18
    for ct, (n, s) in by_content.items():
        if s <= 0.0:
            continue
        cph = round(n / (s / 3600.0), 2)
        if cph > best_cph:
            best_cph = cph
            best_ct = ct
    if best_ct is not None:
        out["best_content"] = best_ct
        out["best_content_cph"] = best_cph
    return out


def format_endgame_crafting_summary_line(root: Path | str) -> str:
    """Return a concise 1-line Korean summary highlighting net currency/hour (empty if no data)."""
    s = summarize_endgame_crafting_progress(root)
    if s["content_runs"] <= 0 and s["craft_attempts"] <= 0 and s["economic_decisions"] <= 0:
        return ""
    parts: List[str] = []
    if s["content_runs"] > 0:
        best_ko = CONTENT_LABELS_KO.get(str(s["best_content"] or ""), str(s["best_content"] or ""))
        parts.append(f"시간당 커런시 {s['overall_currency_per_hour']:.1f}/h (최고 {best_ko} {s['best_content_cph']:.1f}/h)")
    if s["craft_attempts"] > 0:
        parts.append(f"크래프팅 {s['craft_wins']}/{s['craft_attempts']}승 (순이익 {s['net_craft_profit']:+.1f})")
    if s["economic_decisions"] > 0:
        parts.append(
            f"경제판단 {s['economic_decisions']}건 (시장구매 {s['buy_from_market_count']} · 베이스장사 {s['profit_craft_count']})"
        )
    return "엔드게임·크래프팅: " + " · ".join(parts)
