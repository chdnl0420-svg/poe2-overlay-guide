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

    def __init__(self, root: Optional[Path | str] = None) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self._lock = Lock()
        self._recipe_stats: Dict[str, Dict[str, float]] = {}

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
    if s["content_runs"] <= 0 and s["craft_attempts"] <= 0:
        return ""
    parts: List[str] = []
    if s["content_runs"] > 0:
        best_ko = CONTENT_LABELS_KO.get(str(s["best_content"] or ""), str(s["best_content"] or ""))
        parts.append(f"시간당 커런시 {s['overall_currency_per_hour']:.1f}/h (최고 {best_ko} {s['best_content_cph']:.1f}/h)")
    if s["craft_attempts"] > 0:
        parts.append(f"크래프팅 {s['craft_wins']}/{s['craft_attempts']}승 (순이익 {s['net_craft_profit']:+.1f})")
    return "엔드게임·크래프팅: " + " · ".join(parts)
