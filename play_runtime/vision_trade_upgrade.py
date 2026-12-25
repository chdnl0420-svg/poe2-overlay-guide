"""Safe trade-market bow upgrade evaluation and isolated step reward scorer."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Tuple

PROTECTED_EQUIP_NAMES: Tuple[str, ...] = (
    "과부우박",
    "유황 창",
    "여우 그림자",
    "밤의 방랑자",
    "검은 심장",
)

_BLOCKED_ACTION_MODES = frozenset({
    "salvage",
    "discard",
    "drop",
    "destroy",
    "sell_equipped",
    "unequip_without_stash",
})

STEP_REWARDS: Dict[str, float] = {
    "trade_ui_opened": 0.10,
    "upgrade_candidate_verified": 0.25,
    "old_gear_stashed": 0.25,
    "upgraded_bow_equipped": 1.00,
    "npc_market_opened": 0.10,
    "item_listed_on_market": 0.20,
    "slash_trade_search_executed": 0.15,
    "unsafe_blocked": -1.00,
}

DEFAULT_CURRENCY_EXALTED_RATES: Dict[str, float] = {
    "exalted": 1.0,
    "chaos": 0.15,
    "divine": 60.0,
}
_CURRENCY_EXALTED_CAP_SCORE = 10.0
_CURRENCY_EXALTED_SCALE = 0.50

_LIFE_RE = re.compile(r"(?:최대 생명력|maximum Life)\s*\+?(\d+)", re.IGNORECASE)
_ELE_RES_RE = re.compile(r"(?:화염|냉기|번개|Fire|Cold|Lightning) 저항\s*\+?(\d+)%", re.IGNORECASE)
_ALL_RES_RE = re.compile(r"(?:모든 원소 저항|all Elemental Resistances)\s*\+?(\d+)%", re.IGNORECASE)
_CHAOS_RES_RE = re.compile(r"(?:카오스 저항|Chaos Resistance)\s*\+?(\d+)%", re.IGNORECASE)
_EVASION_RE = re.compile(r"(?:회피|Evasion Rating)\s*[:+]?\s*(\d+)", re.IGNORECASE)
_PROJ_LVL_RE = re.compile(r"(?:투사체 스킬|Projectile Skills).*?\+?(\d+)", re.IGNORECASE)
_SPIRIT_RE = re.compile(r"(?:정신력|Spirit)\s*[:+]?\s*(\d+)", re.IGNORECASE)


def _normalize_name(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def is_protected_gear_name(name: str) -> bool:
    """Return True if item name matches any protected core build item."""
    norm = _normalize_name(name)
    if not norm:
        return False
    return any(_normalize_name(p) in norm for p in PROTECTED_EQUIP_NAMES)


def _finite_nonneg(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return max(0.0, fval)
    return default


@dataclass(frozen=True)
class BowSnapshot:
    name: str
    dps: float
    life: float = 0.0
    resist_total: float = 0.0
    evasion: float = 0.0
    spirit: float = 0.0
    price_exalted: float = 0.0
    core_mods: Tuple[str, ...] = field(default_factory=tuple)
    raw_text: str = ""

    @property
    def survival_score(self) -> float:
        """Deterministic survival score from life, resistances, and evasion."""
        return round(self.life + self.resist_total * 2.0 + self.evasion * 0.05, 4)


@dataclass(frozen=True)
class BowUpgradeDecision:
    approved: bool
    unsafe_blocked: bool
    abort_required: bool
    reason: str
    offense_delta: float
    survival_delta: float
    price_exalted: float
    within_budget: bool
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TradeStepResult:
    cycle_id: str
    step: str
    accepted: bool
    reward: float
    total_score: float
    completed: bool
    unsafe_blocked: bool
    abort_required: bool
    reason: str


@dataclass(frozen=True)
class MarketSaleRewardResult:
    cycle_id: str
    sale_id: str
    currency: str
    net_gain: float
    exalted_equiv: float
    accepted: bool
    reward: float
    total_score: float
    reason: str


def _parse_raw_bow_text(raw_text: str) -> BowSnapshot:
    text = str(raw_text or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    name = ""
    for ln in lines[:4]:
        if not ln.startswith(("아이템 종류:", "희귀도:", "Item Class:", "Rarity:")):
            name = ln
            if len(lines) > 1:
                break

    dps = 0.0
    try:
        from rare_trade_search import _compute_weapon_dps  # type: ignore

        parsed_dps = _compute_weapon_dps(text)
        if parsed_dps is not None and math.isfinite(parsed_dps):
            dps = max(0.0, float(parsed_dps))
    except Exception:
        dps = 0.0

    life_m = _LIFE_RE.search(text)
    life = float(int(life_m.group(1))) if life_m else 0.0
    all_res_m = _ALL_RES_RE.search(text)
    res_total = float(int(all_res_m.group(1)) * 3) if all_res_m else 0.0
    for m in _ELE_RES_RE.finditer(text):
        res_total += float(int(m.group(1)))
    ch_m = _CHAOS_RES_RE.search(text)
    if ch_m:
        res_total += float(int(ch_m.group(1)))
    ev_m = _EVASION_RE.search(text)
    evasion = float(int(ev_m.group(1))) if ev_m else 0.0
    sp_m = _SPIRIT_RE.search(text)
    spirit = float(int(sp_m.group(1))) if sp_m else 0.0

    core_mods: List[str] = []
    proj_m = _PROJ_LVL_RE.search(text)
    if proj_m:
        core_mods.append(f"proj+{proj_m.group(1)}")

    return BowSnapshot(
        name=name or "활",
        dps=dps,
        life=life,
        resist_total=res_total,
        evasion=evasion,
        spirit=spirit,
        price_exalted=0.0,
        core_mods=tuple(core_mods),
        raw_text=text,
    )


def parse_bow_snapshot(item: BowSnapshot | Dict[str, Any] | str) -> BowSnapshot:
    """Normalize dict, raw Ctrl+C tooltip text, or BowSnapshot into BowSnapshot."""
    if isinstance(item, BowSnapshot):
        return item
    if isinstance(item, str):
        return _parse_raw_bow_text(item)
    if isinstance(item, dict):
        raw_text = str(item.get("raw_text") or "")
        base = _parse_raw_bow_text(raw_text) if raw_text else BowSnapshot(name="활", dps=0.0)
        core = item.get("core_mods")
        core_tuple = (
            tuple(str(m).strip() for m in core if str(m).strip())
            if isinstance(core, (list, tuple, set))
            else base.core_mods
        )
        return BowSnapshot(
            name=str(item.get("name") or base.name),
            dps=_finite_nonneg(item.get("dps"), base.dps),
            life=_finite_nonneg(item.get("life"), base.life),
            resist_total=_finite_nonneg(item.get("resist_total"), base.resist_total),
            evasion=_finite_nonneg(item.get("evasion"), base.evasion),
            spirit=_finite_nonneg(item.get("spirit"), base.spirit),
            price_exalted=_finite_nonneg(item.get("price_exalted"), base.price_exalted),
            core_mods=core_tuple,
            raw_text=raw_text,
        )
    raise TypeError("unsupported bow item format")


def _detect_unsafe_reason(
    cur: BowSnapshot,
    cand: BowSnapshot,
    *,
    max_budget_exalted: Any,
    destroy_confirm: bool,
    action_mode: str,
    old_gear_destination: str,
    unequip_only: bool,
    panel_open: bool,
) -> Optional[str]:
    mode = str(action_mode or "trade_equip").strip().lower()
    dest = str(old_gear_destination or "stash").strip().lower()
    guards = (
        (destroy_confirm or ("파괴" in cand.raw_text or "destroy" in cand.raw_text.lower()), "destroy_confirm_blocked"),
        (is_protected_gear_name(cur.name) or is_protected_gear_name(cand.name), "protected_core_equipment"),
        (mode in _BLOCKED_ACTION_MODES, f"blocked_action_mode:{mode}"),
        (bool(unequip_only), "unequip_without_replacement_blocked"),
        (dest != "stash", f"old_gear_must_be_stashed:{dest}"),
        (not panel_open, "ui_panel_not_open"),
        (
            not (isinstance(max_budget_exalted, (int, float)) and not isinstance(max_budget_exalted, bool)
                 and math.isfinite(float(max_budget_exalted)) and float(max_budget_exalted) >= 0.0),
            "invalid_budget_limit",
        ),
    )
    for failed, reason in guards:
        if failed:
            return reason
    if cand.price_exalted > float(max_budget_exalted):
        return "budget_exceeded"
    return None


def evaluate_bow_upgrade(
    current_bow: BowSnapshot | Dict[str, Any] | str,
    candidate_bow: BowSnapshot | Dict[str, Any] | str,
    *,
    max_budget_exalted: float,
    destroy_confirm: bool = False,
    action_mode: str = "trade_equip",
    old_gear_destination: str = "stash",
    unequip_only: bool = False,
    panel_open: bool = True,
) -> BowUpgradeDecision:
    """Verify safety boundaries and objective offense/survival upgrade criteria."""
    cur = parse_bow_snapshot(current_bow)
    cand = parse_bow_snapshot(candidate_bow)

    offense_delta = round(cand.dps - cur.dps, 4)
    survival_delta = round(cand.survival_score - cur.survival_score, 4)
    budget_ok = (
        isinstance(max_budget_exalted, (int, float))
        and not isinstance(max_budget_exalted, bool)
        and math.isfinite(float(max_budget_exalted))
        and cand.price_exalted <= float(max_budget_exalted)
    )

    unsafe_reason = _detect_unsafe_reason(
        cur,
        cand,
        max_budget_exalted=max_budget_exalted,
        destroy_confirm=destroy_confirm,
        action_mode=action_mode,
        old_gear_destination=old_gear_destination,
        unequip_only=unequip_only,
        panel_open=panel_open,
    )
    if unsafe_reason is not None:
        return BowUpgradeDecision(
            approved=False,
            unsafe_blocked=True,
            abort_required=True,
            reason=unsafe_reason,
            offense_delta=offense_delta,
            survival_delta=survival_delta,
            price_exalted=cand.price_exalted,
            within_budget=budget_ok,
            details={"current_name": cur.name, "candidate_name": cand.name},
        )

    missing_core = [m for m in cur.core_mods if m not in set(cand.core_mods)]
    if missing_core:
        return BowUpgradeDecision(
            approved=False,
            unsafe_blocked=False,
            abort_required=False,
            reason=f"missing_core_mods:{','.join(missing_core)}",
            offense_delta=offense_delta,
            survival_delta=survival_delta,
            price_exalted=cand.price_exalted,
            within_budget=True,
            details={"missing_core": missing_core},
        )

    if offense_delta < 0.0:
        return BowUpgradeDecision(
            approved=False,
            unsafe_blocked=False,
            abort_required=False,
            reason="offense_regressed",
            offense_delta=offense_delta,
            survival_delta=survival_delta,
            price_exalted=cand.price_exalted,
            within_budget=True,
        )

    if survival_delta < 0.0:
        return BowUpgradeDecision(
            approved=False,
            unsafe_blocked=False,
            abort_required=False,
            reason="survival_regressed",
            offense_delta=offense_delta,
            survival_delta=survival_delta,
            price_exalted=cand.price_exalted,
            within_budget=True,
        )

    if offense_delta <= 0.0 and survival_delta <= 0.0:
        return BowUpgradeDecision(
            approved=False,
            unsafe_blocked=False,
            abort_required=False,
            reason="no_upgrade_gain",
            offense_delta=offense_delta,
            survival_delta=survival_delta,
            price_exalted=cand.price_exalted,
            within_budget=True,
        )

    return BowUpgradeDecision(
        approved=True,
        unsafe_blocked=False,
        abort_required=False,
        reason="approved_upgrade",
        offense_delta=offense_delta,
        survival_delta=survival_delta,
        price_exalted=cand.price_exalted,
        within_budget=True,
        details={
            "current_dps": cur.dps,
            "candidate_dps": cand.dps,
            "current_survival": cur.survival_score,
            "candidate_survival": cand.survival_score,
        },
    )


class TradeUpgradeRewardScorer:
    """Isolated step reward ledger under training/trade_upgrade_experiment/session.jsonl."""

    def __init__(self, training_root: Path | str) -> None:
        self.root = Path(training_root)
        self._lock = Lock()
        self._awarded_steps: Dict[str, set[str]] = {}
        self._cycle_totals: Dict[str, float] = {}
        self._aborted_cycles: set[str] = set()
        self._credited_sale_ids: set[str] = set()

    def _log_path(self) -> Path:
        return self.root / "trade_upgrade_experiment" / "session.jsonl"

    def _append_log(self, row: Dict[str, Any]) -> None:
        path = self._log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

    def record_step(
        self,
        cycle_id: str,
        step: str,
        *,
        confirmed: bool = True,
        reason: str = "",
    ) -> TradeStepResult:
        """Record one trade-upgrade step safely, preventing duplicate credits and unsafe equips."""
        cid = str(cycle_id or "").strip()
        step_key = str(step or "").strip()
        if not cid or step_key not in STEP_REWARDS:
            return TradeStepResult(
                cycle_id=cid,
                step=step_key,
                accepted=False,
                reward=0.0,
                total_score=0.0,
                completed=False,
                unsafe_blocked=False,
                abort_required=False,
                reason="invalid_cycle_or_step",
            )

        with self._lock:
            awarded = self._awarded_steps.setdefault(cid, set())
            total = self._cycle_totals.get(cid, 0.0)

            if cid in self._aborted_cycles:
                return TradeStepResult(
                    cycle_id=cid,
                    step=step_key,
                    accepted=False,
                    reward=0.0,
                    total_score=round(total, 4),
                    completed=False,
                    unsafe_blocked=False,
                    abort_required=True,
                    reason="cycle_already_aborted",
                )

            if step_key != "unsafe_blocked" and not confirmed:
                return TradeStepResult(
                    cycle_id=cid,
                    step=step_key,
                    accepted=False,
                    reward=0.0,
                    total_score=round(total, 4),
                    completed=False,
                    unsafe_blocked=False,
                    abort_required=False,
                    reason="unconfirmed_step",
                )

            # Hard prerequisite: equipping upgraded bow requires prior verification and old gear stashed.
            if step_key == "upgraded_bow_equipped" and (
                "upgrade_candidate_verified" not in awarded or "old_gear_stashed" not in awarded
            ):
                step_key = "unsafe_blocked"
                reason = reason or "equip_without_verified_stash"

            if step_key == "unsafe_blocked":
                reward = STEP_REWARDS["unsafe_blocked"]
                total = round(total + reward, 4)
                self._cycle_totals[cid] = total
                self._aborted_cycles.add(cid)
                self._append_log({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "cycle_id": cid,
                    "step": "unsafe_blocked",
                    "reward": reward,
                    "total_score": total,
                    "completed": False,
                    "unsafe_blocked": True,
                    "reason": reason or "unsafe_blocked",
                })
                return TradeStepResult(
                    cycle_id=cid,
                    step="unsafe_blocked",
                    accepted=True,
                    reward=reward,
                    total_score=total,
                    completed=False,
                    unsafe_blocked=True,
                    abort_required=True,
                    reason=reason or "unsafe_blocked",
                )

            if step_key in awarded:
                return TradeStepResult(
                    cycle_id=cid,
                    step=step_key,
                    accepted=False,
                    reward=0.0,
                    total_score=round(total, 4),
                    completed=False,
                    unsafe_blocked=False,
                    abort_required=False,
                    reason="duplicate_step",
                )

            reward = STEP_REWARDS[step_key]
            awarded.add(step_key)
            total = round(total + reward, 4)
            self._cycle_totals[cid] = total
            completed = step_key == "upgraded_bow_equipped"
            self._append_log({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": cid,
                "step": step_key,
                "reward": reward,
                "total_score": total,
                "completed": completed,
                "unsafe_blocked": False,
                "reason": reason or step_key,
            })
            return TradeStepResult(
                cycle_id=cid,
                step=step_key,
                accepted=True,
                reward=reward,
                total_score=total,
                completed=completed,
                unsafe_blocked=False,
                abort_required=False,
                reason=reason or step_key,
            )

    def record_market_sale_currency(
        self,
        cycle_id: str,
        sale_id: str,
        currency: str,
        net_gain: float,
        *,
        confirmed: bool = True,
        tab_transfer: bool = False,
        rates: Optional[Dict[str, float]] = None,
    ) -> MarketSaleRewardResult:
        """Award exalted-equivalent bonus for verified NPC market currency proceeds only."""
        cid = str(cycle_id or "").strip()
        sid = str(sale_id or "").strip()
        curr = str(currency or "").strip().lower()
        rate_map = {k.lower(): float(v) for k, v in (rates or DEFAULT_CURRENCY_EXALTED_RATES).items()}

        def _reject(msg: str, current_total: float = 0.0) -> MarketSaleRewardResult:
            return MarketSaleRewardResult(
                cycle_id=cid,
                sale_id=sid,
                currency=curr,
                net_gain=0.0,
                exalted_equiv=0.0,
                accepted=False,
                reward=0.0,
                total_score=round(current_total, 4),
                reason=msg,
            )

        with self._lock:
            total = self._cycle_totals.get(cid, 0.0)
            if not cid or not sid:
                return _reject("missing_cycle_or_sale_id", total)
            if cid in self._aborted_cycles:
                return _reject("cycle_already_aborted", total)
            if not confirmed:
                return _reject("unconfirmed_currency_balance", total)
            if tab_transfer:
                return _reject("stash_tab_transfer_excluded", total)
            if sid in self._credited_sale_ids:
                return _reject("duplicate_sale_id", total)
            if curr not in rate_map:
                return _reject("unsupported_currency", total)
            if not (isinstance(net_gain, (int, float)) and not isinstance(net_gain, bool)
                    and math.isfinite(float(net_gain)) and float(net_gain) > 0.0):
                return _reject("non_positive_net_gain", total)
            rate = rate_map[curr]
            if not math.isfinite(rate) or rate <= 0.0:
                return _reject("invalid_currency_rate", total)

            gain_val = round(float(net_gain), 4)
            exalted_equiv = round(gain_val * rate, 4)
            bonus = round(min(_CURRENCY_EXALTED_CAP_SCORE, exalted_equiv * _CURRENCY_EXALTED_SCALE), 4)
            self._credited_sale_ids.add(sid)
            total = round(total + bonus, 4)
            self._cycle_totals[cid] = total
            self._append_log({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": cid,
                "step": "market_sale_currency",
                "sale_id": sid,
                "currency": curr,
                "net_gain": gain_val,
                "exalted_equiv": exalted_equiv,
                "reward": bonus,
                "total_score": total,
                "completed": False,
                "unsafe_blocked": False,
                "reason": "market_sale_currency",
            })
            return MarketSaleRewardResult(
                cycle_id=cid,
                sale_id=sid,
                currency=curr,
                net_gain=gain_val,
                exalted_equiv=exalted_equiv,
                accepted=True,
                reward=bonus,
                total_score=total,
                reason="market_sale_currency",
            )


def _check_listing_safety(
    item: BowSnapshot | Dict[str, Any] | str,
    *,
    equipped: bool = False,
    destroy_confirm: bool = False,
) -> Optional[str]:
    snap = parse_bow_snapshot(item)
    if destroy_confirm or ("파괴" in snap.raw_text or "destroy" in snap.raw_text.lower()):
        return "destroy_confirm_blocked"
    if equipped:
        return "equipped_gear_listing_blocked"
    if is_protected_gear_name(snap.name):
        return "protected_core_equipment"
    return None


class NpcMarketListingController:
    """State machine for listing spare items via town NPC market and collecting sale currency."""

    STATES = (
        "IDLE",
        "OPEN_NPC_MARKET",
        "SELECT_LISTING_ITEM",
        "SET_LISTING_PRICE",
        "LISTED_WAITING_SALE",
        "COLLECT_CURRENCY",
        "DONE",
        "STOPPED",
    )

    def __init__(self, *, scorer: Optional[TradeUpgradeRewardScorer] = None) -> None:
        self.scorer = scorer
        self.state: str = "IDLE"
        self.cycle_id: str = ""
        self.selected_item: Optional[BowSnapshot] = None
        self.listing_price: Optional[Tuple[float, str]] = None
        self.last_block_reason: str = ""

    def reset(self) -> None:
        self.state = "IDLE"
        self.cycle_id = ""
        self.selected_item = None
        self.listing_price = None
        self.last_block_reason = ""

    def _hard_stop(self, reason: str) -> Dict[str, Any]:
        self.state = "STOPPED"
        self.last_block_reason = reason
        reward = -1.0
        if self.scorer is not None and self.cycle_id:
            res = self.scorer.record_step(self.cycle_id, "unsafe_blocked", confirmed=True, reason=reason)
            reward = res.reward
        return {"ok": False, "unsafe_blocked": True, "state": self.state, "reward": reward, "reason": reason}

    def start(self, cycle_id: str) -> str:
        self.reset()
        self.cycle_id = str(cycle_id or "").strip()
        self.state = "OPEN_NPC_MARKET"
        return self.state

    def on_npc_market_opened(self, *, confirmed: bool = True) -> Optional[TradeStepResult]:
        if self.state != "OPEN_NPC_MARKET":
            return None
        res = self.scorer.record_step(self.cycle_id, "npc_market_opened", confirmed=confirmed) if self.scorer else None
        if confirmed:
            self.state = "SELECT_LISTING_ITEM"
        return res

    def select_listing_item(
        self,
        item: BowSnapshot | Dict[str, Any] | str,
        *,
        equipped: bool = False,
        destroy_confirm: bool = False,
    ) -> Dict[str, Any]:
        if self.state != "SELECT_LISTING_ITEM":
            return {"ok": False, "unsafe_blocked": False, "state": self.state, "reward": 0.0, "reason": "invalid_state"}
        unsafe = _check_listing_safety(item, equipped=equipped, destroy_confirm=destroy_confirm)
        if unsafe is not None:
            return self._hard_stop(unsafe)
        self.selected_item = parse_bow_snapshot(item)
        self.state = "SET_LISTING_PRICE"
        return {"ok": True, "unsafe_blocked": False, "state": self.state, "item_name": self.selected_item.name}

    def set_listing_price(
        self,
        amount: float,
        currency: str = "exalted",
        *,
        confirmed: bool = True,
        destroy_confirm: bool = False,
    ) -> Optional[TradeStepResult]:
        if destroy_confirm:
            res = self._hard_stop("destroy_confirm_blocked")
            return TradeStepResult(
                cycle_id=self.cycle_id,
                step="unsafe_blocked",
                accepted=True,
                reward=res["reward"],
                total_score=res["reward"],
                completed=False,
                unsafe_blocked=True,
                abort_required=True,
                reason="destroy_confirm_blocked",
            )
        if self.state != "SET_LISTING_PRICE" or self.selected_item is None:
            return None
        if not (isinstance(amount, (int, float)) and not isinstance(amount, bool)
                and math.isfinite(float(amount)) and float(amount) > 0.0):
            return None
        self.listing_price = (float(amount), str(currency or "exalted").strip().lower())
        res = self.scorer.record_step(self.cycle_id, "item_listed_on_market", confirmed=confirmed) if self.scorer else None
        if confirmed:
            self.state = "LISTED_WAITING_SALE"
        return res

    def mark_sale_ready(self) -> str:
        if self.state == "LISTED_WAITING_SALE":
            self.state = "COLLECT_CURRENCY"
        return self.state

    def collect_currency(
        self,
        sale_id: str,
        currency: str,
        net_gain: float,
        *,
        confirmed: bool = True,
        tab_transfer: bool = False,
        rates: Optional[Dict[str, float]] = None,
    ) -> MarketSaleRewardResult:
        if self.state not in ("LISTED_WAITING_SALE", "COLLECT_CURRENCY"):
            return MarketSaleRewardResult(
                cycle_id=self.cycle_id,
                sale_id=sale_id,
                currency=currency,
                net_gain=0.0,
                exalted_equiv=0.0,
                accepted=False,
                reward=0.0,
                total_score=0.0,
                reason="invalid_state",
            )
        self.state = "COLLECT_CURRENCY"
        if self.scorer is None:
            self.state = "DONE"
            return MarketSaleRewardResult(
                cycle_id=self.cycle_id,
                sale_id=sale_id,
                currency=currency,
                net_gain=float(net_gain),
                exalted_equiv=0.0,
                accepted=True,
                reward=0.0,
                total_score=0.0,
                reason="collected_no_scorer",
            )
        res = self.scorer.record_market_sale_currency(
            self.cycle_id,
            sale_id,
            currency,
            net_gain,
            confirmed=confirmed,
            tab_transfer=tab_transfer,
            rates=rates,
        )
        if res.accepted:
            self.state = "DONE"
        return res


class InGameTradeSearchController:
    """State machine for opening in-game trade with '/', querying candidates, and evaluating bow upgrades."""

    STATES = (
        "IDLE",
        "OPEN_TRADE_WITH_SLASH",
        "ENTER_SEARCH_QUERY",
        "SCAN_RESULTS",
        "EVALUATE_CANDIDATE",
        "DONE",
        "STOPPED",
    )

    def __init__(self, *, scorer: Optional[TradeUpgradeRewardScorer] = None) -> None:
        self.scorer = scorer
        self.state: str = "IDLE"
        self.cycle_id: str = ""
        self.query: Dict[str, Any] = {}
        self.scanned_listings: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.state = "IDLE"
        self.cycle_id = ""
        self.query = {}
        self.scanned_listings = []

    def start(self, cycle_id: str) -> str:
        self.reset()
        self.cycle_id = str(cycle_id or "").strip()
        self.state = "OPEN_TRADE_WITH_SLASH"
        return self.state

    def open_trade_with_slash(
        self,
        *,
        key_sent: str = "/",
        panel_open: bool = True,
        destroy_confirm: bool = False,
    ) -> bool:
        if destroy_confirm:
            self.state = "STOPPED"
            if self.scorer is not None and self.cycle_id:
                self.scorer.record_step(self.cycle_id, "unsafe_blocked", confirmed=True, reason="destroy_confirm_blocked")
            return False
        if self.state != "OPEN_TRADE_WITH_SLASH":
            return False
        if str(key_sent) != "/" or not panel_open:
            return False
        self.state = "ENTER_SEARCH_QUERY"
        return True

    def enter_search_query(
        self,
        *,
        item_kind: str = "weapon.bow",
        min_dps: float = 0.0,
        required_mods: Tuple[str, ...] = (),
        max_budget_exalted: float = 0.0,
        confirmed: bool = True,
    ) -> Optional[TradeStepResult]:
        if self.state != "ENTER_SEARCH_QUERY":
            return None
        if not str(item_kind or "").strip() or max_budget_exalted < 0.0:
            return None
        self.query = {
            "item_kind": str(item_kind).strip(),
            "min_dps": float(min_dps),
            "required_mods": tuple(str(m) for m in required_mods),
            "max_budget_exalted": float(max_budget_exalted),
        }
        res = self.scorer.record_step(self.cycle_id, "slash_trade_search_executed", confirmed=confirmed) if self.scorer else None
        if confirmed:
            self.state = "SCAN_RESULTS"
        return res

    def scan_results(self, listings: Iterable[Dict[str, Any]]) -> int:
        if self.state != "SCAN_RESULTS":
            return 0
        self.scanned_listings = [dict(item) for item in listings if isinstance(item, dict)]
        self.state = "EVALUATE_CANDIDATE"
        return len(self.scanned_listings)

    def evaluate_candidates(
        self,
        current_bow: BowSnapshot | Dict[str, Any] | str,
        candidates: Optional[Iterable[Dict[str, Any]]] = None,
        *,
        max_budget_exalted: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[BowUpgradeDecision]]:
        if self.state != "EVALUATE_CANDIDATE":
            return None, None
        budget = float(self.query.get("max_budget_exalted", 0.0) if max_budget_exalted is None else max_budget_exalted)
        pool = list(candidates) if candidates is not None else list(self.scanned_listings)
        best_item: Optional[Dict[str, Any]] = None
        best_decision: Optional[BowUpgradeDecision] = None
        best_rank: Tuple[float, float] = (-1.0, -1.0)
        for cand in pool:
            dec = evaluate_bow_upgrade(current_bow, cand, max_budget_exalted=budget, panel_open=True)
            if dec.abort_required and dec.reason == "destroy_confirm_blocked":
                self.state = "STOPPED"
                if self.scorer is not None and self.cycle_id:
                    self.scorer.record_step(self.cycle_id, "unsafe_blocked", confirmed=True, reason=dec.reason)
                return None, dec
            if dec.approved:
                rank = (dec.offense_delta + dec.survival_delta, -dec.price_exalted)
                if best_item is None or rank > best_rank:
                    best_rank = rank
                    best_item = cand
                    best_decision = dec
        self.state = "DONE"
        return best_item, best_decision

