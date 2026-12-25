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
    "unsafe_blocked": -1.00,
}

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
