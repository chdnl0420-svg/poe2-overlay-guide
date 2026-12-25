"""Autonomous Passive Tree & Weapon Set I/II Build Researcher with A/B evaluation and hard safety guards."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import os
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid

DEFAULT_WEAPON_SET_POINT_CAP = 24
DEFAULT_MIN_GOLD_RESERVE = 5000
DEFAULT_MIN_GOLD_RESERVE_RATIO = 0.30
DEFAULT_MAX_REFUND_NODES = 3

REWARD_PASSIVE_ADOPTED = 0.35
PENALTY_PASSIVE_ROLLBACK = -0.20


def load_passive_tree_ui_anchors(anchors_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load calibrated normalized Passive Tree / Weapon Set / Refund NPC anchors safely."""
    candidates: List[Path] = []
    if anchors_path is not None:
        candidates.append(Path(anchors_path))
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "data" / "passive_tree_ui_anchors.json")
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "passive_tree_ui_anchors.json")
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size <= 262144:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {
        "passive_tree": {
            "hotkey": "p",
            "weapon_set_1_toggle": {},
            "weapon_set_2_toggle": {},
        },
        "refund_npc": {
            "actual_hideout_refund_npc": "도리아니",
            "dialogue_menu": {},
            "refund_tree_ui": {},
        },
    }


class ResearchAxis(StrEnum):
    DEFENSE = "defense"
    DPS = "dps"
    CLEAR_SPEED = "clear_speed"
    BALANCED = "balanced"


class WeaponSetScope(StrEnum):
    MAIN = "main"
    WEAPON_SET_1 = "weapon_set_1"
    WEAPON_SET_2 = "weapon_set_2"


class PassivePlanAction(StrEnum):
    ALLOCATE_NODES = "allocate_nodes"
    REFUND_AND_REALLOCATE = "refund_and_reallocate"
    ALLOCATE_WEAPON_SET_1 = "allocate_weapon_set_1"
    ALLOCATE_WEAPON_SET_2 = "allocate_weapon_set_2"
    REFUND_WEAPON_SET_1 = "refund_weapon_set_1"
    REFUND_WEAPON_SET_2 = "refund_weapon_set_2"
    ROLLBACK_REQUIRED = "rollback_required"
    NOOP = "noop"


class ExperimentOutcome(StrEnum):
    ADOPTED = "adopted"
    ROLLBACK_REQUIRED = "rollback_required"
    BLOCKED = "blocked"
    PENDING = "pending"


@dataclass(frozen=True)
class MapPerformanceMetrics:
    clear_time_sec: float
    deaths: int = 0
    hits_taken: int = 0
    dps_estimate: float = 0.0
    currency_gained: float = 0.0
    boss_dps_estimate: float = 0.0
    maps_measured: int = 1


@dataclass(frozen=True)
class PassiveNode:
    node_id: str
    name: str
    axis: str  # "defense" | "dps" | "clear_speed" | "utility"
    is_keystone: bool = False
    is_ascendancy: bool = False
    locked: bool = False
    weapon_set_role: str = "main"  # "main" | "weapon_set_1" | "weapon_set_2"


@dataclass(frozen=True)
class PassiveTreeState:
    in_hideout: bool = True
    gold: int = 0
    refund_cost_per_node: int = 1000
    unspent_points: int = 0
    allocated_nodes: Tuple[PassiveNode, ...] = ()
    candidate_nodes: Tuple[PassiveNode, ...] = ()
    protected_node_ids: Tuple[str, ...] = ()
    weapon_set_1_points: int = 0
    weapon_set_2_points: int = 0
    weapon_set_1_allocated: Tuple[PassiveNode, ...] = ()
    weapon_set_2_allocated: Tuple[PassiveNode, ...] = ()
    weapon_set_1_candidates: Tuple[PassiveNode, ...] = ()
    weapon_set_2_candidates: Tuple[PassiveNode, ...] = ()
    weapon_set_point_cap: int = DEFAULT_WEAPON_SET_POINT_CAP


@dataclass(frozen=True)
class PassiveExperimentPlan:
    experiment_id: str
    action: PassivePlanAction
    scope: WeaponSetScope
    axis: ResearchAxis
    refund_node_ids: Tuple[str, ...] = ()
    allocate_node_ids: Tuple[str, ...] = ()
    estimated_gold_cost: int = 0
    blocked_reason: Optional[str] = None
    combo_key: str = ""
    baseline: Optional[MapPerformanceMetrics] = None


@dataclass(frozen=True)
class PassiveEvaluationResult:
    experiment_id: str
    scope: WeaponSetScope
    outcome: ExperimentOutcome
    score_delta: float
    reward_points: float
    rollback_plan: Optional[PassiveExperimentPlan] = None
    reason: str = ""


def is_node_protected(node: PassiveNode, protected_node_ids: Iterable[str] = ()) -> bool:
    """Hard guard: ascendancy, keystone, locked, or explicitly protected nodes can NEVER be refunded."""
    if node.is_ascendancy or node.is_keystone or node.locked:
        return True
    protected_set = {str(nid) for nid in protected_node_ids}
    return str(node.node_id) in protected_set


def make_combo_key(
    scope: WeaponSetScope | str,
    refund_node_ids: Iterable[str],
    allocate_node_ids: Iterable[str],
) -> str:
    r_part = ",".join(sorted(str(x) for x in refund_node_ids))
    a_part = ",".join(sorted(str(x) for x in allocate_node_ids))
    return f"{str(scope)}|{r_part}->{a_part}"


def check_gold_safety_budget(
    gold: int,
    estimated_cost: int,
    *,
    min_reserve_gold: int = DEFAULT_MIN_GOLD_RESERVE,
    min_reserve_ratio: float = DEFAULT_MIN_GOLD_RESERVE_RATIO,
    enforce_reserve: bool = True,
) -> Tuple[bool, str]:
    """Check gold affordability; reserve floor is a tunable strategy parameter (hard floor: gold >= cost)."""
    g = max(0, int(gold))
    cost = max(0, int(estimated_cost))
    if cost == 0:
        return True, "ok"
    if g < cost:
        return False, "insufficient_gold"
    if not enforce_reserve:
        return True, "ok"
    reserve = max(int(min_reserve_gold), int(round(g * float(min_reserve_ratio))))
    if g < reserve or (g - cost) < reserve:
        return False, "gold_budget_protected"
    return True, "ok"


def diagnose_weak_axis(
    metrics: MapPerformanceMetrics,
    *,
    scope: WeaponSetScope = WeaponSetScope.MAIN,
) -> ResearchAxis:
    """Diagnose the highest-priority build weakness from recent map performance."""
    if int(metrics.deaths) > 0 or int(metrics.hits_taken) >= 15:
        return ResearchAxis.DEFENSE
    if scope == WeaponSetScope.WEAPON_SET_2:
        if float(metrics.boss_dps_estimate) > 0.0 and float(metrics.boss_dps_estimate) < 80000.0:
            return ResearchAxis.DPS
        return ResearchAxis.DPS
    if scope == WeaponSetScope.WEAPON_SET_1:
        if float(metrics.clear_time_sec) >= 140.0:
            return ResearchAxis.CLEAR_SPEED
        return ResearchAxis.CLEAR_SPEED
    if float(metrics.clear_time_sec) >= 180.0:
        return ResearchAxis.CLEAR_SPEED
    if float(metrics.dps_estimate) > 0.0 and float(metrics.dps_estimate) < 50000.0:
        return ResearchAxis.DPS
    if float(metrics.currency_gained) < 1.0:
        return ResearchAxis.CLEAR_SPEED
    return ResearchAxis.DPS


def compute_performance_score(
    metrics: MapPerformanceMetrics,
    *,
    scope: WeaponSetScope = WeaponSetScope.MAIN,
) -> float:
    """Compute composite performance score with net currency/hour as the top-level objective."""
    duration_h = max(20.0, float(metrics.clear_time_sec)) / 3600.0
    currency_per_hour = float(metrics.currency_gained) / duration_h
    speed_score = 1000.0 / max(20.0, float(metrics.clear_time_sec))
    survival_penalty = float(metrics.deaths) * 25.0 + float(metrics.hits_taken) * 0.25
    dps_score = float(metrics.dps_estimate) / 10000.0
    boss_dps_score = float(metrics.boss_dps_estimate) / 10000.0
    cph_score = currency_per_hour * 0.25

    if scope == WeaponSetScope.WEAPON_SET_1:
        # Mapping / AoE clear speed & currency/hr focus
        return round(cph_score * 1.4 + speed_score * 1.2 + dps_score * 0.4 - survival_penalty, 4)
    if scope == WeaponSetScope.WEAPON_SET_2:
        # Boss single-target DPS & survival focus
        return round(boss_dps_score * 1.8 + cph_score * 0.8 + dps_score * 0.6 - survival_penalty * 1.2, 4)
    return round(cph_score + speed_score + dps_score - survival_penalty, 4)


def _atomic_append_jsonl(path: Path, entry: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(existing + line, encoding="utf-8")
    tmp.replace(path)


class PassiveBuildResearcher:
    """Autonomous passive tree & weapon set I/II A/B build researcher with hard safety guards."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        min_reserve_gold: int = DEFAULT_MIN_GOLD_RESERVE,
        min_reserve_ratio: float = DEFAULT_MIN_GOLD_RESERVE_RATIO,
        max_refund_nodes: int = DEFAULT_MAX_REFUND_NODES,
        exploration_mode: bool = False,
        enforce_gold_reserve: bool = True,
    ) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self.min_reserve_gold = max(0, int(min_reserve_gold))
        self.min_reserve_ratio = max(0.0, min(0.95, float(min_reserve_ratio)))
        self.exploration_mode = bool(exploration_mode)
        self.enforce_gold_reserve = bool(enforce_gold_reserve)
        # In exploration_mode, AI can freely tune refund batch size beyond 3 nodes
        self.max_refund_nodes = max(1, int(max_refund_nodes)) if self.exploration_mode else max(1, min(3, int(max_refund_nodes)))
        self._lock = Lock()
        self._blacklisted_combos: set[str] = set()
        self._active_plans: Dict[WeaponSetScope, PassiveExperimentPlan] = {}
        self._total_experiments: int = 0
        self._adopted_count: int = 0
        self._rolled_back_count: int = 0
        self._blocked_count: int = 0
        self._research_score: float = 0.0
        self._last_axis: Optional[str] = None
        self._last_outcome: Optional[str] = None
        self._last_reason: Optional[str] = None
        self._load_existing_blacklist()

    @property
    def log_path(self) -> Path:
        return self.root / "passive_build_experiment" / "session.jsonl"

    def _load_existing_blacklist(self) -> None:
        if not self.log_path.is_file():
            return
        try:
            for line in self.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                if row.get("outcome") == str(ExperimentOutcome.ROLLBACK_REQUIRED) and row.get("combo_key"):
                    self._blacklisted_combos.add(str(row["combo_key"]))
        except Exception:
            pass

    def _record_log(self, entry: Dict[str, Any]) -> None:
        try:
            payload = dict(entry)
            payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
            _atomic_append_jsonl(self.log_path, payload)
        except Exception:
            pass

    def is_combo_blacklisted(self, combo_key: str) -> bool:
        with self._lock:
            return str(combo_key) in self._blacklisted_combos

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_experiments": self._total_experiments,
                "adopted_count": self._adopted_count,
                "rolled_back_count": self._rolled_back_count,
                "blocked_count": self._blocked_count,
                "blacklisted_combos": len(self._blacklisted_combos),
                "research_score": round(self._research_score, 4),
                "active_scopes": [str(s) for s in self._active_plans.keys()],
                "last_axis": self._last_axis,
                "last_outcome": self._last_outcome,
                "last_reason": self._last_reason,
            }

    def _select_candidates(
        self,
        candidates: Tuple[PassiveNode, ...],
        axis: ResearchAxis,
        limit: int,
    ) -> List[PassiveNode]:
        if limit <= 0 or not candidates:
            return []
        axis_str = str(axis)
        preferred = [n for n in candidates if str(n.axis).lower() == axis_str]
        others = [n for n in candidates if str(n.axis).lower() != axis_str]
        ordered = preferred + others
        return ordered[:limit]

    def _select_refundable(
        self,
        allocated: Tuple[PassiveNode, ...],
        protected_ids: Tuple[str, ...],
        axis: ResearchAxis,
        limit: int,
    ) -> List[PassiveNode]:
        if limit <= 0 or not allocated:
            return []
        axis_str = str(axis)
        safe_nodes = [n for n in allocated if not is_node_protected(n, protected_ids)]
        non_target = [n for n in safe_nodes if str(n.axis).lower() != axis_str]
        target_same = [n for n in safe_nodes if str(n.axis).lower() == axis_str]
        return (non_target + target_same)[:limit]

    def plan_next_experiment(
        self,
        state: PassiveTreeState,
        baseline: MapPerformanceMetrics,
        *,
        scope: WeaponSetScope = WeaponSetScope.MAIN,
        explicit_refund_ids: Optional[Tuple[str, ...]] = None,
        explicit_allocate_ids: Optional[Tuple[str, ...]] = None,
    ) -> PassiveExperimentPlan:
        """Create a safe passive allocation or small-step (1~3 node) refund+reallocate plan."""
        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        axis = diagnose_weak_axis(baseline, scope=scope)
        with self._lock:
            self._last_axis = str(axis)

            if not state.in_hideout:
                self._blocked_count += 1
                self._last_outcome = str(ExperimentOutcome.BLOCKED)
                self._last_reason = "not_in_hideout"
                return PassiveExperimentPlan(
                    experiment_id=exp_id,
                    action=PassivePlanAction.NOOP,
                    scope=scope,
                    axis=axis,
                    blocked_reason="not_in_hideout",
                    baseline=baseline,
                )

            if scope == WeaponSetScope.WEAPON_SET_1:
                unspent = int(state.weapon_set_1_points)
                allocated = state.weapon_set_1_allocated
                candidates = state.weapon_set_1_candidates
                alloc_action = PassivePlanAction.ALLOCATE_WEAPON_SET_1
                refund_action = PassivePlanAction.REFUND_WEAPON_SET_1
            elif scope == WeaponSetScope.WEAPON_SET_2:
                unspent = int(state.weapon_set_2_points)
                allocated = state.weapon_set_2_allocated
                candidates = state.weapon_set_2_candidates
                alloc_action = PassivePlanAction.ALLOCATE_WEAPON_SET_2
                refund_action = PassivePlanAction.REFUND_WEAPON_SET_2
            else:
                unspent = int(state.unspent_points)
                allocated = state.allocated_nodes
                candidates = state.candidate_nodes
                alloc_action = PassivePlanAction.ALLOCATE_NODES
                refund_action = PassivePlanAction.REFUND_AND_REALLOCATE

            # 1) Explicit refund/allocate validation (if caller specifies exact nodes)
            if explicit_refund_ids is not None:
                alloc_map = {n.node_id: n for n in allocated}
                for rid in explicit_refund_ids:
                    node = alloc_map.get(rid)
                    if node is None or is_node_protected(node, state.protected_node_ids):
                        self._blocked_count += 1
                        self._last_outcome = str(ExperimentOutcome.BLOCKED)
                        self._last_reason = "protected_node_forbidden"
                        return PassiveExperimentPlan(
                            experiment_id=exp_id,
                            action=PassivePlanAction.NOOP,
                            scope=scope,
                            axis=axis,
                            blocked_reason="protected_node_forbidden",
                            baseline=baseline,
                        )

            # 2) Prefer unspent points allocation first
            if unspent > 0 and explicit_refund_ids is None:
                req_count = min(unspent, self.max_refund_nodes)
                if explicit_allocate_ids is not None:
                    chosen_alloc_ids = tuple(explicit_allocate_ids)
                else:
                    chosen_nodes = self._select_candidates(candidates, axis, req_count)
                    chosen_alloc_ids = tuple(n.node_id for n in chosen_nodes)

                if not chosen_alloc_ids:
                    return PassiveExperimentPlan(
                        experiment_id=exp_id,
                        action=PassivePlanAction.NOOP,
                        scope=scope,
                        axis=axis,
                        blocked_reason="no_candidate_nodes",
                        baseline=baseline,
                    )

                # Hard weapon set point cap check
                if scope in (WeaponSetScope.WEAPON_SET_1, WeaponSetScope.WEAPON_SET_2):
                    cap = max(0, int(state.weapon_set_point_cap))
                    if len(allocated) + len(chosen_alloc_ids) > cap:
                        self._blocked_count += 1
                        self._last_outcome = str(ExperimentOutcome.BLOCKED)
                        self._last_reason = "weapon_set_cap_exceeded"
                        return PassiveExperimentPlan(
                            experiment_id=exp_id,
                            action=PassivePlanAction.NOOP,
                            scope=scope,
                            axis=axis,
                            blocked_reason="weapon_set_cap_exceeded",
                            baseline=baseline,
                        )

                combo = make_combo_key(scope, (), chosen_alloc_ids)
                if combo in self._blacklisted_combos:
                    self._blocked_count += 1
                    self._last_outcome = str(ExperimentOutcome.BLOCKED)
                    self._last_reason = "blacklisted_combo"
                    return PassiveExperimentPlan(
                        experiment_id=exp_id,
                        action=PassivePlanAction.NOOP,
                        scope=scope,
                        axis=axis,
                        combo_key=combo,
                        blocked_reason="blacklisted_combo",
                        baseline=baseline,
                    )

                plan = PassiveExperimentPlan(
                    experiment_id=exp_id,
                    action=alloc_action,
                    scope=scope,
                    axis=axis,
                    refund_node_ids=(),
                    allocate_node_ids=chosen_alloc_ids,
                    estimated_gold_cost=0,
                    combo_key=combo,
                    baseline=baseline,
                )
                self._active_plans[scope] = plan
                self._total_experiments += 1
                return plan

            # 3) Refund 1~3 non-protected nodes and reallocate to weak axis
            if explicit_refund_ids is not None:
                refund_ids = tuple(explicit_refund_ids[: self.max_refund_nodes])
            else:
                refundable = self._select_refundable(allocated, state.protected_node_ids, axis, self.max_refund_nodes)
                refund_ids = tuple(n.node_id for n in refundable)

            if not refund_ids:
                self._blocked_count += 1
                self._last_outcome = str(ExperimentOutcome.BLOCKED)
                self._last_reason = "protected_node_forbidden"
                return PassiveExperimentPlan(
                    experiment_id=exp_id,
                    action=PassivePlanAction.NOOP,
                    scope=scope,
                    axis=axis,
                    blocked_reason="protected_node_forbidden",
                    baseline=baseline,
                )

            if explicit_allocate_ids is not None:
                alloc_ids = tuple(explicit_allocate_ids[: len(refund_ids)])
            else:
                chosen_cands = self._select_candidates(candidates, axis, len(refund_ids))
                alloc_ids = tuple(n.node_id for n in chosen_cands)

            if not alloc_ids:
                return PassiveExperimentPlan(
                    experiment_id=exp_id,
                    action=PassivePlanAction.NOOP,
                    scope=scope,
                    axis=axis,
                    blocked_reason="no_candidate_nodes",
                    baseline=baseline,
                )

            # Match swap count (1~3 nodes)
            swap_n = min(len(refund_ids), len(alloc_ids), self.max_refund_nodes)
            refund_ids = refund_ids[:swap_n]
            alloc_ids = alloc_ids[:swap_n]

            # Hard weapon set cap check after swap
            if scope in (WeaponSetScope.WEAPON_SET_1, WeaponSetScope.WEAPON_SET_2):
                cap = max(0, int(state.weapon_set_point_cap))
                if (len(allocated) - len(refund_ids) + len(alloc_ids)) > cap:
                    self._blocked_count += 1
                    self._last_outcome = str(ExperimentOutcome.BLOCKED)
                    self._last_reason = "weapon_set_cap_exceeded"
                    return PassiveExperimentPlan(
                        experiment_id=exp_id,
                        action=PassivePlanAction.NOOP,
                        scope=scope,
                        axis=axis,
                        blocked_reason="weapon_set_cap_exceeded",
                        baseline=baseline,
                    )

            est_cost = len(refund_ids) * max(0, int(state.refund_cost_per_node))
            gold_ok, gold_reason = check_gold_safety_budget(
                state.gold,
                est_cost,
                min_reserve_gold=self.min_reserve_gold,
                min_reserve_ratio=self.min_reserve_ratio,
                enforce_reserve=self.enforce_gold_reserve and not self.exploration_mode,
            )
            if not gold_ok:
                self._blocked_count += 1
                self._last_outcome = str(ExperimentOutcome.BLOCKED)
                self._last_reason = gold_reason
                return PassiveExperimentPlan(
                    experiment_id=exp_id,
                    action=PassivePlanAction.NOOP,
                    scope=scope,
                    axis=axis,
                    estimated_gold_cost=est_cost,
                    blocked_reason=gold_reason,
                    baseline=baseline,
                )

            combo = make_combo_key(scope, refund_ids, alloc_ids)
            if combo in self._blacklisted_combos:
                # Try single-node alternative from remaining candidates if available
                alt_found: Optional[Tuple[Tuple[str, ...], Tuple[str, ...], str]] = None
                if explicit_refund_ids is None and explicit_allocate_ids is None:
                    refundable_all = self._select_refundable(allocated, state.protected_node_ids, axis, len(allocated))
                    cands_all = self._select_candidates(candidates, axis, len(candidates))
                    for r_node in refundable_all:
                        for a_node in cands_all:
                            c_key = make_combo_key(scope, (r_node.node_id,), (a_node.node_id,))
                            if c_key not in self._blacklisted_combos:
                                alt_found = ((r_node.node_id,), (a_node.node_id,), c_key)
                                break
                        if alt_found is not None:
                            break
                if alt_found is None:
                    self._blocked_count += 1
                    self._last_outcome = str(ExperimentOutcome.BLOCKED)
                    self._last_reason = "blacklisted_combo"
                    return PassiveExperimentPlan(
                        experiment_id=exp_id,
                        action=PassivePlanAction.NOOP,
                        scope=scope,
                        axis=axis,
                        combo_key=combo,
                        blocked_reason="blacklisted_combo",
                        baseline=baseline,
                    )
                refund_ids, alloc_ids, combo = alt_found
                est_cost = len(refund_ids) * max(0, int(state.refund_cost_per_node))

            plan = PassiveExperimentPlan(
                experiment_id=exp_id,
                action=refund_action,
                scope=scope,
                axis=axis,
                refund_node_ids=refund_ids,
                allocate_node_ids=alloc_ids,
                estimated_gold_cost=est_cost,
                combo_key=combo,
                baseline=baseline,
            )
            self._active_plans[scope] = plan
            self._total_experiments += 1
            return plan

    def evaluate_experiment(
        self,
        plan: PassiveExperimentPlan,
        after: MapPerformanceMetrics,
    ) -> PassiveEvaluationResult:
        """Compare baseline vs post-change 1~2 map performance; adopt on gain or auto-rollback on regression."""
        if plan.baseline is None:
            raise ValueError("PassiveExperimentPlan must include baseline metrics for A/B evaluation")
        before = plan.baseline
        before_score = compute_performance_score(before, scope=plan.scope)
        after_score = compute_performance_score(after, scope=plan.scope)
        delta = round(after_score - before_score, 4)

        deaths_regressed = int(after.deaths) > int(before.deaths) or (int(before.deaths) == 0 and int(after.deaths) > 0)
        improved = (not deaths_regressed) and delta > 0.0

        with self._lock:
            self._active_plans.pop(plan.scope, None)
            if improved:
                self._adopted_count += 1
                self._research_score = round(self._research_score + REWARD_PASSIVE_ADOPTED, 4)
                self._last_outcome = str(ExperimentOutcome.ADOPTED)
                self._last_reason = f"improved_by_{delta:+.2f}"
                res = PassiveEvaluationResult(
                    experiment_id=plan.experiment_id,
                    scope=plan.scope,
                    outcome=ExperimentOutcome.ADOPTED,
                    score_delta=delta,
                    reward_points=REWARD_PASSIVE_ADOPTED,
                    rollback_plan=None,
                    reason=self._last_reason,
                )
            else:
                self._rolled_back_count += 1
                self._research_score = round(self._research_score + PENALTY_PASSIVE_ROLLBACK, 4)
                reason = "deaths_increased" if deaths_regressed else f"performance_regressed_{delta:+.2f}"
                self._last_outcome = str(ExperimentOutcome.ROLLBACK_REQUIRED)
                self._last_reason = reason
                if plan.combo_key:
                    self._blacklisted_combos.add(plan.combo_key)
                rollback = PassiveExperimentPlan(
                    experiment_id=f"rb_{plan.experiment_id}",
                    action=PassivePlanAction.ROLLBACK_REQUIRED,
                    scope=plan.scope,
                    axis=plan.axis,
                    refund_node_ids=plan.allocate_node_ids,
                    allocate_node_ids=plan.refund_node_ids,
                    estimated_gold_cost=plan.estimated_gold_cost,
                    combo_key=plan.combo_key,
                    baseline=before,
                )
                res = PassiveEvaluationResult(
                    experiment_id=plan.experiment_id,
                    scope=plan.scope,
                    outcome=ExperimentOutcome.ROLLBACK_REQUIRED,
                    score_delta=delta,
                    reward_points=PENALTY_PASSIVE_ROLLBACK,
                    rollback_plan=rollback,
                    reason=reason,
                )

            self._record_log(
                {
                    "experiment_id": plan.experiment_id,
                    "scope": str(plan.scope),
                    "action": str(plan.action),
                    "axis": str(plan.axis),
                    "refund_node_ids": list(plan.refund_node_ids),
                    "allocate_node_ids": list(plan.allocate_node_ids),
                    "combo_key": plan.combo_key,
                    "before_score": before_score,
                    "after_score": after_score,
                    "score_delta": delta,
                    "before_deaths": int(before.deaths),
                    "after_deaths": int(after.deaths),
                    "outcome": str(res.outcome),
                    "reward_points": res.reward_points,
                    "reason": res.reason,
                }
            )
            return res


def summarize_passive_research_progress(root: Path | str) -> Dict[str, Any]:
    """Summarize passive build research experiments from training/passive_build_experiment/session.jsonl."""
    log_path = Path(root) / "passive_build_experiment" / "session.jsonl"
    summary: Dict[str, Any] = {
        "total": 0,
        "adopted": 0,
        "rolled_back": 0,
        "research_score": 0.0,
        "by_scope": {"main": 0, "weapon_set_1": 0, "weapon_set_2": 0},
        "last_outcome": None,
        "last_axis": None,
    }
    if not log_path.is_file():
        return summary
    try:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            summary["total"] += 1
            outcome = str(row.get("outcome") or "")
            if outcome == str(ExperimentOutcome.ADOPTED):
                summary["adopted"] += 1
            elif outcome == str(ExperimentOutcome.ROLLBACK_REQUIRED):
                summary["rolled_back"] += 1
            summary["research_score"] = round(
                float(summary["research_score"]) + float(row.get("reward_points") or 0.0), 4
            )
            scope = str(row.get("scope") or "main")
            if scope in summary["by_scope"]:
                summary["by_scope"][scope] += 1
            summary["last_outcome"] = outcome
            summary["last_axis"] = row.get("axis")
    except Exception:
        pass
    return summary


def format_passive_research_summary_line(root: Path | str) -> str:
    """Return a concise 1-line Korean summary of passive build research progress (empty if none)."""
    s = summarize_passive_research_progress(root)
    if s["total"] <= 0:
        return ""
    ws1 = s["by_scope"].get("weapon_set_1", 0)
    ws2 = s["by_scope"].get("weapon_set_2", 0)
    ws_note = f" (무기I {ws1} · 무기II {ws2})" if (ws1 or ws2) else ""
    return (
        f"패시브 빌드 연구: 총 {s['total']}회{ws_note} · "
        f"채택 {s['adopted']} · 롤백 {s['rolled_back']} · 연구점수 {s['research_score']:+.2f}"
    )
