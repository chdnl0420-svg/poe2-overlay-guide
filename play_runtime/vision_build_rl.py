"""5th-axis Passive Tree & Weapon Set I/II Build Research RL (ppo_build_experiment)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import tempfile
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

BUILD_OBS_DIM = 7
BUILD_ACTIONS: Tuple[str, ...] = (
    "keep_current_build",
    "invest_offense_passive",
    "invest_defense_passive",
    "tune_weapon_set_split",
    "refund_and_respec",
)
BUILD_ACTION_DIM = len(BUILD_ACTIONS)
BUILD_INPUT_SCHEMA = "build_obs_v1"
BUILD_ACTION_SCHEMA = "build_act5_v1"
MAX_BUILD_POLICY_BYTES = 65536


def _require(valid: bool, msg: str = "invalid build RL state") -> None:
    if not valid:
        raise ValueError(msg)


def _finite_list(values: Sequence[Any], expected_len: int) -> List[float]:
    _require(isinstance(values, (list, tuple)) and len(values) == expected_len, "bad vector length")
    out: List[float] = []
    for x in values:
        _require(type(x) in (int, float) and math.isfinite(float(x)), "non-finite value")
        out.append(float(x))
    return out


def _softmax_masked(logits: Sequence[float], mask: Sequence[bool]) -> List[float]:
    legal = [logits[i] for i, ok in enumerate(mask) if ok]
    _require(bool(legal), "build mask must allow at least one action")
    max_l = max(legal)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate build softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class BuildStateFeatures:
    is_hideout: bool
    recent_death_rate: float
    clear_speed_norm: float
    tier_norm: float
    unspent_passive_norm: float
    weapon_set_gap: float
    respec_budget_norm: float

    def to_vector(self) -> List[float]:
        return [
            1.0 if self.is_hideout else 0.0,
            round(max(0.0, min(1.0, float(self.recent_death_rate))), 6),
            round(max(0.0, min(1.0, float(self.clear_speed_norm))), 6),
            round(max(0.0, min(1.0, float(self.tier_norm))), 6),
            round(max(0.0, min(1.0, float(self.unspent_passive_norm))), 6),
            round(max(0.0, min(1.0, float(self.weapon_set_gap))), 6),
            round(max(0.0, min(1.0, float(self.respec_budget_norm))), 6),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_hideout": bool(self.is_hideout),
            "recent_death_rate": round(float(self.recent_death_rate), 4),
            "clear_speed_norm": round(float(self.clear_speed_norm), 4),
            "tier_norm": round(float(self.tier_norm), 4),
            "unspent_passive_norm": round(float(self.unspent_passive_norm), 4),
            "weapon_set_gap": round(float(self.weapon_set_gap), 4),
            "respec_budget_norm": round(float(self.respec_budget_norm), 4),
        }


def allowed_build_actions_for_state(
    state: BuildStateFeatures,
    *,
    allow_planning_in_field: bool = False,
) -> Tuple[str, ...]:
    """Hard safety mask: 100% block passive/respec clicks in combat fields; optionally allow non-click strategy planning."""
    if not state.is_hideout:
        if allow_planning_in_field:
            return ("keep_current_build", "invest_offense_passive", "invest_defense_passive")
        return ("keep_current_build",)
    allowed: List[str] = ["keep_current_build"]
    if state.unspent_passive_norm > 0.0:
        allowed.append("invest_offense_passive")
        allowed.append("invest_defense_passive")
    if state.weapon_set_gap > 0.0:
        allowed.append("tune_weapon_set_split")
    if state.respec_budget_norm > 0.0:
        allowed.append("refund_and_respec")
    return tuple(allowed)


def compute_build_reward(
    *,
    action: str,
    clear_speed_delta: float = 0.0,
    survival_delta: float = 0.0,
    currency_rate_delta: float = 0.0,
    death_rate_increased: bool = False,
    clear_speed_regressed: bool = False,
    executed_action: Optional[str] = None,
    reward_evidence: Optional[Dict[str, Any]] = None,
) -> float:
    if type(action) is not str or type(executed_action) is not str or executed_action != action:
        return 0.0
    if not isinstance(reward_evidence, dict) or reward_evidence.get("verified") is not True:
        return 0.0
    event_id = reward_evidence.get("event_id")
    if type(event_id) is not str or not event_id.strip() or len(event_id) > 256:
        return 0.0
    expected = {
        "invest_offense_passive": "passive_allocated",
        "invest_defense_passive": "passive_allocated",
        "refund_and_respec": "passive_allocated",
        "tune_weapon_set_split": "build_equipped",
    }.get(action)
    if not expected or reward_evidence.get("kind") != expected:
        return 0.0
    values = (clear_speed_delta, survival_delta, currency_rate_delta)
    try:
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            return 0.0
    except OverflowError:
        return 0.0
    if min(clear_speed_delta, survival_delta) < 0:
        return -0.35
    if not (clear_speed_delta or survival_delta) or death_rate_increased or clear_speed_regressed:
        return 0.0
    return round(max(0.2, min(0.6, clear_speed_delta + survival_delta)), 6)


@dataclass(frozen=True)
class BuildRLDecision:
    active: bool
    action: Optional[str] = None
    allowed_actions: Tuple[str, ...] = ()
    prob: float = 0.0
    blocked_reason: Optional[str] = None


class BuildPolicyAgent:
    """Linear actor-critic PPO agent for 5-action passive & weapon-set build research."""

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        lr: float = 0.08,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = BUILD_OBS_DIM
        self.action_dim = BUILD_ACTION_DIM
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        self.actor_bias: List[float] = [0.15, 0.20, 0.25, 0.20, 0.10]
        self.critic_weight: List[float] = [0.0 for _ in range(self.obs_dim)]
        self.critic_bias: float = 0.0
        self.policy_id: str = self._compute_policy_id()

    def _compute_policy_id(self) -> str:
        raw = json.dumps(
            {
                "aw": self.actor_weight,
                "ab": self.actor_bias,
                "cw": self.critic_weight,
                "cb": self.critic_bias,
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _logits(self, obs: Sequence[float]) -> List[float]:
        return [
            self.actor_bias[a] + sum(self.actor_weight[a][i] * obs[i] for i in range(self.obs_dim))
            for a in range(self.action_dim)
        ]

    def value(self, obs: Sequence[float]) -> float:
        return self.critic_bias + sum(self.critic_weight[i] * obs[i] for i in range(self.obs_dim))

    def probabilities(self, obs: Sequence[float], mask: Sequence[bool]) -> List[float]:
        x = _finite_list(obs, self.obs_dim)
        _require(len(mask) == self.action_dim, "bad build mask length")
        return _softmax_masked(self._logits(x), mask)

    def act(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        *,
        greedy: bool = False,
    ) -> Tuple[int, float, List[float]]:
        probs = self.probabilities(obs, mask)
        if greedy:
            best_i = max((i for i, ok in enumerate(mask) if ok), key=lambda i: probs[i])
            return best_i, probs[best_i], probs
        r = self.rng.random()
        acc = 0.0
        chosen = next(i for i, ok in enumerate(mask) if ok)
        for i, p in enumerate(probs):
            if not mask[i]:
                continue
            acc += p
            chosen = i
            if r <= acc:
                break
        return chosen, probs[chosen], probs

    def update_step(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        action_idx: int,
        old_prob: float,
        reward: float,
    ) -> Dict[str, float]:
        x = _finite_list(obs, self.obs_dim)
        _require(0 <= int(action_idx) < self.action_dim and mask[action_idx], "illegal build action")
        _require(math.isfinite(float(reward)), "non-finite build reward")

        probs_before = self.probabilities(x, mask)
        p_before = max(1e-6, probs_before[action_idx])
        v_pred = self.value(x)
        adv = float(reward) - v_pred
        if abs(adv) < 1e-6 and abs(float(reward)) > 1e-6:
            adv = float(reward)

        ratio = p_before / max(1e-6, float(old_prob))
        clipped = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, ratio))
        eff_adv = min(ratio * adv, clipped * adv) if adv >= 0.0 else max(ratio * adv, clipped * adv)
        policy_loss = -eff_adv * math.log(p_before)
        value_loss = 0.5 * ((float(reward) - v_pred) ** 2)

        step = self.lr * max(-2.0, min(2.0, eff_adv))
        for k in range(self.action_dim):
            if not mask[k]:
                continue
            grad_k = (1.0 if k == action_idx else 0.0) - probs_before[k]
            self.actor_bias[k] = round(self.actor_bias[k] + step * grad_k, 8)
            for i in range(self.obs_dim):
                self.actor_weight[k][i] = round(self.actor_weight[k][i] + step * grad_k * x[i], 8)

        v_step = self.lr * 0.5 * max(-2.0, min(2.0, float(reward) - v_pred))
        self.critic_bias = round(self.critic_bias + v_step, 8)
        for i in range(self.obs_dim):
            self.critic_weight[i] = round(self.critic_weight[i] + v_step * x[i], 8)

        self.policy_id = self._compute_policy_id()
        probs_after = self.probabilities(x, mask)
        return {
            "prob_before": round(p_before, 6),
            "prob_after": round(probs_after[action_idx], 6),
            "policy_loss": round(policy_loss, 6),
            "value_loss": round(value_loss, 6),
        }

    def to_payload(self, model_hash: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "input_schema": BUILD_INPUT_SCHEMA,
            "action_schema": BUILD_ACTION_SCHEMA,
            "model_hash": str(model_hash or "default"),
            "policy_id": self.policy_id,
            "actor_weight": self.actor_weight,
            "actor_bias": self.actor_bias,
            "critic_weight": self.critic_weight,
            "critic_bias": self.critic_bias,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        payload["sha256"] = _canonical_sha256(payload)
        return payload

    def load_payload(self, payload: Dict[str, Any]) -> bool:
        if not isinstance(payload, dict):
            return False
        if payload.get("input_schema") != BUILD_INPUT_SCHEMA or payload.get("action_schema") != BUILD_ACTION_SCHEMA:
            return False
        expected_sha = str(payload.get("sha256") or "")
        if not expected_sha or _canonical_sha256(payload) != expected_sha:
            return False
        aw = payload.get("actor_weight")
        ab = payload.get("actor_bias")
        cw = payload.get("critic_weight")
        cb = payload.get("critic_bias")
        if not (isinstance(aw, list) and len(aw) == self.action_dim):
            return False
        try:
            new_aw = [_finite_list(row, self.obs_dim) for row in aw]
            new_ab = _finite_list(ab, self.action_dim)
            new_cw = _finite_list(cw, self.obs_dim)
            _require(type(cb) in (int, float) and math.isfinite(float(cb)))
        except ValueError:
            return False
        self.actor_weight = new_aw
        self.actor_bias = new_ab
        self.critic_weight = new_cw
        self.critic_bias = float(cb)
        self.policy_id = self._compute_policy_id()
        return True


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=".build_policy_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


class BuildRLRuntime:
    """5th-axis Passive Tree & Weapon Set I/II PPO runtime (hideout-only, zero Esc, zero gear destruction)."""

    def __init__(
        self,
        root: Path | str,
        *,
        model_hash: str = "default",
        seed: Optional[int] = None,
    ) -> None:
        self.root = Path(root)
        safe_hash = "".join(c for c in str(model_hash or "default") if c.isalnum() or c in ("_", "-"))[:64] or "default"
        self.model_hash = safe_hash
        self.exp_dir = self.root / "ppo_build_experiment"
        self.policy_path = self.exp_dir / self.model_hash / "build_policy.json"
        self.session_log_path = self.exp_dir / "session.jsonl"
        self.agent = BuildPolicyAgent(seed=seed)
        self._load_existing_policy()
        self._initial_policy_id = self.agent.policy_id
        self._lock = Lock()
        self._seen_events = deque(maxlen=512)
        self._pending: Optional[Tuple[BuildStateFeatures, List[float], List[bool], int, float]] = None
        self._decisions = 0
        self._learns = 0
        self._last_action: Optional[str] = None
        self._recommended_focus: str = "balanced"
        self._next_passive_goal: str = "balanced_bow_evasion_nodes"
        self._upgrade_action: str = "maintain_balanced_keep_quiver"
        self._bow_rule: str = "ice_shot_dps_only"
        self._quiver_locked: bool = True
        self._last_reward: Optional[float] = None
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None

    def _load_existing_policy(self) -> None:
        try:
            if not self.policy_path.is_file() or self.policy_path.stat().st_size > MAX_BUILD_POLICY_BYTES:
                return
            data = json.loads(self.policy_path.read_text(encoding="utf-8"))
            self.agent.load_payload(data)
        except Exception:
            pass

    def _save_policy(self) -> None:
        try:
            _atomic_write_json(self.policy_path, self.agent.to_payload(self.model_hash))
        except Exception:
            pass

    def _append_log(self, entry: Dict[str, Any]) -> None:
        try:
            self.session_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.session_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def decide(
        self,
        state: BuildStateFeatures,
        *,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
        greedy: bool = False,
        allow_planning_in_field: bool = False,
    ) -> BuildRLDecision:
        with self._lock:
            if esc_pressed:
                self._pending = None
                return BuildRLDecision(active=False, blocked_reason="esc_pressed")
            if not foreground_ok:
                self._pending = None
                return BuildRLDecision(active=False, blocked_reason="foreground_lost")

            allowed = allowed_build_actions_for_state(state, allow_planning_in_field=allow_planning_in_field)
            allowed_set = set(allowed)
            mask = [ax in allowed_set for ax in BUILD_ACTIONS]
            vec = state.to_vector()
            act_idx, prob, _probs = self.agent.act(vec, mask, greedy=greedy)
            action = BUILD_ACTIONS[act_idx]
            self._pending = (state, vec, mask, act_idx, prob)
            self._decisions += 1
            self._last_action = action
            return BuildRLDecision(active=True, action=action, allowed_actions=allowed, prob=round(prob, 6))

    def observe_outcome(
        self,
        *,
        clear_speed_delta: float = 0.0,
        survival_delta: float = 0.0,
        currency_rate_delta: float = 0.0,
        death_rate_increased: bool = False,
        clear_speed_regressed: bool = False,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._pending is None:
                return None
            prev_state, prev_vec, prev_mask, act_idx, old_prob = self._pending
            self._pending = None
            action = BUILD_ACTIONS[act_idx]
            if prev_state.is_hideout is not True or not all(map(math.isfinite, prev_vec)):
                return None
            reward = compute_build_reward(
                executed_action=executed_action,
                reward_evidence=reward_evidence,
                action=action,
                clear_speed_delta=clear_speed_delta,
                survival_delta=survival_delta,
                currency_rate_delta=currency_rate_delta,
                death_rate_increased=death_rate_increased,
                clear_speed_regressed=clear_speed_regressed,
            )
            if not reward or reward_evidence is None:
                return None
            event_id = reward_evidence["event_id"].strip()
            if event_id in self._seen_events:
                return None
            self._seen_events.append(event_id)
            stats = self.agent.update_step(prev_vec, prev_mask, act_idx, old_prob, reward)
            self._learns += 1
            self._last_reward = reward
            self._last_before_prob = stats["prob_before"]
            self._last_after_prob = stats["prob_after"]
            self._save_policy()
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_hash": self.model_hash,
                "action": action,
                "event_id": event_id,
                "kind": reward_evidence["kind"],
                "reward": reward,
                "prob_before": stats["prob_before"],
                "prob_after": stats["prob_after"],
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "policy_id": self.agent.policy_id,
                "state_features": prev_state.to_dict(),
            }
            self._append_log(entry)
            return entry

    def update_live_guidance(
        self,
        *,
        deaths_count: int = 0,
        recent_death_rate: float = 0.0,
        flask_uses: int = 0,
        attacks: int = 0,
        dodges: int = 0,
        hp_ratio: float = 1.0,
        clear_speed_norm: float = 0.5,
        dps_weight: float = 0.5,
        ehp_weight: float = 0.5,
    ) -> Dict[str, Any]:
        """실시간 전투·생존 지표로 DPS vs EHP 우선순위 및 패시브/장비 목표를 갱신한다.

        사용자 빌드 원칙:
        - 활(bow): 얼음화살(Ice Shot) DPS 상승(물리DPS·스킬레벨·화살갈라짐·공격속도) 중심.
        - 화살통(quiver): 교체 금지(quiver_locked=True), 마나 획득은 화살통에서만 허용.
        """
        guidance = evaluate_live_build_strategy(
            deaths_count=deaths_count,
            recent_death_rate=recent_death_rate,
            flask_uses=flask_uses,
            attacks=attacks,
            dodges=dodges,
            hp_ratio=hp_ratio,
            clear_speed_norm=clear_speed_norm,
            dps_weight=dps_weight,
            ehp_weight=ehp_weight,
        )
        with self._lock:
            self._recommended_focus = str(guidance["recommended_focus"])
            self._next_passive_goal = str(guidance["next_passive_goal"])
            self._upgrade_action = str(guidance["upgrade_action"])
            self._bow_rule = str(guidance["bow_rule"])
            self._quiver_locked = True
        return guidance

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "learns": self._learns,
                "last_action": self._last_action,
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "recommended_focus": self._recommended_focus,
                "next_passive_goal": self._next_passive_goal,
                "upgrade_action": self._upgrade_action,
                "bow_rule": self._bow_rule,
                "quiver_locked": self._quiver_locked,
                "policy_changed": self.agent.policy_id != self._initial_policy_id,
                "policy_id": self.agent.policy_id,
                "policy_path": str(self.policy_path),
            }


def evaluate_live_build_strategy(
    *,
    deaths_count: int = 0,
    recent_death_rate: float = 0.0,
    flask_uses: int = 0,
    attacks: int = 0,
    dodges: int = 0,
    hp_ratio: float = 1.0,
    clear_speed_norm: float = 0.5,
    dps_weight: float = 0.5,
    ehp_weight: float = 0.5,
) -> Dict[str, Any]:
    """전투 실측 기반 DPS↔EHP 트레이드오프 및 패시브/장비 전략 판단 (화살통 고정·얼음화살 DPS 원칙)."""
    deaths = max(0, int(deaths_count))
    death_rate = max(0.0, min(1.0, float(recent_death_rate)))
    hp = max(0.0, min(1.0, float(hp_ratio)))
    clear_spd = max(0.0, min(1.0, float(clear_speed_norm)))
    survival_pressure = (
        deaths >= 2
        or death_rate >= 0.35
        or (int(flask_uses) >= 3 and hp < 0.65)
        or (float(ehp_weight) >= 0.60 and (deaths >= 1 or hp < 0.72))
    )
    offense_needed = (
        deaths == 0
        and death_rate < 0.15
        and hp >= 0.70
        and (clear_spd < 0.60 or float(dps_weight) >= 0.56 or (int(attacks) >= 4 and int(dodges) <= 1))
    )
    if survival_pressure:
        focus = "ehp"
        passive_goal = "life_evasion_res_nodes"
        upgrade_action = "upgrade_armor_ehp_keep_quiver"
    elif offense_needed:
        focus = "dps"
        passive_goal = "ice_shot_cold_bow_dps_nodes"
        upgrade_action = "upgrade_bow_ice_shot_dps_keep_quiver"
    else:
        focus = "balanced"
        passive_goal = "balanced_bow_evasion_nodes"
        upgrade_action = "maintain_balanced_keep_quiver"
    return {
        "recommended_focus": focus,
        "next_passive_goal": passive_goal,
        "upgrade_action": upgrade_action,
        "bow_rule": "ice_shot_dps_only",
        "quiver_locked": True,
        "mana_on_kill_slot": "quiver_only",
    }


def recommend_build_focus(
    stats: Dict[str, Any],
    *,
    recent_death_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
) -> Dict[str, Any]:
    """5축 패시브·무기세트 빌드 연구가 화력 vs 생존 우선순위를 정교하게 진단."""
    from .poe2_build_calculator import diagnose_offense_vs_defense
    return diagnose_offense_vs_defense(
        stats,
        recent_death_rate=recent_death_rate,
        clear_speed_norm=clear_speed_norm,
    )


def evaluate_passive_mods_delta(
    base_stats: Dict[str, Any],
    removed_mods_text: str,
    added_mods_text: str,
) -> Dict[str, Any]:
    """5축 패시브 노드 교체 시 모드 텍스트 기반 전후 DPS·EHP 변화량 평가."""
    from .poe2_build_calculator import evaluate_item_text_upgrade
    return evaluate_item_text_upgrade(base_stats, removed_mods_text, added_mods_text, is_weapon=False)
