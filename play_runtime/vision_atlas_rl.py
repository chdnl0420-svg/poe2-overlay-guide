"""3rd-axis Atlas & Stash Loop Reinforcement Learning (ppo_atlas_experiment)."""
from __future__ import annotations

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

ATLAS_OBS_DIM = 7
ATLAS_ACTIONS: Tuple[str, ...] = (
    "run_same_tier",
    "step_up_tier",
    "step_down_tier",
    "restock_waystones",
    "stash_loot",
)
ATLAS_ACTION_DIM = len(ATLAS_ACTIONS)
ATLAS_INPUT_SCHEMA = "atlas_obs_v1"
ATLAS_ACTION_SCHEMA = "atlas_act5_v1"
MAX_ATLAS_POLICY_BYTES = 65536

REWARD_MAP_ENTER_OR_CLEAR = 0.25
REWARD_HIGHER_TIER_SURVIVE = 0.25
REWARD_RESTOCK_SUCCESS = 0.20
REWARD_STASH_LOOT_SUCCESS = 0.15
PENALTY_ATLAS_DEATH = -0.60
PENALTY_NO_WAYSTONE_STALL = -0.15

# Verified Shrine Hideout stash coordinates (Esc NEVER used — always close via X)
STASH_ANCHORS_DEFAULT: Dict[str, Any] = {
    "stash_label_norm": (0.387, 0.302),
    "map_tab_norm": (0.084, 0.135),
    "tier1_button_norm": (0.042, 0.205),
    "tier1_slots_norm": ((0.058, 0.357), (0.034, 0.401)),
    "stash_close_x_norm": (0.313, 0.087),
}


def _require(valid: bool, msg: str = "invalid atlas RL state") -> None:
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
    _require(bool(legal), "atlas mask must allow at least one action")
    max_l = max(legal)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate atlas softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class AtlasStateFeatures:
    tier_norm: float
    recent_death_rate: float
    has_waystone: bool
    inventory_free_ratio: float
    clear_speed_norm: float
    currency_rate_norm: float
    is_hideout: bool

    def to_vector(self) -> List[float]:
        return [
            round(max(0.0, min(1.0, float(self.tier_norm))), 6),
            round(max(0.0, min(1.0, float(self.recent_death_rate))), 6),
            1.0 if self.has_waystone else 0.0,
            round(max(0.0, min(1.0, float(self.inventory_free_ratio))), 6),
            round(max(0.0, min(1.0, float(self.clear_speed_norm))), 6),
            round(max(0.0, min(1.0, float(self.currency_rate_norm))), 6),
            1.0 if self.is_hideout else 0.0,
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_norm": round(float(self.tier_norm), 4),
            "recent_death_rate": round(float(self.recent_death_rate), 4),
            "has_waystone": bool(self.has_waystone),
            "inventory_free_ratio": round(float(self.inventory_free_ratio), 4),
            "clear_speed_norm": round(float(self.clear_speed_norm), 4),
            "currency_rate_norm": round(float(self.currency_rate_norm), 4),
            "is_hideout": bool(self.is_hideout),
        }


@dataclass(frozen=True)
class StashActionStep:
    action: str  # "click" | "ctrl_click"
    label: str
    point: Tuple[float, float]


def build_stash_restock_steps(
    *,
    max_items: int = 2,
    anchors: Optional[Dict[str, Any]] = None,
) -> Tuple[StashActionStep, ...]:
    """Build safe Shrine Hideout waystone restock sequence (max 2 tier-1 waystones, close via X, NEVER Esc)."""
    cfg = dict(STASH_ANCHORS_DEFAULT)
    if isinstance(anchors, dict):
        cfg.update(anchors)
    count = max(1, min(2, int(max_items)))
    slots = tuple(cfg["tier1_slots_norm"])[:count]
    steps: List[StashActionStep] = [
        StashActionStep("click", "open_stash", tuple(cfg["stash_label_norm"])),
        StashActionStep("click", "click_map_tab", tuple(cfg["map_tab_norm"])),
        StashActionStep("click", "click_tier1", tuple(cfg["tier1_button_norm"])),
    ]
    for idx, pt in enumerate(slots):
        steps.append(StashActionStep("ctrl_click", f"restock_tier1_slot_{idx}", (float(pt[0]), float(pt[1]))))
    steps.append(StashActionStep("click", "close_stash_x", tuple(cfg["stash_close_x_norm"])))
    return tuple(steps)


def build_stash_loot_steps(
    safe_inventory_points: Sequence[Tuple[float, float]],
    *,
    anchors: Optional[Dict[str, Any]] = None,
) -> Tuple[StashActionStep, ...]:
    """Build safe hideout loot stashing sequence (never touches equipped region or destroys items, close via X)."""
    cfg = dict(STASH_ANCHORS_DEFAULT)
    if isinstance(anchors, dict):
        cfg.update(anchors)
    steps: List[StashActionStep] = [
        StashActionStep("click", "open_stash", tuple(cfg["stash_label_norm"])),
    ]
    for idx, pt in enumerate(safe_inventory_points):
        nx, ny = float(pt[0]), float(pt[1])
        # Hard guard: never click equipped gear zone (x in [0.678, 0.992], y in [0.105, 0.555])
        if 0.678 <= nx <= 0.992 and 0.105 <= ny <= 0.555:
            continue
        steps.append(StashActionStep("ctrl_click", f"stash_loot_slot_{idx}", (round(nx, 4), round(ny, 4))))
    steps.append(StashActionStep("click", "close_stash_x", tuple(cfg["stash_close_x_norm"])))
    return tuple(steps)


def allowed_atlas_actions_for_state(state: AtlasStateFeatures) -> Tuple[str, ...]:
    """Hard safety action mask: block all stash actions in combat fields; favor safe tiering & restock in hideout."""
    if not state.is_hideout:
        # In combat fields: NEVER open stash or sort loot
        if state.recent_death_rate > 0.0:
            return ("step_down_tier", "run_same_tier")
        return ("run_same_tier", "step_up_tier", "step_down_tier")
    # In hideout
    allowed: List[str] = []
    if not state.has_waystone:
        allowed.append("restock_waystones")
        if state.inventory_free_ratio < 0.85:
            allowed.append("stash_loot")
        return tuple(allowed)
    allowed.append("run_same_tier")
    if state.recent_death_rate <= 0.0:
        allowed.append("step_up_tier")
    else:
        allowed.append("step_down_tier")
    if state.inventory_free_ratio < 0.60:
        allowed.append("stash_loot")
    allowed.append("restock_waystones")
    return tuple(allowed)


def compute_atlas_reward(
    *,
    action: str,
    map_entered_or_cleared: bool = False,
    higher_tier_survived: bool = False,
    currency_delta_exalted: float = 0.0,
    restocked_count: int = 0,
    stashed_count: int = 0,
    deaths_delta: int = 0,
    no_waystone_stalled: bool = False,
    executed_action: Optional[str] = None,
    reward_evidence: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute verified objective reward for Atlas & stash loop actions."""
    if action not in ATLAS_ACTIONS or executed_action != action:
        return 0.0
    if type(deaths_delta) is not int or not 0 <= deaths_delta <= 2**53:
        return 0.0
    if deaths_delta:
        return round(PENALTY_ATLAS_DEATH * deaths_delta, 6)
    if not isinstance(reward_evidence, dict) or reward_evidence.get("verified") is not True:
        return 0.0
    event_id = reward_evidence.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        return 0.0
    kind = reward_evidence.get("kind")
    if action in ("run_same_tier", "step_up_tier", "step_down_tier"):
        if kind in ("map_entered", "map_cleared") and map_entered_or_cleared is True:
            return REWARD_MAP_ENTER_OR_CLEAR
    elif action == "restock_waystones" and kind == "waystone_restocked":
        if type(restocked_count) is int and restocked_count > 0:
            return REWARD_RESTOCK_SUCCESS
    elif action == "stash_loot" and kind == "stash_deposited":
        if type(stashed_count) is int and stashed_count > 0:
            return REWARD_STASH_LOOT_SUCCESS
    return 0.0


@dataclass(frozen=True)
class AtlasRLDecision:
    active: bool
    action: Optional[str] = None
    allowed_actions: Tuple[str, ...] = ()
    prob: float = 0.0
    stash_steps: Tuple[StashActionStep, ...] = ()
    blocked_reason: Optional[str] = None


class AtlasPolicyAgent:
    """Linear actor-critic PPO policy for 5-action Atlas & stash loop decisions."""

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        lr: float = 0.08,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = ATLAS_OBS_DIM
        self.action_dim = ATLAS_ACTION_DIM
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        # Mild prior: run_same_tier / step_down_tier / restock_waystones balanced
        self.actor_bias: List[float] = [0.25, 0.10, 0.20, 0.15, 0.10]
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
        _require(len(mask) == self.action_dim, "bad atlas mask length")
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
        _require(0 <= int(action_idx) < self.action_dim and mask[action_idx], "illegal atlas action")
        _require(math.isfinite(float(reward)), "non-finite atlas reward")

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
        p_after = probs_after[action_idx]
        return {
            "prob_before": round(p_before, 6),
            "prob_after": round(p_after, 6),
            "policy_loss": round(policy_loss, 6),
            "value_loss": round(value_loss, 6),
        }

    def to_payload(self, model_hash: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "input_schema": ATLAS_INPUT_SCHEMA,
            "action_schema": ATLAS_ACTION_SCHEMA,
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
        if payload.get("input_schema") != ATLAS_INPUT_SCHEMA or payload.get("action_schema") != ATLAS_ACTION_SCHEMA:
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
    fd, tmp_name = tempfile.mkstemp(prefix=".atlas_policy_", suffix=".tmp", dir=str(path.parent))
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


class AtlasRLRuntime:
    """3rd-axis Atlas & stash loop PPO runtime with safe Shrine Hideout stash sequences."""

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
        self.exp_dir = self.root / "ppo_atlas_experiment"
        self.policy_path = self.exp_dir / self.model_hash / "atlas_policy.json"
        self.session_log_path = self.exp_dir / "session.jsonl"
        self.agent = AtlasPolicyAgent(seed=seed)
        self._load_existing_policy()
        self._initial_policy_id = self.agent.policy_id
        self._lock = Lock()
        self._pending: Optional[Tuple[AtlasStateFeatures, List[float], List[bool], int, float]] = None
        self._decisions = 0
        self._learns = 0
        self._last_action: Optional[str] = None
        self._selected_content: str = "ritual_standard"
        self._target_tier: int = 1
        self._tier_action: str = "hold"
        self._failure_strategy: str = "none"
        self._last_reward: Optional[float] = None
        self._reward_events: set[str] = set()
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None

    def _load_existing_policy(self) -> None:
        try:
            if not self.policy_path.is_file():
                return
            if self.policy_path.stat().st_size > MAX_ATLAS_POLICY_BYTES:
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
        state: AtlasStateFeatures,
        *,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
        greedy: bool = False,
        safe_loot_points: Sequence[Tuple[float, float]] = (),
    ) -> AtlasRLDecision:
        with self._lock:
            if esc_pressed:
                self._pending = None
                return AtlasRLDecision(active=False, blocked_reason="esc_pressed")
            if not foreground_ok:
                self._pending = None
                return AtlasRLDecision(active=False, blocked_reason="foreground_lost")

            allowed = allowed_atlas_actions_for_state(state)
            allowed_set = set(allowed)
            mask = [ax in allowed_set for ax in ATLAS_ACTIONS]
            vec = state.to_vector()
            act_idx, prob, _probs = self.agent.act(vec, mask, greedy=greedy)
            action = ATLAS_ACTIONS[act_idx]

            stash_steps: Tuple[StashActionStep, ...] = ()
            if action == "restock_waystones":
                stash_steps = build_stash_restock_steps(max_items=2)
            elif action == "stash_loot":
                stash_steps = build_stash_loot_steps(safe_loot_points)

            self._pending = (state, vec, mask, act_idx, prob)
            self._decisions += 1
            self._last_action = action
            return AtlasRLDecision(
                active=True,
                action=action,
                allowed_actions=allowed,
                prob=round(prob, 6),
                stash_steps=stash_steps,
            )

    def observe_outcome(
        self,
        *,
        map_entered_or_cleared: bool = False,
        higher_tier_survived: bool = False,
        currency_delta_exalted: float = 0.0,
        restocked_count: int = 0,
        stashed_count: int = 0,
        deaths_delta: int = 0,
        no_waystone_stalled: bool = False,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._pending is None:
                return None
            prev_state, prev_vec, prev_mask, act_idx, old_prob = self._pending
            self._pending = None
            action = ATLAS_ACTIONS[act_idx]
            reward = compute_atlas_reward(
                action=action,
                map_entered_or_cleared=map_entered_or_cleared,
                higher_tier_survived=higher_tier_survived,
                currency_delta_exalted=currency_delta_exalted,
                restocked_count=restocked_count,
                stashed_count=stashed_count,
                deaths_delta=deaths_delta,
                no_waystone_stalled=no_waystone_stalled,
                executed_action=executed_action,
                reward_evidence=reward_evidence,
            )
            if not reward:
                return None
            if reward > 0:
                event_id = reward_evidence["event_id"].strip()
                if event_id in self._reward_events:
                    return None
                self._reward_events.add(event_id)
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

    def update_live_strategy(
        self,
        *,
        current_tier: int = 1,
        deaths_count: int = 0,
        recent_death_rate: float = 0.0,
        clear_speed_norm: float = 0.5,
        pickups: int = 0,
        currency_per_hour: float = 0.0,
        rl_action: Optional[str] = None,
    ) -> Dict[str, Any]:
        """생존·수익 실측 기반으로 고수익 아틀라스 컨텐츠와 목표 티어(up/hold/down)를 갱신한다."""
        plan = select_atlas_tier_and_content(
            current_tier=current_tier,
            deaths_count=deaths_count,
            recent_death_rate=recent_death_rate,
            clear_speed_norm=clear_speed_norm,
            pickups=pickups,
            currency_per_hour=currency_per_hour,
            rl_action=rl_action or self._last_action,
        )
        with self._lock:
            self._selected_content = str(plan["selected_content"])
            self._target_tier = int(plan["target_tier"])
            self._tier_action = str(plan["tier_action"])
            self._failure_strategy = str(plan["failure_strategy"])
        return plan

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "learns": self._learns,
                "last_action": self._last_action,
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "selected_content": self._selected_content,
                "target_tier": self._target_tier,
                "tier_action": self._tier_action,
                "failure_strategy": self._failure_strategy,
                "policy_changed": self.agent.policy_id != self._initial_policy_id,
                "policy_id": self.agent.policy_id,
                "policy_path": str(self.policy_path),
            }


def select_atlas_tier_and_content(
    *,
    current_tier: int = 1,
    deaths_count: int = 0,
    recent_death_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
    pickups: int = 0,
    currency_per_hour: float = 0.0,
    rl_action: Optional[str] = None,
) -> Dict[str, Any]:
    """생존(사망률)과 파밍 수익(줍기·시간당 커런시)을 결합해 아틀라스 목표 티어와 고수익 컨텐츠를 결정."""
    tier = max(1, min(16, int(current_tier or 1)))
    deaths = max(0, int(deaths_count))
    death_rate = max(0.0, min(1.0, float(recent_death_rate)))
    clear_spd = max(0.0, min(1.0, float(clear_speed_norm)))
    cph = max(0.0, float(currency_per_hour))
    act = str(rl_action or "")

    high_risk = deaths >= 2 or death_rate >= 0.35 or act == "step_down_tier"
    stable_profit = (
        deaths == 0
        and death_rate < 0.10
        and clear_spd >= 0.55
        and (int(pickups) >= 1 or cph >= 15.0 or act == "step_up_tier")
    )

    if high_risk:
        if tier > 1:
            return {
                "tier_action": "down",
                "target_tier": max(1, tier - 1),
                "selected_content": "safe_standard_mapping",
                "failure_strategy": "lower_tier_and_boost_ehp",
            }
        return {
            "tier_action": "hold",
            "target_tier": 1,
            "selected_content": "safe_standard_mapping",
            "failure_strategy": "boost_ehp_at_t1",
        }

    if stable_profit:
        next_tier = min(16, tier + 1)
        content = "breach_delirium" if (cph >= 40.0 or next_tier >= 10) else "ritual_expedition"
        return {
            "tier_action": "up" if next_tier > tier else "hold",
            "target_tier": next_tier,
            "selected_content": content,
            "failure_strategy": "none",
        }

    return {
        "tier_action": "hold",
        "target_tier": tier,
        "selected_content": "ritual_standard",
        "failure_strategy": "none",
    }
