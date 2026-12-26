"""0th-axis Meta Reinforcement Learning (ppo_meta_experiment): selects & prioritizes the 5 sub-RL axes."""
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

META_AXES: Tuple[str, ...] = (
    "route_rl",
    "combat_rl",
    "atlas_loop_rl",
    "trade_craft_rl",
    "build_research_rl",
)
META_ACTION_DIM = len(META_AXES)
META_OBS_DIM = 9
META_INPUT_SCHEMA = "meta_obs_v1"
META_ACTION_SCHEMA = "meta_axis5_v1"
MAX_META_POLICY_BYTES = 65536


def _require(valid: bool, msg: str = "invalid meta RL state") -> None:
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
    _require(bool(legal), "meta mask must allow at least one axis")
    max_l = max(legal)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate meta softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class MetaStateFeatures:
    is_hideout: bool
    is_field: bool
    enemy_count_norm: float
    hp_ratio: float
    recent_death_rate: float
    has_waystone: bool
    inventory_free_ratio: float
    currency_rate_norm: float
    last_axis_reward: float

    def to_vector(self) -> List[float]:
        return [
            1.0 if self.is_hideout else 0.0,
            1.0 if self.is_field else 0.0,
            round(max(0.0, min(1.0, float(self.enemy_count_norm))), 6),
            round(max(0.0, min(1.0, float(self.hp_ratio))), 6),
            round(max(0.0, min(1.0, float(self.recent_death_rate))), 6),
            1.0 if self.has_waystone else 0.0,
            round(max(0.0, min(1.0, float(self.inventory_free_ratio))), 6),
            round(max(0.0, min(1.0, float(self.currency_rate_norm))), 6),
            round(max(-1.0, min(1.0, float(self.last_axis_reward))), 6),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_hideout": bool(self.is_hideout),
            "is_field": bool(self.is_field),
            "enemy_count_norm": round(float(self.enemy_count_norm), 4),
            "hp_ratio": round(float(self.hp_ratio), 4),
            "recent_death_rate": round(float(self.recent_death_rate), 4),
            "has_waystone": bool(self.has_waystone),
            "inventory_free_ratio": round(float(self.inventory_free_ratio), 4),
            "currency_rate_norm": round(float(self.currency_rate_norm), 4),
            "last_axis_reward": round(float(self.last_axis_reward), 4),
        }


def allowed_axes_for_state(
    state: MetaStateFeatures,
    *,
    exclude_legacy_route: bool = False,
) -> Tuple[str, ...]:
    """Hard safety action mask: never allow combat in hideout/town or trade/build in combat."""
    if state.is_hideout:
        return ("atlas_loop_rl", "trade_craft_rl", "build_research_rl")
    if state.is_field:
        if exclude_legacy_route:
            if state.enemy_count_norm > 0.0 or state.hp_ratio < 0.70:
                return ("combat_rl", "build_research_rl")
            return ("combat_rl", "atlas_loop_rl", "build_research_rl")
        if state.enemy_count_norm > 0.0 or state.hp_ratio < 0.70:
            return ("combat_rl", "route_rl")
        return ("route_rl", "combat_rl", "atlas_loop_rl")
    if exclude_legacy_route:
        return ("atlas_loop_rl", "combat_rl")
    return ("atlas_loop_rl", "route_rl")


def _mask_from_axes(allowed: Sequence[str]) -> List[bool]:
    allowed_set = set(allowed)
    return [ax in allowed_set for ax in META_AXES]


def compute_meta_reward(
    *,
    currency_delta_exalted: float = 0.0,
    progress_reward: float = 0.0,
    deaths_delta: int = 0,
    stalled: bool = False,
) -> float:
    """Objective meta reward: currency gain + progress/kill/map advancement - death/stall penalties."""
    curr_bonus = max(-0.5, min(1.0, float(currency_delta_exalted) * 0.50))
    prog_bonus = max(-0.5, min(1.0, float(progress_reward)))
    death_pen = -1.00 * max(0, int(deaths_delta))
    stall_pen = -0.10 if stalled else 0.0
    return round(curr_bonus + prog_bonus + death_pen + stall_pen, 6)


def compute_learning_priority(
    probs: Sequence[float],
    state: MetaStateFeatures,
) -> Dict[str, float]:
    """Compute normalized per-axis learning priority weights (sum == 1.0)."""
    base = [max(0.05, float(p)) for p in probs]
    death_r = max(0.0, min(1.0, float(state.recent_death_rate)))
    curr_r = max(0.0, min(1.0, float(state.currency_rate_norm)))
    # High death rate boosts combat_rl (idx 1) and build_research_rl (idx 4)
    base[1] += death_r * 0.45
    base[4] += death_r * 0.35
    # Low currency rate boosts atlas_loop_rl (idx 2) and trade_craft_rl (idx 3)
    base[2] += (1.0 - curr_r) * 0.15
    base[3] += (1.0 - curr_r) * 0.10
    total = sum(base)
    normed = [v / total for v in base]
    out = {META_AXES[i]: round(normed[i], 6) for i in range(META_ACTION_DIM)}
    # Adjust rounding drift so sum is strictly 1.000000
    diff = round(1.0 - sum(out.values()), 6)
    if abs(diff) > 0:
        max_k = max(out, key=lambda k: out[k])
        out[max_k] = round(out[max_k] + diff, 6)
    return out


@dataclass(frozen=True)
class MetaRLDecision:
    active: bool
    selected_axis: Optional[str] = None
    allowed_axes: Tuple[str, ...] = ()
    prob: float = 0.0
    learning_priority: Optional[Dict[str, float]] = None
    blocked_reason: Optional[str] = None


class MetaPolicyAgent:
    """Linear actor-critic PPO agent choosing which sub-RL axis to run & prioritize."""

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        lr: float = 0.08,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = META_OBS_DIM
        self.action_dim = META_ACTION_DIM
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        # Mild prior: route/combat/atlas active first, trade/build adapt via currency & death rewards
        self.actor_bias: List[float] = [0.20, 0.30, 0.25, 0.05, 0.05]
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
        _require(len(mask) == self.action_dim, "bad meta mask length")
        return _softmax_masked(self._logits(x), mask)

    def all_probabilities(self, obs: Sequence[float]) -> List[float]:
        return self.probabilities(obs, [True] * self.action_dim)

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
        _require(0 <= int(action_idx) < self.action_dim and mask[action_idx], "illegal meta axis")
        _require(math.isfinite(float(reward)), "non-finite meta reward")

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
            "input_schema": META_INPUT_SCHEMA,
            "action_schema": META_ACTION_SCHEMA,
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
        if payload.get("input_schema") != META_INPUT_SCHEMA or payload.get("action_schema") != META_ACTION_SCHEMA:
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
    fd, tmp_name = tempfile.mkstemp(prefix=".meta_policy_", suffix=".tmp", dir=str(path.parent))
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


class MetaRLRuntime:
    """0th-axis meta RL orchestrator: chooses sub-RL axis under hard safety masks and learns priorities."""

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
        self.exp_dir = self.root / "ppo_meta_experiment"
        self.policy_path = self.exp_dir / self.model_hash / "meta_policy.json"
        self.session_log_path = self.exp_dir / "session.jsonl"
        self.agent = MetaPolicyAgent(seed=seed)
        self._load_existing_policy()
        self._initial_policy_id = self.agent.policy_id
        self._lock = Lock()
        self._pending: Optional[Tuple[MetaStateFeatures, List[float], List[bool], Tuple[str, ...], int, float, Dict[str, float]]] = None
        self._decisions = 0
        self._learns = 0
        self._credited_events: set[str] = set()
        self._selected_axis: Optional[str] = None
        self._allowed_axes: Tuple[str, ...] = ()
        self._learning_priority: Dict[str, float] = {ax: round(1.0 / META_ACTION_DIM, 6) for ax in META_AXES}
        self._last_reward: Optional[float] = None
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None

    def _load_existing_policy(self) -> None:
        try:
            if not self.policy_path.is_file():
                return
            if self.policy_path.stat().st_size > MAX_META_POLICY_BYTES:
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
        state: MetaStateFeatures,
        *,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
        greedy: bool = False,
        exclude_legacy_route: bool = False,
    ) -> MetaRLDecision:
        """Choose which sub-RL axis to run under hard safety masks and compute learning_priority."""
        with self._lock:
            if esc_pressed:
                self._pending = None
                return MetaRLDecision(active=False, blocked_reason="esc_pressed")
            if not foreground_ok:
                self._pending = None
                return MetaRLDecision(active=False, blocked_reason="foreground_lost")

            allowed = allowed_axes_for_state(state, exclude_legacy_route=exclude_legacy_route)
            mask = _mask_from_axes(allowed)
            vec = state.to_vector()
            act_idx, prob, _masked_probs = self.agent.act(vec, mask, greedy=greedy)
            selected = META_AXES[act_idx]
            all_probs = self.agent.all_probabilities(vec)
            priority = compute_learning_priority(all_probs, state)

            self._pending = (state, vec, mask, allowed, act_idx, prob, priority)
            self._decisions += 1
            self._selected_axis = selected
            self._allowed_axes = allowed
            self._learning_priority = priority
            return MetaRLDecision(
                active=True,
                selected_axis=selected,
                allowed_axes=allowed,
                prob=round(prob, 6),
                learning_priority=dict(priority),
            )

    def observe_outcome(
        self,
        *,
        currency_delta_exalted: float = 0.0,
        progress_reward: float = 0.0,
        deaths_delta: int = 0,
        stalled: bool = False,
        credited_axis: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update meta PPO policy from observed sub-axis outcome and persist meta_policy.json + session.jsonl."""
        with self._lock:
            if self._pending is None:
                return None
            prev_state, prev_vec, prev_mask, allowed, act_idx, old_prob, priority = self._pending
            self._pending = None
            selected = META_AXES[act_idx]
            event_id = event_id.strip() if type(event_id) is str else ""
            if (
                credited_axis != selected or selected == "route_rl"
                or not event_id or event_id in self._credited_events
                or type(progress_reward) not in (float, int)
                or not math.isfinite(progress_reward)
                or type(deaths_delta) is not int or deaths_delta not in (0, 1)
            ):
                return None
            reward = compute_meta_reward(progress_reward=0 if deaths_delta else progress_reward,
                                         deaths_delta=deaths_delta)
            if not reward:
                return None
            self._credited_events.add(event_id)
            stats = self.agent.update_step(prev_vec, prev_mask, act_idx, old_prob, reward)
            self._learns += 1
            self._last_reward = reward
            self._last_before_prob = stats["prob_before"]
            self._last_after_prob = stats["prob_after"]
            # Refresh learning_priority with updated weights
            all_probs = self.agent.all_probabilities(prev_vec)
            self._learning_priority = compute_learning_priority(all_probs, prev_state)
            self._save_policy()
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_hash": self.model_hash,
                "selected_axis": selected,
                "event_id": event_id,
                "allowed_axes": list(allowed),
                "learning_priority": dict(self._learning_priority),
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

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "learns": self._learns,
                "selected_axis": self._selected_axis,
                "allowed_axes": list(self._allowed_axes),
                "learning_priority": dict(self._learning_priority),
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "policy_changed": self.agent.policy_id != self._initial_policy_id,
                "policy_id": self.agent.policy_id,
                "policy_path": str(self.policy_path),
            }
