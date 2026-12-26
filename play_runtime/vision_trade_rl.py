"""4th-axis Trade & Crafting Currency Reinforcement Learning (ppo_trade_experiment)."""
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

TRADE_OBS_DIM = 7
TRADE_ACTIONS: Tuple[str, ...] = (
    "list_on_angie_market",
    "search_trade_upgrade",
    "craft_upgrade_or_profit",
    "hold_currency",
    "skip_trade",
)
TRADE_ACTION_DIM = len(TRADE_ACTIONS)
TRADE_INPUT_SCHEMA = "trade_obs_v1"
TRADE_ACTION_SCHEMA = "trade_act5_v1"
MAX_TRADE_POLICY_BYTES = 65536


def _require(valid: bool, msg: str = "invalid trade RL state") -> None:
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
    _require(bool(legal), "trade mask must allow at least one action")
    max_l = max(legal)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate trade softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class TradeStateFeatures:
    is_hideout: bool
    currency_count_norm: float
    currency_per_hour_norm: float
    stash_sellable_norm: float
    upgrade_gap_norm: float
    craft_ev_margin: float  # >0 when direct crafting is cheaper/more profitable than market buy
    market_active: bool

    def to_vector(self) -> List[float]:
        return [
            1.0 if self.is_hideout else 0.0,
            round(max(0.0, min(1.0, float(self.currency_count_norm))), 6),
            round(max(0.0, min(1.0, float(self.currency_per_hour_norm))), 6),
            round(max(0.0, min(1.0, float(self.stash_sellable_norm))), 6),
            round(max(0.0, min(1.0, float(self.upgrade_gap_norm))), 6),
            round(max(-1.0, min(1.0, float(self.craft_ev_margin))), 6),
            1.0 if self.market_active else 0.0,
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_hideout": bool(self.is_hideout),
            "currency_count_norm": round(float(self.currency_count_norm), 4),
            "currency_per_hour_norm": round(float(self.currency_per_hour_norm), 4),
            "stash_sellable_norm": round(float(self.stash_sellable_norm), 4),
            "upgrade_gap_norm": round(float(self.upgrade_gap_norm), 4),
            "craft_ev_margin": round(float(self.craft_ev_margin), 4),
            "market_active": bool(self.market_active),
        }


def allowed_trade_actions_for_state(
    state: TradeStateFeatures,
    *,
    allow_planning_in_field: bool = False,
) -> Tuple[str, ...]:
    """Hard safety mask: 100% block trade/craft clicks in combat fields; optionally allow non-click strategy planning."""
    if not state.is_hideout:
        if allow_planning_in_field:
            return ("hold_currency", "skip_trade")
        return ("skip_trade",)
    allowed: List[str] = ["hold_currency", "skip_trade"]
    if state.stash_sellable_norm > 0.0:
        allowed.insert(0, "list_on_angie_market")
    if state.currency_count_norm > 0.0 and state.upgrade_gap_norm > 0.0:
        allowed.insert(0, "search_trade_upgrade")
    if state.craft_ev_margin > 0.0 and state.currency_count_norm > 0.0:
        allowed.insert(0, "craft_upgrade_or_profit")
    return tuple(allowed)


def compute_trade_reward(
    *,
    action: str,
    cph_delta_norm: float = 0.0,
    profitable_craft_or_upgrade: bool = False,
    loss_or_unsold_stall: bool = False,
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
        "list_on_angie_market": "trade_completed",
        "search_trade_upgrade": "trade_completed",
        "craft_upgrade_or_profit": "craft_completed",
    }.get(action)
    if not expected or reward_evidence.get("kind") != expected:
        return 0.0
    profit = reward_evidence.get("net_profit")
    values = (profit, cph_delta_norm)
    try:
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            return 0.0
    except OverflowError:
        return 0.0
    if not profit:
        return 0.0
    return 0.6 if profit > 0 else -0.15


@dataclass(frozen=True)
class TradeRLDecision:
    active: bool
    action: Optional[str] = None
    allowed_actions: Tuple[str, ...] = ()
    prob: float = 0.0
    blocked_reason: Optional[str] = None


class TradePolicyAgent:
    """Linear actor-critic PPO agent for 5-action trade & crafting optimization."""

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        lr: float = 0.08,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = TRADE_OBS_DIM
        self.action_dim = TRADE_ACTION_DIM
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        self.actor_bias: List[float] = [0.20, 0.20, 0.25, 0.10, 0.05]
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
        _require(len(mask) == self.action_dim, "bad trade mask length")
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
        _require(0 <= int(action_idx) < self.action_dim and mask[action_idx], "illegal trade action")
        _require(math.isfinite(float(reward)), "non-finite trade reward")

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
            "input_schema": TRADE_INPUT_SCHEMA,
            "action_schema": TRADE_ACTION_SCHEMA,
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
        if payload.get("input_schema") != TRADE_INPUT_SCHEMA or payload.get("action_schema") != TRADE_ACTION_SCHEMA:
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
    fd, tmp_name = tempfile.mkstemp(prefix=".trade_policy_", suffix=".tmp", dir=str(path.parent))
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


class TradeRLRuntime:
    """4th-axis Trade & Crafting PPO runtime (hideout-only, zero item destruction, zero Esc)."""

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
        self.exp_dir = self.root / "ppo_trade_experiment"
        self.policy_path = self.exp_dir / self.model_hash / "trade_policy.json"
        self.session_log_path = self.exp_dir / "session.jsonl"
        self.agent = TradePolicyAgent(seed=seed)
        self._load_existing_policy()
        self._initial_policy_id = self.agent.policy_id
        self._lock = Lock()
        self._seen_events = deque(maxlen=512)
        self._pending: Optional[Tuple[TradeStateFeatures, List[float], List[bool], int, float]] = None
        self._decisions = 0
        self._learns = 0
        self._last_action: Optional[str] = None
        self._last_reward: Optional[float] = None
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None

    def _load_existing_policy(self) -> None:
        try:
            if not self.policy_path.is_file() or self.policy_path.stat().st_size > MAX_TRADE_POLICY_BYTES:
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
        state: TradeStateFeatures,
        *,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
        greedy: bool = False,
        allow_planning_in_field: bool = False,
    ) -> TradeRLDecision:
        with self._lock:
            if esc_pressed:
                self._pending = None
                return TradeRLDecision(active=False, blocked_reason="esc_pressed")
            if not foreground_ok:
                self._pending = None
                return TradeRLDecision(active=False, blocked_reason="foreground_lost")

            allowed = allowed_trade_actions_for_state(state, allow_planning_in_field=allow_planning_in_field)
            allowed_set = set(allowed)
            mask = [ax in allowed_set for ax in TRADE_ACTIONS]
            vec = state.to_vector()
            act_idx, prob, _probs = self.agent.act(vec, mask, greedy=greedy)
            action = TRADE_ACTIONS[act_idx]
            self._pending = (state, vec, mask, act_idx, prob)
            self._decisions += 1
            self._last_action = action
            return TradeRLDecision(active=True, action=action, allowed_actions=allowed, prob=round(prob, 6))

    def observe_outcome(
        self,
        *,
        cph_delta_norm: float = 0.0,
        profitable_craft_or_upgrade: bool = False,
        loss_or_unsold_stall: bool = False,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._pending is None:
                return None
            prev_state, prev_vec, prev_mask, act_idx, old_prob = self._pending
            self._pending = None
            action = TRADE_ACTIONS[act_idx]
            if prev_state.is_hideout is not True or not all(map(math.isfinite, prev_vec)):
                return None
            reward = compute_trade_reward(
                executed_action=executed_action,
                reward_evidence=reward_evidence,
                action=action,
                cph_delta_norm=cph_delta_norm,
                profitable_craft_or_upgrade=profitable_craft_or_upgrade,
                loss_or_unsold_stall=loss_or_unsold_stall,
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

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "learns": self._learns,
                "last_action": self._last_action,
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "policy_changed": self.agent.policy_id != self._initial_policy_id,
                "policy_id": self.agent.policy_id,
                "policy_path": str(self.policy_path),
            }


def score_trade_candidate_upgrade(
    base_stats: Dict[str, Any],
    candidate_stats: Dict[str, Any],
    *,
    slot: Optional[str] = None,
) -> Dict[str, Any]:
    """4축 거래/크래프팅 후보 장비의 DPS·생존력(EHP) 변화량을 부위 규칙(활/화살통 DPS 100%)에 맞춰 정교하게 평가."""
    from .poe2_build_calculator import evaluate_upgrade_delta
    return evaluate_upgrade_delta(base_stats, candidate_stats, slot=slot)


def score_trade_item_text_upgrade(
    base_stats: Dict[str, Any],
    current_item_text: str,
    candidate_item_text: str,
    *,
    slot: Optional[str] = None,
) -> Dict[str, Any]:
    """4축 거래/크래프팅에서 실제 PoE2 Ctrl+C 한글·영문 아이템 교체 전후 DPS·EHP 평가."""
    from .poe2_build_calculator import evaluate_item_text_upgrade
    return evaluate_item_text_upgrade(base_stats, current_item_text, candidate_item_text, slot=slot)
