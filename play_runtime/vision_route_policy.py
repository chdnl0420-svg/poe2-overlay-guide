"""Isolated PPO policy, persistence, and safe candidate promotion gate for route navigation."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import tempfile
from collections import deque
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROUTE_OBS_DIM = 12
ROUTE_ACTION_DIM = 8
ROUTE_INPUT_SCHEMA = "route_obs_v1"
ROUTE_ACTION_SCHEMA = "route_dir8_v1"
MAX_POLICY_BYTES = 65536


def _require(valid: bool, msg: str = "invalid route policy state") -> None:
    if not valid:
        raise ValueError(msg)


def _finite_list(values: Sequence[Any], expected_len: int) -> List[float]:
    _require(isinstance(values, (list, tuple)) and len(values) == expected_len, "bad vector length")
    out: List[float] = []
    for x in values:
        _require(type(x) in (int, float) and math.isfinite(float(x)), "non-finite value")
        out.append(float(x))
    return out


def _valid_mask(mask: Sequence[Any]) -> List[bool]:
    _require(isinstance(mask, (list, tuple)) and len(mask) == ROUTE_ACTION_DIM, "bad mask length")
    _require(all(type(m) is bool for m in mask), "mask must be bools")
    _require(any(mask), "mask must have at least one legal action")
    return list(mask)


def _softmax_masked(logits: Sequence[float], mask: Sequence[bool]) -> List[float]:
    legal_logits = [logits[i] for i, ok in enumerate(mask) if ok]
    max_l = max(legal_logits)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class RoutePolicyAgent:
    """Lightweight linear actor-critic PPO agent isolated for route direction selection."""

    def __init__(
        self,
        obs_dim: int = ROUTE_OBS_DIM,
        action_dim: int = ROUTE_ACTION_DIM,
        *,
        seed: Optional[int] = None,
        lr: float = 0.05,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        self.actor_bias: List[float] = [0.0 for _ in range(self.action_dim)]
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
        out: List[float] = []
        for a in range(self.action_dim):
            w = self.actor_weight[a]
            val = self.actor_bias[a] + sum(w[i] * obs[i] for i in range(self.obs_dim))
            out.append(val)
        return out

    def value(self, obs: Sequence[float]) -> float:
        return self.critic_bias + sum(self.critic_weight[i] * obs[i] for i in range(self.obs_dim))

    def probabilities(self, obs: Sequence[float], mask: Sequence[bool]) -> List[float]:
        x = _finite_list(obs, self.obs_dim)
        m = _valid_mask(mask)
        return _softmax_masked(self._logits(x), m)

    def act(self, obs: Sequence[float], mask: Sequence[bool]) -> Tuple[int, float, List[float]]:
        probs = self.probabilities(obs, mask)
        r = self.rng.random()
        acc = 0.0
        chosen = next(i for i, ok in enumerate(mask) if ok)
        for i, p in enumerate(probs):
            if not mask[i]:
                continue
            acc += p
            if r <= acc:
                chosen = i
                break
        prob = max(probs[chosen], 1e-12)
        return chosen, math.log(prob), probs

    def update(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        """Apply a single PPO clipped policy gradient + value update over rollout rows."""
        _require(len(rows) > 0, "empty rollout")
        grad_aw = [[0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)]
        grad_ab = [0.0 for _ in range(self.action_dim)]
        grad_cw = [0.0 for _ in range(self.obs_dim)]
        grad_cb = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        n = float(len(rows))

        for row in rows:
            obs = _finite_list(row["obs"], self.obs_dim)
            mask = _valid_mask(row["mask"])
            action = int(row["action"])
            _require(0 <= action < self.action_dim and mask[action], "illegal action in rollout")
            old_logp = float(row["old_logprob"])
            reward = float(row["reward"])
            _require(math.isfinite(old_logp) and math.isfinite(reward), "non-finite rollout scalar")

            probs = _softmax_masked(self._logits(obs), mask)
            p_act = max(probs[action], 1e-12)
            new_logp = math.log(p_act)
            ratio = math.exp(max(-10.0, min(10.0, new_logp - old_logp)))
            v = self.value(obs)
            adv = reward - v

            clipped_ratio = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, ratio))
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            policy_loss_sum += -min(surr1, surr2)
            value_loss_sum += 0.5 * (adv * adv)

            # Policy gradient wrt logits: (1_{a==action} - p_a) * weight
            eff_adv = adv * (ratio if surr1 <= surr2 else 0.0)
            if eff_adv == 0.0:
                # Fallback unclipped sign step when ratio is at boundary
                eff_adv = 0.5 * adv
            for a in range(self.action_dim):
                if not mask[a]:
                    continue
                d_logit = ((1.0 if a == action else 0.0) - probs[a]) * eff_adv
                grad_ab[a] += d_logit / n
                for i in range(self.obs_dim):
                    grad_aw[a][i] += (d_logit * obs[i]) / n

            # Critic gradient
            grad_cb += adv / n
            for i in range(self.obs_dim):
                grad_cw[i] += (adv * obs[i]) / n

        for a in range(self.action_dim):
            self.actor_bias[a] += self.lr * grad_ab[a]
            for i in range(self.obs_dim):
                self.actor_weight[a][i] += self.lr * grad_aw[a][i]
        self.critic_bias += self.lr * grad_cb
        for i in range(self.obs_dim):
            self.critic_weight[i] += self.lr * grad_cw[i]

        self.policy_id = self._compute_policy_id()
        return {
            "policy_loss": policy_loss_sum / n,
            "value_loss": value_loss_sum / n,
        }


def snapshot_route_policy(agent: RoutePolicyAgent, model_hash: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "version": 1,
        "model_hash": model_hash,
        "policy_id": agent.policy_id,
        "input_schema": ROUTE_INPUT_SCHEMA,
        "action_schema": ROUTE_ACTION_SCHEMA,
        "actor_weight": [list(row) for row in agent.actor_weight],
        "actor_bias": list(agent.actor_bias),
        "critic_weight": list(agent.critic_weight),
        "critic_bias": float(agent.critic_bias),
    }
    data["sha256"] = _canonical_sha256(data)
    return data


def save_route_policy(path: Path, agent: RoutePolicyAgent, model_hash: str) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = snapshot_route_policy(agent, model_hash)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with stream:
            json.dump(data, stream, allow_nan=False, sort_keys=True)
        os.replace(stream.name, path)
    except Exception:
        Path(stream.name).unlink(missing_ok=True)
        raise
    return data


def load_route_policy(path: Path, model_hash: str) -> RoutePolicyAgent:
    path = Path(path)
    agent = RoutePolicyAgent()
    if not path.exists():
        return agent
    _require(path.is_file() and path.stat().st_size <= MAX_POLICY_BYTES, "invalid policy file size")
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), "policy json must be dict")
    _require(data.get("version") == 1, "unsupported policy version")
    _require(data.get("model_hash") == model_hash, "model_hash mismatch")
    _require(data.get("input_schema") == ROUTE_INPUT_SCHEMA, "input_schema mismatch")
    _require(data.get("action_schema") == ROUTE_ACTION_SCHEMA, "action_schema mismatch")
    expected_sha = _canonical_sha256(data)
    _require(data.get("sha256") == expected_sha, "policy sha256 mismatch")

    aw = data["actor_weight"]
    _require(isinstance(aw, list) and len(aw) == ROUTE_ACTION_DIM, "bad actor_weight rows")
    agent.actor_weight = [_finite_list(row, ROUTE_OBS_DIM) for row in aw]
    agent.actor_bias = _finite_list(data["actor_bias"], ROUTE_ACTION_DIM)
    agent.critic_weight = _finite_list(data["critic_weight"], ROUTE_OBS_DIM)
    cb = data["critic_bias"]
    _require(type(cb) in (int, float) and math.isfinite(float(cb)), "bad critic_bias")
    agent.critic_bias = float(cb)
    agent.policy_id = agent._compute_policy_id()
    _require(agent.policy_id == data.get("policy_id"), "policy_id mismatch")
    return agent


class RoutePolicyWorker:
    """Stateful worker for route_act / route_learn isolated under training/ppo_route_experiment/."""

    def __init__(self, root: Path | str, model_hash: str) -> None:
        self.root = Path(root)
        self.key = str(model_hash)
        self.agent: Optional[RoutePolicyAgent] = None
        self.pending: deque = deque(maxlen=64)
        self.lock = Lock()

    def _policy_path(self) -> Path:
        _require(bool(re.fullmatch(r"[0-9a-f]{64}", self.key)), "invalid model hash")
        root = Path(self.root)
        _require(root.is_absolute() and ".." not in root.parts, "invalid root path")
        _require(root.resolve() == root and bool(root.name) and not str(root).startswith("\\\\"))
        path = root / "ppo_route_experiment" / self.key / "policy.json"
        _require(path.resolve() == path and not path.is_symlink(), "unsafe policy path")
        return path

    def request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            try:
                path = self._policy_path()
                if self.agent is None:
                    self.agent = load_route_policy(path, self.key)
                op = request.get("op")
                if op == "route_act":
                    return self._route_act(request)
                _require(op == "route_learn", "unknown route op")
                return self._route_learn(request, path)
            except Exception:
                return {"ok": False}

    def _route_act(self, request: Dict[str, Any]) -> Dict[str, Any]:
        _require(request.keys() == {"op", "obs", "mask"}, "bad route_act keys")
        obs = _finite_list(request["obs"], ROUTE_OBS_DIM)
        mask = _valid_mask(request["mask"])
        legal_count = sum(1 for m in mask if m)
        action, logp, probs = self.agent.act(obs, mask)
        _require(math.isfinite(logp) and all(math.isfinite(p) for p in probs))
        learnable = legal_count >= 2
        if learnable:
            self.pending.append((tuple(obs), tuple(mask), action, logp, self.agent.policy_id))
        return {
            "ok": True,
            "action": action,
            "old_logprob": logp,
            "policy_id": self.agent.policy_id,
            "probabilities": probs,
            "learnable": learnable,
            "legal_count": legal_count,
        }

    def _route_learn(self, request: Dict[str, Any], path: Path) -> Dict[str, Any]:
        _require(request.keys() == {"op", "decisions", "rewards"}, "bad route_learn keys")
        decisions = request["decisions"]
        rewards = request["rewards"]
        _require(
            isinstance(decisions, list)
            and isinstance(rewards, list)
            and 0 < len(decisions) == len(rewards) <= len(self.pending),
            "bad decisions/rewards length",
        )
        rows: List[Dict[str, Any]] = []
        pending_iter = iter(self.pending)
        for dec, rew in zip(decisions, rewards, strict=True):
            _require(isinstance(dec, dict) and isinstance(rew, dict), "row must be dict")
            obs = _finite_list(dec["obs"], ROUTE_OBS_DIM)
            mask = _valid_mask(dec["mask"])
            _require(sum(1 for m in mask if m) >= 2, "single-choice decision cannot be learned")
            action = int(dec["action"])
            old_logp = float(dec["old_logprob"])
            pol_id = str(dec["policy_id"])
            _require(pol_id == self.agent.policy_id, "stale policy_id")
            evidence = (tuple(obs), tuple(mask), action, old_logp, pol_id)
            _require(any(item == evidence for item in pending_iter), "unrecorded decision")
            reward_val = float(rew["reward"])
            _require(math.isfinite(reward_val), "non-finite reward")
            rows.append(
                {
                    "obs": obs,
                    "mask": mask,
                    "action": action,
                    "old_logprob": old_logp,
                    "reward": reward_val,
                }
            )
        _require(any(r["reward"] != 0.0 for r in rows), "zero-reward rollout")

        first = rows[0]
        before = self.agent.probabilities(first["obs"], first["mask"])[first["action"]]
        candidate = copy.deepcopy(self.agent)
        losses = candidate.update(rows)
        after = candidate.probabilities(first["obs"], first["mask"])[first["action"]]
        _require(candidate.policy_id != self.agent.policy_id, "policy did not change")
        save_route_policy(path, candidate, self.key)
        try:
            log_path = self.root / "ppo_route_experiment" / "session.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_hash": self.key,
                "before": before,
                "after": after,
                "policy_id": candidate.policy_id,
                "reward_sum": float(sum(r["reward"] for r in rows)),
                "policy_loss": losses["policy_loss"],
                "value_loss": losses["value_loss"],
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
        except Exception:
            pass
        self.agent = candidate
        self.pending.clear()
        return {
            "ok": True,
            "before": before,
            "after": after,
            "policy_id": candidate.policy_id,
            "policy_loss": losses["policy_loss"],
            "value_loss": losses["value_loss"],
        }


@dataclass(frozen=True)
class RouteCandidateMetrics:
    eval_set_id: str
    sessions: Tuple[str, ...]
    sample_count: int
    new_progress_dist: float
    arrivals: int
    avg_arrival_sec: float
    loop_ratio: float
    lost_count: int
    evade_false_penalty: int
    deaths: int
    safety_regressions: int
    input_guard_failures: int = 0


@dataclass(frozen=True)
class RouteCandidateComparison:
    before_hash: str
    after_hash: str
    input_schema: str
    action_schema: str
    eval_set_id: str
    sessions: Tuple[str, ...]
    sample_count: int
    promoted: bool
    reject_reasons: Tuple[str, ...] = field(default_factory=tuple)
    deltas: Dict[str, float] = field(default_factory=dict)


def evaluate_route_candidate(
    before_hash: str,
    after_hash: str,
    before: RouteCandidateMetrics,
    after: RouteCandidateMetrics,
    *,
    min_samples: int = 20,
) -> RouteCandidateComparison:
    """Compare before/after route policies on identical eval set and enforce safety promotion gate."""
    reasons: List[str] = []
    if after.eval_set_id != before.eval_set_id:
        reasons.append("eval_set_mismatch")
    if after.sample_count < int(min_samples):
        reasons.append("insufficient_samples")
    if after.safety_regressions > before.safety_regressions:
        reasons.append("safety_regression")
    if after.deaths > before.deaths:
        reasons.append("death_increase")
    if after.input_guard_failures > 0:
        reasons.append("input_guard_failure")
    if after.evade_false_penalty > before.evade_false_penalty:
        reasons.append("evade_false_penalty_increase")

    progress_delta = after.new_progress_dist - before.new_progress_dist
    arrivals_delta = after.arrivals - before.arrivals
    loop_delta = after.loop_ratio - before.loop_ratio
    lost_delta = after.lost_count - before.lost_count

    if progress_delta <= 0.0 and arrivals_delta <= 0:
        reasons.append("no_route_improvement")
    if loop_delta > 0.05:
        reasons.append("loop_ratio_regressed")
    if lost_delta > 0:
        reasons.append("lost_count_regressed")

    deltas = {
        "new_progress_dist": round(progress_delta, 4),
        "arrivals": float(arrivals_delta),
        "avg_arrival_sec": round(after.avg_arrival_sec - before.avg_arrival_sec, 4),
        "loop_ratio": round(loop_delta, 4),
        "lost_count": float(lost_delta),
        "deaths": float(after.deaths - before.deaths),
        "safety_regressions": float(after.safety_regressions - before.safety_regressions),
    }
    return RouteCandidateComparison(
        before_hash=before_hash,
        after_hash=after_hash,
        input_schema=ROUTE_INPUT_SCHEMA,
        action_schema=ROUTE_ACTION_SCHEMA,
        eval_set_id=after.eval_set_id,
        sessions=tuple(after.sessions),
        sample_count=after.sample_count,
        promoted=(len(reasons) == 0),
        reject_reasons=tuple(reasons),
        deltas=deltas,
    )
