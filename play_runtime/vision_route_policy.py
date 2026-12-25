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


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _read_jsonl_dicts(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _find_latest_route_policy(
    exp_dir: Path,
    preferred_hash: str = "",
) -> Tuple[Optional[Path], str]:
    if preferred_hash and re.fullmatch(r"[0-9a-f]{64}", preferred_hash):
        cand = exp_dir / preferred_hash / "policy.json"
        if cand.is_file():
            return cand, preferred_hash
    if not exp_dir.is_dir():
        return None, ""
    best: Optional[Tuple[float, Path, str]] = None
    try:
        for child in exp_dir.iterdir():
            if not child.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", child.name):
                continue
            pol = child / "policy.json"
            if not pol.is_file():
                continue
            mtime = pol.stat().st_mtime
            if best is None or mtime > best[0]:
                best = (mtime, pol, child.name)
    except OSError:
        return None, ""
    return (best[1], best[2]) if best is not None else (None, "")


def summarize_route_progress(
    training_root: Path | str,
    status_path: Path | str | None = None,
    *,
    recent_window: int = 20,
    min_eval_samples: int = 20,
) -> Dict[str, Any]:
    """Read isolated route PPO logs, policy integrity, and best route progress."""
    root = Path(training_root)
    exp_dir = root / "ppo_route_experiment"
    rows = _read_jsonl_dicts(exp_dir / "session.jsonl")
    total_learns = len(rows)

    recent = rows[-max(1, int(recent_window)):] if rows else []
    positive_count = 0
    penalty_count = 0
    prob_deltas: List[float] = []
    for row in recent:
        rew = row.get("reward_sum", row.get("reward"))
        if _is_finite_number(rew):
            if float(rew) > 0.0:
                positive_count += 1
            elif float(rew) < 0.0:
                penalty_count += 1
        before = row.get("before")
        after = row.get("after")
        if _is_finite_number(before) and _is_finite_number(after):
            prob_deltas.append(float(after) - float(before))

    recent_n = len(recent)
    positive_ratio = (positive_count / recent_n) if recent_n else 0.0
    penalty_ratio = (penalty_count / recent_n) if recent_n else 0.0
    avg_prob_delta = (sum(prob_deltas) / len(prob_deltas)) if prob_deltas else 0.0

    last_row = rows[-1] if rows else {}
    latest_hash = str(last_row.get("model_hash") or "")
    latest_policy_id = str(last_row.get("policy_id") or "")

    pol_path, pol_hash = _find_latest_route_policy(exp_dir, preferred_hash=latest_hash)
    policy_exists = pol_path is not None and pol_path.is_file()
    policy_valid = False
    if policy_exists and pol_path is not None and pol_hash:
        try:
            loaded = load_route_policy(pol_path, pol_hash)
            policy_valid = True
            if not latest_policy_id:
                latest_policy_id = loaded.policy_id
        except Exception:
            policy_valid = False

    stat_file = Path(status_path) if status_path is not None else (root / "vision_session_status.json")
    route_snap: Dict[str, Any] = {}
    if stat_file.is_file():
        try:
            raw_stat = json.loads(stat_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw_stat, dict) and isinstance(raw_stat.get("route"), dict):
                route_snap = raw_stat["route"]
        except (OSError, ValueError):
            route_snap = {}

    best_cost_val = route_snap.get("best_cost")
    best_cost = float(best_cost_val) if _is_finite_number(best_cost_val) else None
    arrivals_val = route_snap.get("arrivals")
    arrivals = int(arrivals_val) if isinstance(arrivals_val, int) and not isinstance(arrivals_val, bool) else 0
    decisions_val = route_snap.get("decisions")
    decisions = int(decisions_val) if isinstance(decisions_val, int) and not isinstance(decisions_val, bool) else 0
    if not latest_policy_id and isinstance(route_snap.get("last_policy_id"), str):
        latest_policy_id = route_snap["last_policy_id"]

    promotion_status = "표본 부족 대기"
    reject_reasons: List[str] = []
    eval_file = exp_dir / "candidate_eval.json"
    if eval_file.is_file():
        try:
            eval_data = json.loads(eval_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(eval_data, dict):
                if eval_data.get("promoted") is True:
                    promotion_status = "통과"
                elif eval_data.get("promoted") is False:
                    promotion_status = "거부"
                    raw_reasons = eval_data.get("reject_reasons")
                    if isinstance(raw_reasons, list):
                        reject_reasons = [str(r) for r in raw_reasons]
        except (OSError, ValueError):
            pass
    elif total_learns >= int(min_eval_samples):
        promotion_status = "평가 대기"

    has_data = bool(total_learns > 0 or policy_exists or decisions > 0 or best_cost is not None)
    return {
        "has_data": has_data,
        "total_learns": total_learns,
        "recent_count": recent_n,
        "positive_ratio": positive_ratio,
        "penalty_ratio": penalty_ratio,
        "avg_prob_delta": avg_prob_delta,
        "latest_policy_id": latest_policy_id,
        "policy_exists": policy_exists,
        "policy_valid": policy_valid,
        "best_cost": best_cost,
        "arrivals": arrivals,
        "decisions": decisions,
        "promotion_status": promotion_status,
        "reject_reasons": reject_reasons,
    }


def _summarize_experiment_rows(rows: List[Dict[str, Any]], terminal_steps: frozenset[str]) -> Dict[str, Any]:
    completed = 0
    total_score = 0.0
    blocked = 0
    earned_exalted_equiv = 0.0
    for row in rows:
        step = str(row.get("step") or row.get("kind") or "")
        if row.get("completed") is True or row.get("status") == "completed" or step in terminal_steps:
            completed += 1
        rew = row.get("reward", row.get("score", row.get("reward_sum")))
        if _is_finite_number(rew):
            total_score += float(rew)
        eq = row.get("exalted_equiv")
        if _is_finite_number(eq) and float(eq) > 0.0:
            earned_exalted_equiv += float(eq)
        is_blocked = (
            row.get("unsafe_blocked") is True
            or row.get("blocked") is True
            or step == "unsafe_blocked"
        )
        if is_blocked:
            blocked += 1
    return {
        "entries": len(rows),
        "completed_cycles": completed,
        "total_score": round(total_score, 4),
        "blocked_count": blocked,
        "earned_exalted_equiv": round(earned_exalted_equiv, 4),
    }


def summarize_town_automation_progress(training_root: Path | str) -> Dict[str, Any]:
    """Read isolated atlas mapping and trade upgrade experiment logs."""
    root = Path(training_root)
    tracks = {
        "atlas": _summarize_experiment_rows(
            _read_jsonl_dicts(root / "atlas_mapping_experiment" / "session.jsonl"),
            frozenset({"cycle_complete", "map_activated", "map_opened", "atlas_cycle_done"}),
        ),
        "trade": _summarize_experiment_rows(
            _read_jsonl_dicts(root / "trade_upgrade_experiment" / "session.jsonl"),
            frozenset({"cycle_complete", "upgraded_bow_equipped"}),
        ),
    }
    entries = sum(t["entries"] for t in tracks.values())
    completed_cycles = sum(t["completed_cycles"] for t in tracks.values())
    total_score = round(sum(t["total_score"] for t in tracks.values()), 4)
    blocked_count = sum(t["blocked_count"] for t in tracks.values())
    earned_exalted_equiv = round(sum(t["earned_exalted_equiv"] for t in tracks.values()), 4)
    return {
        "has_data": entries > 0,
        "entries": entries,
        "completed_cycles": completed_cycles,
        "total_score": total_score,
        "blocked_count": blocked_count,
        "earned_exalted_equiv": earned_exalted_equiv,
        "tracks": tracks,
    }


def format_route_summary_lines(
    training_root: Path | str,
    status_path: Path | str | None = None,
) -> List[str]:
    """Format human-readable Korean summary lines for LearningPage.exam_summary."""
    lines: List[str] = []
    route = summarize_route_progress(training_root, status_path=status_path)
    if route["has_data"]:
        pos_pct = round(route["positive_ratio"] * 100.0)
        pen_pct = round(route["penalty_ratio"] * 100.0)
        cost_txt = f"{route['best_cost']:.2f}" if route["best_cost"] is not None else "—"
        segments = [
            f"길찾기 학습 {route['total_learns']}회",
            f"+보상 {pos_pct}% / 감점 {pen_pct}%",
            f"확률 {route['avg_prob_delta']:+.4f}",
            f"최고비용 {cost_txt}",
        ]
        if route["arrivals"] > 0:
            segments.append(f"도착 {route['arrivals']}회")
        if route["policy_exists"]:
            segments.append("정책 정상" if route["policy_valid"] else "정책 오류")
        segments.append(f"승격 {route['promotion_status']}")
        lines.append(" · ".join(segments))

    town = summarize_town_automation_progress(training_root)
    if town["has_data"]:
        town_parts = [
            f"마을 자동화 완료 {town['completed_cycles']}회",
            f"점수 {town['total_score']:+.2f}",
        ]
        if town["earned_exalted_equiv"] > 0.0:
            town_parts.append(f"수익 {town['earned_exalted_equiv']:.2f}엑잘")
        town_parts.append(f"안전차단 {town['blocked_count']}회")
        lines.append(" · ".join(town_parts))
    return lines

