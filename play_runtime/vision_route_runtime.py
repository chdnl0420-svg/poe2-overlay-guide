"""Route PPO runtime controller: map observation -> route_act -> ACK -> reward -> route_learn."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from threading import Lock
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from .vision_route_policy import ROUTE_ACTION_DIM, ROUTE_OBS_DIM


class RouteMapObservationLike(Protocol):
    goal_id: str
    position: Optional[Tuple[float, float]]
    goal: Optional[Tuple[float, float]]
    cost: float
    directions: Sequence[Any]
    arrived: bool
    blocked: bool
    detour: bool
    confidence: float
    aligned: bool
    pause_reason: Optional[str]
    zone_id: str
    frontier_new_cells: int
    timestamp_ms: int


class RouteRewardEventLike(Protocol):
    reward: float
    progress_delta: float
    arrived_bonus: float
    loop_penalty: float
    confirmed: bool
    reason: str
    protected_reason: Optional[str]
    stationary_steps: int


@dataclass(frozen=True)
class RouteDecision:
    active: bool
    action: Optional[int] = None
    direction: Any = None
    policy_id: Optional[str] = None
    old_logprob: Optional[float] = None
    probabilities: Optional[List[float]] = None
    learnable: bool = False
    blocked_reason: Optional[str] = None


@dataclass
class _PendingRouteStep:
    goal_id: str
    obs: List[float]
    mask: List[bool]
    action: int
    direction_str: str
    old_logprob: float
    policy_id: str
    learnable: bool
    prev_map_obs: Any
    acked: bool = False


def build_route_observation(map_obs: Any) -> Tuple[List[float], List[bool]]:
    """Convert a RouteMapObservation (duck-typed) into a 12-dim feature vector and 8-dim mask."""
    pos = getattr(map_obs, "position", None) or (0.0, 0.0)
    goal = getattr(map_obs, "goal", None) or (0.0, 0.0)
    dx = float(goal[0]) - float(pos[0])
    dy = float(goal[1]) - float(pos[1])
    dist = math.hypot(dx, dy)
    norm_dx = max(-1.0, min(1.0, dx / max(dist, 1.0)))
    norm_dy = max(-1.0, min(1.0, dy / max(dist, 1.0)))
    cost = float(getattr(map_obs, "cost", 0.0) or 0.0)
    confidence = max(0.0, min(1.0, float(getattr(map_obs, "confidence", 0.0) or 0.0)))
    aligned = 1.0 if getattr(map_obs, "aligned", False) else 0.0
    blocked = 1.0 if getattr(map_obs, "blocked", False) else 0.0
    detour = 1.0 if getattr(map_obs, "detour", False) else 0.0
    arrived = 1.0 if getattr(map_obs, "arrived", False) else 0.0
    frontier = min(1.0, max(0.0, float(getattr(map_obs, "frontier_new_cells", 0) or 0) / 20.0))

    directions = list(getattr(map_obs, "directions", ()) or ())
    usable = directions[:ROUTE_ACTION_DIM]
    mask = [i < len(usable) for i in range(ROUTE_ACTION_DIM)]
    legal_ratio = sum(1 for m in mask if m) / float(ROUTE_ACTION_DIM)

    obs = [
        norm_dx,
        norm_dy,
        min(1.0, dist / 200.0),
        min(1.0, max(0.0, cost / 200.0)),
        confidence,
        aligned,
        blocked,
        detour,
        arrived,
        frontier,
        legal_ratio,
        1.0,
    ]
    assert len(obs) == ROUTE_OBS_DIM
    return obs, mask


class RouteRuntime:
    """Coordinates route_act and route_learn while enforcing combat/safety priority and ACK gating."""

    def __init__(self, ppo_client: Any, reward_scorer: Any = None) -> None:
        self.ppo_client = ppo_client
        self.reward_scorer = reward_scorer
        self._pending: Optional[_PendingRouteStep] = None
        self._lock = Lock()
        self._decisions = 0
        self._acks = 0
        self._learns = 0
        self._arrivals = 0
        self._last_goal_id: Optional[str] = None
        self._last_cost: Optional[float] = None
        self._best_cost: Optional[float] = None
        self._last_reward: Optional[float] = None
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None
        self._last_policy_id: Optional[str] = None
        self._last_blocked_reason: Optional[str] = None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "acks": self._acks,
                "learns": self._learns,
                "arrivals": self._arrivals,
                "last_goal_id": self._last_goal_id,
                "last_cost": self._last_cost,
                "best_cost": self._best_cost,
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "last_policy_id": self._last_policy_id,
                "last_blocked_reason": self._last_blocked_reason,
            }

    def _record_map_cost(self, map_obs: Any) -> None:
        gid = str(getattr(map_obs, "goal_id", "") or "") or None
        raw_cost = getattr(map_obs, "cost", None)
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)) else None
        with self._lock:
            if gid != self._last_goal_id:
                self._last_goal_id = gid
                self._best_cost = cost
            elif cost is not None:
                if self._best_cost is None or cost < self._best_cost:
                    self._best_cost = cost
            self._last_cost = cost

    def _set_blocked(self, reason: str) -> None:
        with self._lock:
            self._last_blocked_reason = reason

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def clear_pending(self) -> None:
        self._pending = None

    def decide(
        self,
        map_obs: Any,
        *,
        combat_active: bool = False,
        evade_active: bool = False,
        panel_open: bool = False,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
    ) -> RouteDecision:
        # Safety & combat priority ALWAYS override route policy.
        if esc_pressed:
            self.clear_pending()
            self._set_blocked("esc_pressed")
            return RouteDecision(active=False, blocked_reason="esc_pressed")
        if not foreground_ok:
            self.clear_pending()
            self._set_blocked("foreground_lost")
            return RouteDecision(active=False, blocked_reason="foreground_lost")
        if panel_open:
            self.clear_pending()
            self._set_blocked("panel_open")
            return RouteDecision(active=False, blocked_reason="panel_open")
        if evade_active:
            self.clear_pending()
            self._set_blocked("evade_active")
            return RouteDecision(active=False, blocked_reason="evade_active")
        if combat_active:
            self.clear_pending()
            self._set_blocked("combat_active")
            return RouteDecision(active=False, blocked_reason="combat_active")

        self._record_map_cost(map_obs)
        pause_reason = getattr(map_obs, "pause_reason", None)
        if pause_reason:
            self._set_blocked(f"map_paused:{pause_reason}")
            return RouteDecision(active=False, blocked_reason=f"map_paused:{pause_reason}")
        if getattr(map_obs, "arrived", False):
            self._set_blocked("already_arrived")
            return RouteDecision(active=False, blocked_reason="already_arrived")

        directions = list(getattr(map_obs, "directions", ()) or ())
        if not directions:
            self._set_blocked("no_safe_directions")
            return RouteDecision(active=False, blocked_reason="no_safe_directions")

        obs, mask = build_route_observation(map_obs)
        res = self.ppo_client.ppo({"op": "route_act", "obs": obs, "mask": mask})
        if not isinstance(res, dict) or res.get("ok") is not True:
            self._set_blocked("worker_error")
            return RouteDecision(active=False, blocked_reason="worker_error")

        action = int(res["action"])
        if not (0 <= action < len(directions)):
            self._set_blocked("illegal_action")
            return RouteDecision(active=False, blocked_reason="illegal_action")

        learnable = bool(res.get("learnable", sum(1 for m in mask if m) >= 2))
        self._pending = _PendingRouteStep(
            goal_id=str(getattr(map_obs, "goal_id", "")),
            obs=obs,
            mask=mask,
            action=action,
            direction_str=str(directions[action]),
            old_logprob=float(res["old_logprob"]),
            policy_id=str(res["policy_id"]),
            learnable=learnable,
            prev_map_obs=map_obs,
            acked=False,
        )
        with self._lock:
            self._decisions += 1
            self._last_policy_id = str(res["policy_id"])
            self._last_blocked_reason = None
        return RouteDecision(
            active=True,
            action=action,
            direction=directions[action],
            policy_id=str(res["policy_id"]),
            old_logprob=float(res["old_logprob"]),
            probabilities=list(res.get("probabilities") or []),
            learnable=learnable,
        )

    def confirm_action_ack(self, ack_ok: bool) -> bool:
        if self._pending is None:
            return False
        if not ack_ok:
            self._pending = None
            return False
        self._pending.acked = True
        with self._lock:
            self._acks += 1
        return True

    def observe_and_learn(
        self,
        next_map_obs: Any,
        reward_event: Any = None,
    ) -> Optional[Dict[str, Any]]:
        self._record_map_cost(next_map_obs)
        step = self._pending
        if step is None:
            return None
        self._pending = None

        # Must be ACKed, learnable (>=2 legal candidates), and same goal_id
        if not step.acked or not step.learnable:
            return None
        if str(getattr(next_map_obs, "goal_id", "")) != step.goal_id:
            return None

        event = reward_event
        if event is None and self.reward_scorer is not None:
            score_fn = getattr(self.reward_scorer, "score", None)
            if callable(score_fn):
                params = inspect.signature(score_fn).parameters
                if "acked" in params:
                    kwargs: Dict[str, Any] = {"acked": step.acked}
                    if "action" in params:
                        kwargs["action"] = step.direction_str
                    event = score_fn(step.prev_map_obs, next_map_obs, **kwargs)
                else:
                    event = score_fn(step.prev_map_obs, next_map_obs)
        if event is None:
            return None
        if not getattr(event, "confirmed", False):
            return None
        if getattr(event, "protected_reason", None):
            return None
        arrived_hit = bool(
            getattr(next_map_obs, "arrived", False)
            or float(getattr(event, "arrived_bonus", 0.0) or 0.0) > 0.0
        )
        if arrived_hit:
            with self._lock:
                self._arrivals += 1
        reward_val = float(getattr(event, "reward", 0.0) or 0.0)
        with self._lock:
            self._last_reward = reward_val
        if reward_val == 0.0:
            return None

        next_obs, _ = build_route_observation(next_map_obs)
        payload = {
            "op": "route_learn",
            "decisions": [
                {
                    "obs": step.obs,
                    "mask": step.mask,
                    "next_obs": next_obs,
                    "action": step.action,
                    "old_logprob": step.old_logprob,
                    "policy_id": step.policy_id,
                }
            ],
            "rewards": [{"reward": reward_val}],
        }
        res = self.ppo_client.ppo(payload)
        if isinstance(res, dict) and res.get("ok") is True:
            with self._lock:
                self._learns += 1
                self._last_before_prob = float(res["before"]) if "before" in res else None
                self._last_after_prob = float(res["after"]) if "after" in res else None
                if res.get("policy_id"):
                    self._last_policy_id = str(res["policy_id"])
        return res
