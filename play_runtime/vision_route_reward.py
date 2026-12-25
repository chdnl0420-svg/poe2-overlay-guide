"""Verified route progress, arrival, and anti-loop reward scorer (§6B)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .vision_route_map import RouteMapObservation

_PROGRESS_SCALE = 0.1
_ARRIVAL_BONUS = 1.0
_LOOP_PENALTY = -0.05
_ARRIVAL_CONFIRM_FRAMES = 2
_MIN_CONFIDENCE = 0.35

_PROTECTED_CONTEXT_KEYS = (
    "dodge",
    "escape_shot",
    "walk_evade",
    "hazard_exit",
    "combat_move",
    "skill_aim",
    "dead_end_backtrack",
    "wall_detour",
    "item_pickup",
    "scene_transition",
)


@dataclass(frozen=True)
class RouteRewardEvent:
    reward: float
    progress_delta: float
    arrived_bonus: float
    loop_penalty: float
    confirmed: bool
    reason: str
    protected_reason: str = ""
    stationary_steps: int = 0


class VisionRouteRewardScorer:
    """Computes strictly verified progress, arrival, and bounded loop penalties."""

    def __init__(
        self,
        *,
        progress_scale: float = _PROGRESS_SCALE,
        arrival_bonus: float = _ARRIVAL_BONUS,
        loop_penalty: float = _LOOP_PENALTY,
        arrival_confirm_frames: int = _ARRIVAL_CONFIRM_FRAMES,
    ):
        self._progress_scale = float(progress_scale)
        self._arrival_bonus = float(arrival_bonus)
        self._loop_penalty = -abs(float(loop_penalty))
        self._arrival_confirm_frames = max(2, int(arrival_confirm_frames))
        self._best_cost: dict[str, float] = {}
        self._awarded_goals: set[str] = set()
        self._awarded_positions: set[tuple[str, tuple[int, int]]] = set()
        self._arrival_streak: dict[str, int] = {}
        self._recent_positions: deque[tuple[int, int]] = deque(maxlen=6)
        self._stationary_steps: int = 0

    def reset(self, goal_id: str = "") -> None:
        if goal_id:
            self._arrival_streak.pop(goal_id, None)
            self._recent_positions.clear()
            self._stationary_steps = 0
            return
        self._best_cost.clear()
        self._awarded_goals.clear()
        self._awarded_positions.clear()
        self._arrival_streak.clear()
        self._recent_positions.clear()
        self._stationary_steps = 0

    @staticmethod
    def _protected_reason(
        curr_obs: RouteMapObservation,
        action: str,
        context: dict | None,
    ) -> str:
        if curr_obs.detour:
            return "detour"
        if curr_obs.confidence < _MIN_CONFIDENCE:
            return "low_confidence"
        if action in ("dodge", "escape_shot", "mouse_right", "mouse_left"):
            return action
        if isinstance(context, dict):
            for key in _PROTECTED_CONTEXT_KEYS:
                if context.get(key):
                    return key
        return ""

    def score(
        self,
        prev_obs: RouteMapObservation | None,
        curr_obs: RouteMapObservation | None,
        *,
        acked: bool,
        action: str = "",
        context: dict | None = None,
    ) -> RouteRewardEvent:
        if curr_obs is None:
            self._recent_positions.clear()
            return RouteRewardEvent(0.0, 0.0, 0.0, 0.0, False, "missing_obs", "", self._stationary_steps)

        if not curr_obs.aligned or curr_obs.pause_reason:
            # Update baseline cost on pause so missed progress is NOT lumped into the next step
            if curr_obs.goal_id and curr_obs.cost is not None:
                prev_best = self._best_cost.get(curr_obs.goal_id)
                if prev_best is None or curr_obs.cost < prev_best:
                    self._best_cost[curr_obs.goal_id] = curr_obs.cost
            self._arrival_streak[curr_obs.goal_id] = 0
            self._recent_positions.clear()
            return RouteRewardEvent(
                0.0,
                0.0,
                0.0,
                0.0,
                False,
                curr_obs.pause_reason or "unaligned",
                "unaligned",
                self._stationary_steps,
            )

        if not acked:
            if curr_obs.goal_id and curr_obs.cost is not None and curr_obs.goal_id not in self._best_cost:
                self._best_cost[curr_obs.goal_id] = curr_obs.cost
            return RouteRewardEvent(0.0, 0.0, 0.0, 0.0, False, "unacked", "", self._stationary_steps)

        gid = curr_obs.goal_id
        if not gid or curr_obs.position is None or curr_obs.cost is None:
            return RouteRewardEvent(0.0, 0.0, 0.0, 0.0, False, "incomplete_obs", "", self._stationary_steps)

        # Initialize best_cost from prev_obs if same goal and not yet tracked
        if gid not in self._best_cost:
            if prev_obs is not None and prev_obs.goal_id == gid and prev_obs.cost is not None:
                self._best_cost[gid] = float(prev_obs.cost)
            else:
                self._best_cost[gid] = float(curr_obs.cost)

        same_goal = prev_obs is not None and prev_obs.goal_id == gid
        moved = bool(prev_obs is not None and prev_obs.position is not None and curr_obs.position != prev_obs.position)

        if not moved and prev_obs is not None and prev_obs.position == curr_obs.position:
            self._stationary_steps += 1
        elif moved:
            self._stationary_steps = 0

        # 1. Verified new progress (only when cost strictly beats historical best for this goal_id)
        progress_delta = 0.0
        best = self._best_cost[gid]
        if same_goal and moved and curr_obs.cost < best:
            progress_delta = float(best - curr_obs.cost)
            self._best_cost[gid] = float(curr_obs.cost)

        # 2. Confirmed arrival (consecutive aligned frames, once per goal_id & physical position)
        arrived_bonus = 0.0
        if curr_obs.arrived and curr_obs.cost <= 1.5:
            streak = self._arrival_streak.get(gid, 0) + 1
            self._arrival_streak[gid] = streak
            pos_key = (curr_obs.zone_id, curr_obs.position)
            if (
                streak >= self._arrival_confirm_frames
                and gid not in self._awarded_goals
                and pos_key not in self._awarded_positions
            ):
                arrived_bonus = self._arrival_bonus
                self._awarded_goals.add(gid)
                self._awarded_positions.add(pos_key)
        else:
            self._arrival_streak[gid] = 0

        # 3. Meaningless A->B->A->B loop penalty (only with 0 progress, 0 new exploration, and not protected)
        loop_penalty = 0.0
        protected = self._protected_reason(curr_obs, action, context)
        if same_goal and moved:
            if not self._recent_positions and prev_obs is not None and prev_obs.position is not None:
                self._recent_positions.append(prev_obs.position)
            self._recent_positions.append(curr_obs.position)
            if (
                len(self._recent_positions) >= 4
                and progress_delta == 0.0
                and curr_obs.frontier_new_cells == 0
                and arrived_bonus == 0.0
                and not protected
            ):
                p0, p1, p2, p3 = list(self._recent_positions)[-4:]
                if p0 == p2 and p1 == p3 and p0 != p1:
                    loop_penalty = self._loop_penalty
        elif not same_goal:
            self._recent_positions.clear()
            if curr_obs.position is not None:
                self._recent_positions.append(curr_obs.position)

        total_reward = progress_delta * self._progress_scale + arrived_bonus + loop_penalty
        confirmed = bool(progress_delta > 0.0 or arrived_bonus > 0.0 or loop_penalty < 0.0)
        if arrived_bonus > 0.0:
            reason = "arrived"
        elif progress_delta > 0.0:
            reason = "progress"
        elif loop_penalty < 0.0:
            reason = "loop_penalty"
        elif protected:
            reason = "protected"
        else:
            reason = "no_progress"

        return RouteRewardEvent(
            reward=float(total_reward),
            progress_delta=float(progress_delta),
            arrived_bonus=float(arrived_bonus),
            loop_penalty=float(loop_penalty),
            confirmed=confirmed,
            reason=reason,
            protected_reason=protected,
            stationary_steps=self._stationary_steps,
        )
