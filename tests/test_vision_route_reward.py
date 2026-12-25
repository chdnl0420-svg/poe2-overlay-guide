from play_runtime.vision_route_map import RouteMapObservation
from play_runtime.vision_route_reward import RouteRewardEvent, VisionRouteRewardScorer


def _obs(
    *,
    goal_id: str = "g1",
    position: tuple[int, int] | None = (0, 0),
    goal: tuple[int, int] | None = (12, 0),
    cost: float | None = 12.0,
    directions: tuple[str, ...] = ("move_right",),
    arrived: bool = False,
    blocked: bool = False,
    detour: bool = False,
    confidence: float = 0.9,
    aligned: bool = True,
    pause_reason: str = "",
    zone_id: str = "map_a",
    frontier_new_cells: int = 0,
    timestamp_ms: float = 1000.0,
) -> RouteMapObservation:
    return RouteMapObservation(
        goal_id=goal_id,
        position=position,
        goal=goal,
        cost=cost,
        directions=directions,
        arrived=arrived,
        blocked=blocked,
        detour=detour,
        confidence=confidence,
        aligned=aligned,
        pause_reason=pause_reason,
        zone_id=zone_id,
        frontier_new_cells=frontier_new_cells,
        timestamp_ms=timestamp_ms,
    )


def test_progress_only_counts_new_best_cost_reduction():
    """§6B example: cost 12 -> 9 -> 11 -> 9 -> 7 yields progress deltas 3, 0, 0, 2."""
    scorer = VisionRouteRewardScorer()
    seq = [
        _obs(position=(0, 0), cost=12.0, timestamp_ms=1000.0),
        _obs(position=(3, 0), cost=9.0, timestamp_ms=1150.0),
        _obs(position=(1, 0), cost=11.0, timestamp_ms=1300.0),
        _obs(position=(3, 0), cost=9.0, timestamp_ms=1450.0),
        _obs(position=(5, 0), cost=7.0, timestamp_ms=1600.0),
    ]
    deltas = []
    for prev, curr in zip(seq, seq[1:]):
        ev = scorer.score(prev, curr, acked=True, action="move_right")
        assert isinstance(ev, RouteRewardEvent)
        deltas.append(ev.progress_delta)
    assert deltas == [3.0, 0.0, 0.0, 2.0]


def test_unacked_or_paused_gives_zero_and_does_not_lump_progress():
    scorer = VisionRouteRewardScorer()
    o0 = _obs(position=(0, 0), cost=12.0, timestamp_ms=1000.0)
    o1_unacked = _obs(position=(4, 0), cost=8.0, timestamp_ms=1150.0)
    ev1 = scorer.score(o0, o1_unacked, acked=False, action="move_right")
    assert ev1.reward == 0.0
    assert ev1.progress_delta == 0.0

    # Capture gap paused observation
    o2_gap = _obs(position=(6, 0), cost=6.0, aligned=False, pause_reason="capture_gap", timestamp_ms=2500.0)
    ev2 = scorer.score(o1_unacked, o2_gap, acked=True, action="move_right")
    assert ev2.reward == 0.0
    assert ev2.progress_delta == 0.0

    # Next aligned observation at cost 5 must NOT lump the missed 12->6 gap; only 6->5 = 1
    o3 = _obs(position=(7, 0), cost=5.0, aligned=True, timestamp_ms=2650.0)
    ev3 = scorer.score(o2_gap, o3, acked=True, action="move_right")
    assert ev3.progress_delta <= 1.0


def test_arrival_requires_consecutive_confirmation_and_no_re_award_at_same_position():
    scorer = VisionRouteRewardScorer()
    o0 = _obs(goal_id="g1", position=(11, 0), goal=(12, 0), cost=1.0, arrived=False, timestamp_ms=1000.0)
    o1 = _obs(goal_id="g1", position=(12, 0), goal=(12, 0), cost=0.0, arrived=True, timestamp_ms=1150.0)
    o2 = _obs(goal_id="g1", position=(12, 0), goal=(12, 0), cost=0.0, arrived=True, timestamp_ms=1300.0)
    o3 = _obs(goal_id="g1", position=(12, 0), goal=(12, 0), cost=0.0, arrived=True, timestamp_ms=1450.0)

    ev1 = scorer.score(o0, o1, acked=True, action="move_right")
    assert ev1.arrived_bonus == 0.0  # First frame only -> waiting for consecutive confirmation

    ev2 = scorer.score(o1, o2, acked=True, action="move_right")
    assert ev2.arrived_bonus > 0.0
    assert ev2.confirmed is True

    # Already awarded for g1 -> 0
    ev3 = scorer.score(o2, o3, acked=True, action="move_right")
    assert ev3.arrived_bonus == 0.0

    # New goal_id at the exact same physical position must NOT re-award arrival bonus
    o4 = _obs(goal_id="g2", position=(12, 0), goal=(12, 0), cost=0.0, arrived=True, timestamp_ms=1600.0)
    o5 = _obs(goal_id="g2", position=(12, 0), goal=(12, 0), cost=0.0, arrived=True, timestamp_ms=1750.0)
    scorer.score(o3, o4, acked=True, action="move_right")
    ev5 = scorer.score(o4, o5, acked=True, action="move_right")
    assert ev5.arrived_bonus == 0.0


def test_meaningless_loop_penalty_and_protected_exceptions():
    scorer = VisionRouteRewardScorer()
    # A -> B -> A -> B with 0 progress and 0 frontier_new_cells
    a0 = _obs(position=(2, 0), cost=10.0, timestamp_ms=1000.0)
    b1 = _obs(position=(3, 0), cost=10.0, timestamp_ms=1150.0)
    a2 = _obs(position=(2, 0), cost=10.0, timestamp_ms=1300.0)
    b3 = _obs(position=(3, 0), cost=10.0, timestamp_ms=1450.0)

    ev1 = scorer.score(a0, b1, acked=True, action="move_right")
    ev2 = scorer.score(b1, a2, acked=True, action="move_left")  # Single turnaround -> protected
    assert ev2.loop_penalty == 0.0

    ev3 = scorer.score(a2, b3, acked=True, action="move_right")  # A->B->A->B repeated -> bounded penalty
    assert ev3.loop_penalty < 0.0
    assert ev3.reward < 0.0

    # Protected cases must receive 0 loop penalty even on A->B->A->B
    for protected_ctx in (
        {"dodge": True},
        {"escape_shot": True},
        {"combat_move": True},
        {"hazard_exit": True},
        {"wall_detour": True},
        {"item_pickup": True},
    ):
        s2 = VisionRouteRewardScorer()
        s2.score(a0, b1, acked=True, action="move_right", context=protected_ctx)
        s2.score(b1, a2, acked=True, action="move_left", context=protected_ctx)
        ev_p = s2.score(a2, b3, acked=True, action="move_right", context=protected_ctx)
        assert ev_p.loop_penalty == 0.0
        assert ev_p.protected_reason != ""


def test_stationary_steps_tracked_separately():
    scorer = VisionRouteRewardScorer()
    o0 = _obs(position=(2, 0), cost=10.0, timestamp_ms=1000.0)
    o1 = _obs(position=(2, 0), cost=10.0, timestamp_ms=1150.0)
    o2 = _obs(position=(2, 0), cost=10.0, timestamp_ms=1300.0)
    ev1 = scorer.score(o0, o1, acked=True, action="idle")
    ev2 = scorer.score(o1, o2, acked=True, action="idle")
    assert ev1.stationary_steps == 1
    assert ev2.stationary_steps == 2
    assert ev2.loop_penalty == 0.0
