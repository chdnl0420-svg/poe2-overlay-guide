from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from play_runtime.vision_bridge import _ppo_payload, _ppo_result
from play_runtime.vision_route_policy import RoutePolicyWorker, load_route_policy
from play_runtime.vision_route_runtime import RouteRuntime

MODEL_HASH = "b" * 64


@dataclass
class FakeMapObs:
    goal_id: str = "goal_1"
    position: Optional[Tuple[float, float]] = (10.0, 10.0)
    goal: Optional[Tuple[float, float]] = (50.0, 10.0)
    cost: float = 40.0
    directions: Sequence[Any] = ("E", "NE", "SE")
    arrived: bool = False
    blocked: bool = False
    detour: bool = False
    confidence: float = 0.9
    aligned: bool = True
    pause_reason: Optional[str] = None
    zone_id: str = "zone_a"
    frontier_new_cells: int = 4
    timestamp_ms: int = 1000


@dataclass
class FakeRewardEvent:
    reward: float = 1.0
    progress_delta: float = 12.0
    arrived_bonus: float = 0.0
    loop_penalty: float = 0.0
    confirmed: bool = True
    reason: str = "progress"
    protected_reason: Optional[str] = None
    stationary_steps: int = 0


class LocalRpcAdapter:
    """Validates wire payload/result through vision_bridge._ppo_payload/_ppo_result and routes to RoutePolicyWorker."""

    def __init__(self, root):
        self.worker = RoutePolicyWorker(root, MODEL_HASH)

    def ppo(self, request):
        _ppo_payload(request)
        raw = self.worker.request(request)
        return _ppo_result(request, raw)


def test_safety_and_combat_always_override_route_runtime(tmp_path):
    rt = RouteRuntime(LocalRpcAdapter(tmp_path))
    obs = FakeMapObs()

    for kwargs, expected in (
        ({"combat_active": True}, "combat_active"),
        ({"evade_active": True}, "evade_active"),
        ({"panel_open": True}, "panel_open"),
        ({"esc_pressed": True}, "esc_pressed"),
        ({"foreground_ok": False}, "foreground_lost"),
    ):
        dec = rt.decide(obs, **kwargs)
        assert dec.active is False
        assert dec.blocked_reason == expected
        assert rt.has_pending is False


def test_synthetic_e2e_ack_reward_prob_change_and_reload(tmp_path):
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc)

    obs1 = FakeMapObs(goal_id="g1", position=(10.0, 10.0), cost=40.0)
    dec = rt.decide(obs1)
    assert dec.active is True
    assert dec.learnable is True
    assert dec.direction in obs1.directions

    # Un-ACKed decision must NOT learn
    obs2 = FakeMapObs(goal_id="g1", position=(22.0, 10.0), cost=28.0)
    assert rt.observe_and_learn(obs2, FakeRewardEvent(reward=1.2)) is None

    # Now run a full ACKed cycle
    dec2 = rt.decide(obs1)
    assert dec2.active is True
    assert rt.confirm_action_ack(True) is True
    learn = rt.observe_and_learn(obs2, FakeRewardEvent(reward=1.2))
    assert learn is not None
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]
    assert learn["policy_id"] != dec2.policy_id

    # Verify policy.json was saved and reloads cleanly
    policy_path = tmp_path / "ppo_route_experiment" / MODEL_HASH / "policy.json"
    assert policy_path.is_file()
    reloaded = load_route_policy(policy_path, MODEL_HASH)
    assert reloaded.policy_id == learn["policy_id"]


def test_empty_prediction_autonomous_move_ack_reward_learn(tmp_path):
    """When base model predicts empty keys (stopped), RouteRuntime initiates autonomous move -> ACK -> learn."""
    from play_runtime.vision_route_map import RouteMapObservation
    from play_runtime.vision_route_reward import VisionRouteRewardScorer

    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc, reward_scorer=VisionRouteRewardScorer())

    # Base model predicted no keys (eff_keys == []), but map is aligned with 2+ legal directions
    eff_keys = []
    obs1 = RouteMapObservation(
        goal_id="auto_move_goal",
        position=(0, 0),
        goal=(12, 0),
        cost=12.0,
        directions=("move_right", "move_right+move_up"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=1.0,
        aligned=True,
        pause_reason="",
        zone_id="field_1",
        frontier_new_cells=6,
        timestamp_ms=1000.0,
    )
    obs2 = RouteMapObservation(
        goal_id="auto_move_goal",
        position=(4, 0),
        goal=(12, 0),
        cost=8.0,
        directions=("move_right", "move_right+move_up"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=1.0,
        aligned=True,
        pause_reason="",
        zone_id="field_1",
        frontier_new_cells=5,
        timestamp_ms=1300.0,
    )

    assert not eff_keys
    dec = rt.decide(obs1, combat_active=False, evade_active=False, panel_open=False, esc_pressed=False, foreground_ok=True)
    assert dec.active is True
    assert dec.learnable is True
    assert dec.direction in obs1.directions
    assert rt.confirm_action_ack(True) is True

    learn = rt.observe_and_learn(obs2)
    assert learn is not None
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]


def test_route_runtime_snapshot_tracks_decisions_acks_learns_cost_and_arrivals(tmp_path):
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc)

    obs1 = FakeMapObs(goal_id="g_snap", cost=25.0)
    obs2 = FakeMapObs(goal_id="g_snap", cost=10.0, arrived=True)

    # Blocked decision records last_blocked_reason
    rt.decide(obs1, combat_active=True)
    assert rt.snapshot()["last_blocked_reason"] == "combat_active"

    # Active decision -> ACK -> arrival + learn
    dec = rt.decide(obs1)
    assert dec.active is True
    assert rt.confirm_action_ack(True) is True
    learn = rt.observe_and_learn(obs2, FakeRewardEvent(reward=1.5, arrived_bonus=0.5))
    assert learn is not None and learn["ok"] is True

    snap = rt.snapshot()
    assert snap["decisions"] == 1
    assert snap["acks"] == 1
    assert snap["learns"] == 1
    assert snap["arrivals"] == 1
    assert snap["last_goal_id"] == "g_snap"
    assert snap["last_cost"] == 10.0
    assert snap["best_cost"] == 10.0
    assert snap["last_reward"] == 1.5
    assert snap["last_before_prob"] == learn["before"]
    assert snap["last_after_prob"] == learn["after"]
    assert snap["last_policy_id"] == learn["policy_id"]
    assert snap["last_blocked_reason"] is None


def test_binding_has_action_supports_vk_int_dict_and_action_key_dict():
    from play_runtime.vision_session import _binding_has_action

    vk_bindings = {87: "move_up", 83: "move_down", 65: "move_left", 68: "move_right"}
    for action in ("move_up", "move_down", "move_left", "move_right"):
        assert _binding_has_action(vk_bindings, action) is True
    assert _binding_has_action(vk_bindings, "mouse_right") is False

    # Composite direction string split matches all keys in VK bindings
    dir_keys = [k.strip() for k in "move_right+move_up".split("+") if k.strip()]
    assert all(_binding_has_action(vk_bindings, k) for k in dir_keys)

    # Also supports mock action-keyed bindings dict
    mock_bindings = {"move_up": 87, "move_right": 68}
    assert _binding_has_action(mock_bindings, "move_up") is True
    assert _binding_has_action(mock_bindings, "move_left") is False


def test_route_walk_prediction_supplies_safe_cursor_for_empty_prediction():
    from play_runtime.vision_session import _route_walk_prediction

    # Empty prediction with no cursor or out-of-bounds cursor must still get a valid safe cursor
    p1 = _route_walk_prediction({"keys": []}, ["move_right"])
    assert p1["keys"] == ["move_right"]
    assert p1["cursor"] == [0.50, 0.35]
    assert p1["confidence"] >= 0.90

    p2 = _route_walk_prediction({"keys": [], "cursor": [0.0, 0.0], "confidence": 0.1}, ["move_left", "move_up"])
    assert p2["keys"] == ["move_left", "move_up"]
    assert p2["cursor"] == [0.50, 0.35]
    assert p2["confidence"] >= 0.90

    # Valid cursor is preserved
    p3 = _route_walk_prediction({"keys": [], "cursor": [0.42, 0.58], "confidence": 0.95}, ["move_down"])
    assert p3["cursor"] == [0.42, 0.58]
    assert p3["confidence"] == 0.95


def test_goal_id_change_blocks_cross_goal_learning(tmp_path):
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc)

    dec = rt.decide(FakeMapObs(goal_id="goal_A"))
    assert dec.active is True
    assert rt.confirm_action_ack(True) is True
    # Next observation has a different goal_id -> must not learn
    assert rt.observe_and_learn(FakeMapObs(goal_id="goal_B"), FakeRewardEvent(reward=1.0)) is None


def test_real_tracker_scorer_runtime_worker_e2e(tmp_path):
    """End-to-end with real VisionRouteMapTracker + real VisionRouteRewardScorer + RouteRuntime + Worker."""
    import numpy as np
    from play_runtime.vision_route_map import RouteMapObservation, VisionRouteMapTracker
    from play_runtime.vision_route_reward import VisionRouteRewardScorer

    # Verify real VisionRouteMapTracker can be instantiated and called safely on a synthetic frame
    tracker = VisionRouteMapTracker()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Draw bright minimap wall lines in top-right ROI so _segment_minimap sees structure
    frame[20:140, 500:620] = (40, 40, 40)
    frame[30:35, 510:610] = (200, 200, 220)
    frame[30:130, 510:515] = (200, 200, 220)
    tracker.observe(frame, zone_id="test_zone", pid=100, goal_text="아틀라스 매핑", timestamp_ms=1000.0)

    # Full E2E with real VisionRouteRewardScorer (requires keyword-only acked=True) + RouteRuntime + Worker
    scorer = VisionRouteRewardScorer()
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc, reward_scorer=scorer)

    obs1 = RouteMapObservation(
        goal_id="goal_real_1",
        position=(10, 10),
        goal=(30, 10),
        cost=20.0,
        directions=("move_right", "move_right+move_up", "move_right+move_down"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=0.95,
        aligned=True,
        pause_reason="",
        zone_id="test_zone",
        frontier_new_cells=5,
        timestamp_ms=1000.0,
    )
    obs2 = RouteMapObservation(
        goal_id="goal_real_1",
        position=(16, 10),
        goal=(30, 10),
        cost=14.0,
        directions=("move_right", "move_right+move_up", "move_right+move_down"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=0.95,
        aligned=True,
        pause_reason="",
        zone_id="test_zone",
        frontier_new_cells=4,
        timestamp_ms=1300.0,
    )

    dec = rt.decide(obs1)
    assert dec.active is True
    assert dec.learnable is True
    assert rt.confirm_action_ack(True) is True

    learn = rt.observe_and_learn(obs2)
    assert learn is not None
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]


def test_route_runtime_snapshot_tracks_decisions_acks_learns_cost_and_arrivals(tmp_path):
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc)

    obs1 = FakeMapObs(goal_id="g_snap", cost=25.0)
    obs2 = FakeMapObs(goal_id="g_snap", cost=10.0, arrived=True)

    # Blocked decision records last_blocked_reason
    rt.decide(obs1, combat_active=True)
    assert rt.snapshot()["last_blocked_reason"] == "combat_active"

    # Active decision -> ACK -> arrival + learn
    dec = rt.decide(obs1)
    assert dec.active is True
    assert rt.confirm_action_ack(True) is True
    learn = rt.observe_and_learn(obs2, FakeRewardEvent(reward=1.5, arrived_bonus=0.5))
    assert learn is not None and learn["ok"] is True

    snap = rt.snapshot()
    assert snap["decisions"] == 1
    assert snap["acks"] == 1
    assert snap["learns"] == 1
    assert snap["arrivals"] == 1
    assert snap["last_goal_id"] == "g_snap"
    assert snap["last_cost"] == 10.0
    assert snap["best_cost"] == 10.0
    assert snap["last_reward"] == 1.5
    assert snap["last_before_prob"] == learn["before"]
    assert snap["last_after_prob"] == learn["after"]
    assert snap["last_policy_id"] == learn["policy_id"]
    assert snap["last_blocked_reason"] is None


def test_binding_has_action_supports_vk_int_dict_and_action_key_dict():
    from play_runtime.vision_session import _binding_has_action

    vk_bindings = {87: "move_up", 83: "move_down", 65: "move_left", 68: "move_right"}
    for action in ("move_up", "move_down", "move_left", "move_right"):
        assert _binding_has_action(vk_bindings, action) is True
    assert _binding_has_action(vk_bindings, "mouse_right") is False

    # Composite direction string split matches all keys in VK bindings
    dir_keys = [k.strip() for k in "move_right+move_up".split("+") if k.strip()]
    assert all(_binding_has_action(vk_bindings, k) for k in dir_keys)

    # Also supports mock action-keyed bindings dict
    mock_bindings = {"move_up": 87, "move_right": 68}
    assert _binding_has_action(mock_bindings, "move_up") is True
    assert _binding_has_action(mock_bindings, "move_left") is False


def test_route_walk_prediction_supplies_safe_cursor_for_empty_prediction():
    from play_runtime.vision_session import _route_walk_prediction

    # Empty prediction with no cursor or out-of-bounds cursor must still get a valid safe cursor
    p1 = _route_walk_prediction({"keys": []}, ["move_right"])
    assert p1["keys"] == ["move_right"]
    assert p1["cursor"] == [0.50, 0.35]
    assert p1["confidence"] >= 0.90

    p2 = _route_walk_prediction({"keys": [], "cursor": [0.0, 0.0], "confidence": 0.1}, ["move_left", "move_up"])
    assert p2["keys"] == ["move_left", "move_up"]
    assert p2["cursor"] == [0.50, 0.35]
    assert p2["confidence"] >= 0.90

    # Valid cursor is preserved
    p3 = _route_walk_prediction({"keys": [], "cursor": [0.42, 0.58], "confidence": 0.95}, ["move_down"])
    assert p3["cursor"] == [0.42, 0.58]
    assert p3["confidence"] == 0.95
    assert learn["policy_id"] != dec.policy_id

    policy_path = tmp_path / "ppo_route_experiment" / MODEL_HASH / "policy.json"
    assert policy_path.is_file()
    reloaded = load_route_policy(policy_path, MODEL_HASH)
    assert reloaded.policy_id == learn["policy_id"]


def test_empty_prediction_autonomous_move_ack_reward_learn(tmp_path):
    """When base model predicts empty keys (stopped), RouteRuntime initiates autonomous move -> ACK -> learn."""
    from play_runtime.vision_route_map import RouteMapObservation
    from play_runtime.vision_route_reward import VisionRouteRewardScorer

    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc, reward_scorer=VisionRouteRewardScorer())

    # Base model predicted no keys (eff_keys == []), but map is aligned with 2+ legal directions
    eff_keys = []
    obs1 = RouteMapObservation(
        goal_id="auto_move_goal",
        position=(0, 0),
        goal=(12, 0),
        cost=12.0,
        directions=("move_right", "move_right+move_up"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=1.0,
        aligned=True,
        pause_reason="",
        zone_id="field_1",
        frontier_new_cells=6,
        timestamp_ms=1000.0,
    )
    obs2 = RouteMapObservation(
        goal_id="auto_move_goal",
        position=(4, 0),
        goal=(12, 0),
        cost=8.0,
        directions=("move_right", "move_right+move_up"),
        arrived=False,
        blocked=False,
        detour=False,
        confidence=1.0,
        aligned=True,
        pause_reason="",
        zone_id="field_1",
        frontier_new_cells=5,
        timestamp_ms=1300.0,
    )

    assert not eff_keys
    dec = rt.decide(obs1, combat_active=False, evade_active=False, panel_open=False, esc_pressed=False, foreground_ok=True)
    assert dec.active is True
    assert dec.learnable is True
    assert dec.direction in obs1.directions
    assert rt.confirm_action_ack(True) is True

    learn = rt.observe_and_learn(obs2)
    assert learn is not None
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]


def test_route_runtime_snapshot_tracks_decisions_acks_learns_cost_and_arrivals(tmp_path):
    rpc = LocalRpcAdapter(tmp_path)
    rt = RouteRuntime(rpc)

    obs1 = FakeMapObs(goal_id="g_snap", cost=25.0)
    obs2 = FakeMapObs(goal_id="g_snap", cost=10.0, arrived=True)

    # Blocked decision records last_blocked_reason
    rt.decide(obs1, combat_active=True)
    assert rt.snapshot()["last_blocked_reason"] == "combat_active"

    # Active decision -> ACK -> arrival + learn
    dec = rt.decide(obs1)
    assert dec.active is True
    assert rt.confirm_action_ack(True) is True
    learn = rt.observe_and_learn(obs2, FakeRewardEvent(reward=1.5, arrived_bonus=0.5))
    assert learn is not None and learn["ok"] is True

    snap = rt.snapshot()
    assert snap["decisions"] == 1
    assert snap["acks"] == 1
    assert snap["learns"] == 1
    assert snap["arrivals"] == 1
    assert snap["last_goal_id"] == "g_snap"
    assert snap["last_cost"] == 10.0
    assert snap["best_cost"] == 10.0
    assert snap["last_reward"] == 1.5
    assert snap["last_before_prob"] == learn["before"]
    assert snap["last_after_prob"] == learn["after"]
    assert snap["last_policy_id"] == learn["policy_id"]
    assert snap["last_blocked_reason"] is None


def test_binding_has_action_supports_vk_int_dict_and_action_key_dict():
    from play_runtime.vision_session import _binding_has_action

    vk_bindings = {87: "move_up", 83: "move_down", 65: "move_left", 68: "move_right"}
    for action in ("move_up", "move_down", "move_left", "move_right"):
        assert _binding_has_action(vk_bindings, action) is True
    assert _binding_has_action(vk_bindings, "mouse_right") is False

    # Composite direction string split matches all keys in VK bindings
    dir_keys = [k.strip() for k in "move_right+move_up".split("+") if k.strip()]
    assert all(_binding_has_action(vk_bindings, k) for k in dir_keys)

    # Also supports mock action-keyed bindings dict
    mock_bindings = {"move_up": 87, "move_right": 68}
    assert _binding_has_action(mock_bindings, "move_up") is True
    assert _binding_has_action(mock_bindings, "move_left") is False


def test_route_walk_prediction_supplies_safe_cursor_for_empty_prediction():
    from play_runtime.vision_session import _route_walk_prediction

    # Empty prediction with no cursor or out-of-bounds cursor must still get a valid safe cursor
    p1 = _route_walk_prediction({"keys": []}, ["move_right"])
    assert p1["keys"] == ["move_right"]
    assert p1["cursor"] == [0.50, 0.35]
    assert p1["confidence"] >= 0.90

    p2 = _route_walk_prediction({"keys": [], "cursor": [0.0, 0.0], "confidence": 0.1}, ["move_left", "move_up"])
    assert p2["keys"] == ["move_left", "move_up"]
    assert p2["cursor"] == [0.50, 0.35]
    assert p2["confidence"] >= 0.90

    # Valid cursor is preserved
    p3 = _route_walk_prediction({"keys": [], "cursor": [0.42, 0.58], "confidence": 0.95}, ["move_down"])
    assert p3["cursor"] == [0.42, 0.58]
    assert p3["confidence"] == 0.95
