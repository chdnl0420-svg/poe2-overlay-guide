import numpy as np

from play_runtime.vision_move_rl import (
    VISION_MOVE_ACTIONS,
    VisionMovePolicyRL,
    compute_move_reward,
    extract_visual_move_obs,
    measure_frame_motion_mag,
)
from play_runtime.vision_session import _should_hub_explore_walk


def test_hub_explore_walk_is_disabled_in_pure_vision_ai():
    assert _should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=True,
        hub_empty_streak=20,
        static_streak=20,
        hub_explore_active=True,
        pure_vision_ai=True,
    ) is False


def test_vision_move_rl_learns_to_escape_blocked_direction(tmp_path):
    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rl = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=7)
    rng = np.random.default_rng(42)
    frame = rng.integers(30, 220, size=(576, 960, 3), dtype=np.uint8)
    obs = extract_visual_move_obs(frame, static_streak=4)
    assert len(obs) == 14

    # Simulate first decision being blocked on railing (motion_mag=0.2) -> negative reward
    d1 = rl.decide(frame, static_streak=4, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    assert d1.action_name in VISION_MOVE_ACTIONS
    r1 = rl.observe_outcome(0.2, static_streak=4)
    assert r1 is not None and r1 < 0.0
    blocked_idx = d1.action_idx

    # Repeatedly penalize blocked direction; policy must lower its probability and pick another direction
    for _ in range(4):
        d_next = rl.decide(frame, static_streak=5, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
        if d_next.action_idx == blocked_idx:
            rl.observe_outcome(0.1, static_streak=5)
        else:
            r_ok = rl.observe_outcome(6.5, static_streak=5)
            assert r_ok is not None and r_ok > 0.5
            break

    snap = rl.snapshot()
    assert snap["decisions"] >= 2
    assert snap["learns"] >= 2
    assert snap["policy_changed"] is True
    assert snap["escape_successes"] >= 1
    assert mh in snap["policy_path"]

    # Persistence reload check
    rl2 = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=7)
    assert rl2.bias == rl.bias


def test_measure_frame_motion_mag_detects_shift_vs_static():
    rng = np.random.default_rng(123)
    f1 = rng.integers(0, 255, size=(576, 960, 3), dtype=np.uint8)
    _, _, mag_static = measure_frame_motion_mag(f1, f1.copy())
    assert mag_static < 0.5
    f2 = np.roll(f1, shift=12, axis=1)
    _, _, mag_moved = measure_frame_motion_mag(f1, f2)
    assert mag_moved >= 4.0
    assert compute_move_reward(mag_moved, was_static=True) > 0.5
    assert compute_move_reward(mag_static, was_static=True) < -0.3
