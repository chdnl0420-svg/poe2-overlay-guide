import json
from pathlib import Path
import time

import numpy as np
import pytest

from play_runtime.vision_score_policy import ScorePolicy


def test_v11503_pure_visual_state_and_fullscreen_grid_options():
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        _AIM_5X3_POINTS,
        _DODGE_POINTS,
        Option,
        encode_visual_state,
        is_safe_grid_point,
        pure_action_groups,
        pure_features,
        pure_options,
        reward_net_action_vec,
    )

    assert STATE_DIM == 1440
    assert ACTION_DIM == 256
    assert all(is_safe_grid_point(x, y) for x, y in _AIM_5X3_POINTS)
    assert all(is_safe_grid_point(x, y) for x, y in _DODGE_POINTS)

    f1 = np.full((576, 960, 3), 24, dtype=np.uint8)
    f2 = f1.copy()
    f2[120:260, 320:640] = (90, 170, 230)

    t0 = time.perf_counter()
    st1 = encode_visual_state(f1, None, zone_kind="hideout")
    st2 = encode_visual_state(f2, f1, zone_kind="hideout", prev_cursor=(480, 288))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert st1.shape == (STATE_DIM,) and st2.shape == (STATE_DIM,)
    assert np.isfinite(st2).all() and not np.array_equal(st1, st2)
    assert elapsed_ms < 50.0

    assert not is_safe_grid_point(30, 32)
    assert not is_safe_grid_point(150, 416)
    assert not is_safe_grid_point(30, 544)
    assert is_safe_grid_point(450, 224)
    assert is_safe_grid_point(810, 352)

    opts = pure_options({"move_up": "w", "move_right": "d", "mouse_right": "Ice_Shot", "dodge": "space", "flask": "1"})
    clicks = [o for o in opts if o.kind == "click"]
    transfers = [o for o in opts if o.kind == "transfer"]
    assert len(clicks) >= 120 and len(transfers) >= 120
    assert any(o.kind == "panel" and o.label == "open_market" for o in opts)
    assert any(o.kind == "panel" and o.label == "open_tab_map" for o in opts)
    assert any(o.kind == "market_text" and o.label == "waystone_search" for o in opts)
    assert any(o.kind == "play" and o.keys == ("dodge",) for o in opts)
    assert any(o.kind == "play" and o.keys == ("flask",) for o in opts)
    assert any(o.kind == "play" and o.keys == ("move_up", "move_right") for o in opts)

    field_opts = pure_options({"move_up": "w", "mouse_right": "Ice_Shot"}, atlas_bound=True, zone_kind="field")
    assert not any(o.label in ("open_market", "waystone_search", "open_atlas_tree") for o in field_opts)

    mat = pure_features(f2, opts, prev_frame=f1)
    assert mat.shape == (len(opts), ACTION_DIM)
    assert np.isfinite(mat).all()
    groups = pure_action_groups(mat)
    assert len(groups) == len(opts)

    rn_transfer = reward_net_action_vec(f2, next(o for o in opts if o.kind == "transfer"))
    rn_market = reward_net_action_vec(f2, Option("panel", label="open_market", duration=0.4))
    rn_search = reward_net_action_vec(f2, Option("market_text", label="waystone_search", duration=0.4))
    rn_atlas = reward_net_action_vec(f2, Option("panel", label="open_atlas_tree", duration=0.4))
    assert rn_transfer.shape == (56,) and rn_transfer[4] == 1.0
    assert not np.array_equal(rn_market, rn_search)
    assert not np.array_equal(rn_market, rn_atlas)


def test_v11503_score_run_guided_reward_net_only_and_migrates_legacy_npz(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM

    score_dir = tmp_path / "score_rl"
    score_dir.mkdir(parents=True)
    legacy = ScorePolicy(score_dir, 193, 56, seed=3)
    legacy.update(np.zeros(193, np.float32), np.eye(56, dtype=np.float32)[0], 1.0,
                  np.zeros(193, np.float32), np.eye(56, dtype=np.float32)[:2])
    legacy.save()

    run = ScoreRun(tmp_path, None, "pure-v11503")
    assert (run.policy.state_dim, run.policy.action_dim) == (STATE_DIM, ACTION_DIM)
    assert (score_dir / "score_policy_v1.legacy.npz").is_file()
    assert not hasattr(run, "interface")
    assert not hasattr(run, "combat")
    assert not hasattr(run, "steering")
    assert not hasattr(run, "supply")
    assert callable(run.reader.read)

    class FixedRewardNet:
        def predict(self, before, after, cursor, action_vec, zone_kind):
            return 1.25, 0.2, np.zeros(64, dtype=np.float32)

    run.reward_net = None
    f1 = np.full((576, 960, 3), 20, dtype=np.uint8)
    f2 = np.full((576, 960, 3), 65, dtype=np.uint8)
    bounds = ("move_up", "move_down", "mouse_right", "dodge", "flask")

    from play_runtime.vision_score_scene import Scene
    observed=Scene("hideout",inventory_closed=True,life=1.,signals=("life_confirmed",))
    run.policy.choose=lambda *args,**kwargs:0
    off0 = run.offer(f1, captured=9.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, scene=observed, bound=bounds)
    assert off0 is not None and off0.offered>1
    run.ack(off0, False, 9.02, reason="rejected")
    assert run._prev_frame is None and run._prev_action_vec is None

    base_updates = run.policy.updates
    off_no_net = run.offer(f1, captured=9.5, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, scene=observed, bound=bounds)
    run.ack(off_no_net, True, 9.52)
    run.offer(f2, captured=11.5, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, scene=observed, bound=bounds)
    assert run.policy.updates == base_updates

    run.reward_net = FixedRewardNet()
    off1 = run.offer(f1, captured=13.5, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, scene=observed, bound=bounds)
    assert off1 is not None and off1.state.shape == (STATE_DIM,)
    run.ack(off1, True, 13.53)

    off2 = run.offer(f2, captured=15.5, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, scene=observed, bound=bounds)
    assert off2 is not None
    assert set(run.last_rewards.keys()) == {"reward_net"}
    assert run.last_rewards["reward_net"] == pytest.approx(1.25)
    assert run.totals["reward_net"] == pytest.approx(1.25)
    assert run.policy.updates == base_updates + 1
    run.close()


def test_v11503_github_sync_validates_pure_policy_dims_and_seed_check(tmp_path):
    from play_runtime.github_sync import _validate_policy_npz
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM

    pol = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, seed=5)
    pol.update(
        np.zeros(STATE_DIM, np.float32),
        np.eye(ACTION_DIM, dtype=np.float32)[0],
        0.5,
        np.zeros(STATE_DIM, np.float32),
        np.eye(ACTION_DIM, dtype=np.float32)[:2],
    )
    pol.save()
    _validate_policy_npz(tmp_path / "score_policy_v1.npz")
    run = ScoreRun(tmp_path, None, "seed-check")
    run.close()


def test_v11503_pretrain_bootstraps_positive_and_negative_demos(tmp_path):
    import cv2
    from tools.pretrain_pure_score_policy import bootstrap_pure_policy
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM, encode_visual_state, pure_features, pure_options

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True)
    f_pos_b = np.full((576, 960, 3), 25, dtype=np.uint8)
    f_pos_a = f_pos_b.copy()
    f_pos_a[100:260, 420:540] = (40, 180, 90)
    f_neg_b = np.full((576, 960, 3), 180, dtype=np.uint8)
    f_neg_a = f_neg_b.copy()

    p_pb = frames_dir / "pb.jpg"
    p_pa = frames_dir / "pa.jpg"
    p_nb = frames_dir / "nb.jpg"
    p_na = frames_dir / "na.jpg"
    cv2.imwrite(str(p_pb), f_pos_b)
    cv2.imwrite(str(p_pa), f_pos_a)
    cv2.imwrite(str(p_nb), f_neg_b)
    cv2.imwrite(str(p_na), f_neg_a)

    scored_jsonl = tmp_path / "scored_transitions.jsonl"
    rows = [
        {
            "before_path": str(p_pb),
            "after_path": str(p_pa),
            "actions": ["ctrl", "mouse_left"],
            "cursor": [450 / 960.0, 224 / 576.0],
            "dt": 0.45,
            "kind": "stash",
            "api_score": 2.0,
        },
        {
            "before_path": str(p_nb),
            "after_path": str(p_na),
            "actions": ["mouse_left"],
            "cursor": [750 / 960.0, 160 / 576.0],
            "dt": 0.45,
            "kind": "hideout",
            "api_score": -1.5,
        },
    ]
    scored_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out_dir = tmp_path / "out"
    pol = bootstrap_pure_policy(out_dir, scored_files=[scored_jsonl], epochs=6, max_samples=50)
    assert (pol.state_dim, pol.action_dim) == (STATE_DIM, ACTION_DIM)
    assert pol.updates > 0
    assert (out_dir / "score_policy_v1.npz").is_file()

    opts = pure_options(())
    pos_idx = min(
        (i for i, o in enumerate(opts) if o.kind == "transfer" and o.point),
        key=lambda i: (opts[i].point[0] - 450) ** 2 + (opts[i].point[1] - 224) ** 2,
    )
    neg_idx = min(
        (i for i, o in enumerate(opts) if o.kind == "click" and o.point),
        key=lambda i: (opts[i].point[0] - 750) ** 2 + (opts[i].point[1] - 160) ** 2,
    )
    st_pos = encode_visual_state(f_pos_b, None, zone_kind="stash")
    st_neg = encode_visual_state(f_neg_b, None, zone_kind="hideout")
    q_pos = pol.values(st_pos, pure_features(f_pos_b, [opts[pos_idx]]))[0]
    q_neg = pol.values(st_neg, pure_features(f_neg_b, [opts[neg_idx]]))[0]
    assert q_pos > q_neg
