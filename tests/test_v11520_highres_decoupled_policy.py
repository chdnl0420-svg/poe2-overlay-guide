import math
import time

import numpy as np
import pytest


def test_v11520_highres_state_action_dims_sensors_and_fast_latency(tmp_path):
    from play_runtime.vision_score_policy import DEFAULT_HIDDEN_DIM, ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    assert STATE_DIM == 1440
    assert ACTION_DIM == 256
    assert DEFAULT_HIDDEN_DIM == 384

    f1 = np.full((576, 960, 3), 24, dtype=np.uint8)
    f2 = f1.copy()
    f2[180:215, 510:555] = (80, 175, 240)

    st1 = encode_visual_state(f1, None, zone_kind="hideout")
    st2 = encode_visual_state(
        f2,
        f1,
        zone_kind="atlas",
        prev_cursor=(520, 195),
        dead_hideout_portal=True,
        need_waystone_supply=True,
        map_cleared=True,
        map_overtime=True,
    )
    assert st1.shape == (1440,) and st2.shape == (1440,)
    assert np.isfinite(st1).all() and np.isfinite(st2).all()
    assert not np.array_equal(st1, st2)
    assert st1[1426] == 0.0 and st1[1437] == 0.0 and st1[1438] == 0.0 and st1[1439] == 0.0
    assert st2[1426] == 1.0 and st2[1437] == 1.0 and st2[1438] == 1.0 and st2[1439] == 1.0

    bound = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d", "mouse_right": "x", "dodge": "space", "flask": "1"}
    opts = pure_options(bound, zone_kind="atlas")
    assert len(opts) >= 2000

    policy = ScorePolicy(tmp_path / "score_rl", STATE_DIM, ACTION_DIM, seed=7, group_by=pure_action_groups)
    assert policy.hidden_dim == 384
    assert policy.encoder.shape == (1440, 384)
    assert policy.weights.shape == (385, 256)
    assert policy.slow_encoder.shape == (1440, 384)
    assert policy.slow_weights.shape == (385, 256)

    pure_features(f2, opts, prev_frame=f1)
    policy.probabilities(st2, pure_features(f2, opts, prev_frame=f1))

    latencies_ms = []
    for _ in range(12):
        t0 = time.perf_counter()
        vecs = pure_features(f2, opts, prev_frame=f1)
        probs = policy.probabilities(st2, vecs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert vecs.shape == (len(opts), 256)
        assert np.isfinite(vecs).all()
        assert np.isfinite(probs).all() and abs(float(probs.sum()) - 1.0) < 1e-6

    median_ms = sorted(latencies_ms)[len(latencies_ms) // 2]
    assert median_ms < 5.0

    groups = pure_action_groups(vecs)
    _, ids, sizes = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
    for i, opt in enumerate(opts):
        if opt.kind in ("click", "transfer"):
            assert int(sizes[ids[i]]) == 1


def test_v11520_decoupled_spatial_rbfs_have_zero_cross_action_interference(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        Option,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
    )

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    opts = [
        Option("click", point=(450, 224), duration=0.45),
        Option("click", point=(200, 224), duration=0.45),
        Option("transfer", point=(450, 224), duration=0.45),
        Option("transfer", point=(200, 224), duration=0.45),
        Option("play", keys=("dodge",), point=(450, 224), duration=0.45),
        Option("play", keys=("dodge",), point=(200, 224), duration=0.45),
    ]
    vecs = pure_features(frame, opts, prev_frame=frame)
    assert vecs[0, 27:135].max() > 0.5
    assert not vecs[0, 135:190].any()
    assert not vecs[2, 27:135].any()
    assert vecs[2, 135:175].max() > 0.5
    assert not vecs[2, 175:190].any()
    assert not vecs[4, 27:175].any()
    assert vecs[4, 175:190].max() > 0.5

    pol = ScorePolicy(tmp_path / "decoupled", STATE_DIM, ACTION_DIM, seed=11, group_by=pure_action_groups)
    st = encode_visual_state(frame, frame, zone_kind="hideout")
    for _ in range(15):
        pol.update(st, vecs[0], 2.0, None, None)

    vals = pol.values(st, vecs)
    assert vals[0] > vals[1] + 0.5
    assert abs(float(vals[2] - vals[3])) < 1e-6
    assert abs(float(vals[4] - vals[5])) < 1e-6


def test_v11520_local_patch_contrast_discriminates_small_x_and_atlas_node(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    f_prev = np.full((576, 960, 3), 24, dtype=np.uint8)
    f_cur = f_prev.copy()
    f_cur[11:21, 595:605] = (30, 30, 240)
    f_cur[218:230, 314:326] = (245, 190, 40)

    opts = pure_options({"move_up": "w", "flask": "1"}, zone_kind="atlas")
    vecs = pure_features(f_cur, opts, prev_frame=f_prev)

    idx_x = min(
        (i for i, o in enumerate(opts) if o.kind == "click"),
        key=lambda i: math.hypot(opts[i].point[0] - 600, opts[i].point[1] - 16),
    )
    idx_x_near = min(
        (i for i, o in enumerate(opts) if o.kind == "click"),
        key=lambda i: math.hypot(opts[i].point[0] - 630, opts[i].point[1] - 16),
    )
    idx_node = min(
        (i for i, o in enumerate(opts) if o.kind == "click"),
        key=lambda i: math.hypot(opts[i].point[0] - 320, opts[i].point[1] - 224),
    )
    idx_node_near = min(
        (i for i, o in enumerate(opts) if o.kind == "click"),
        key=lambda i: math.hypot(opts[i].point[0] - 350, opts[i].point[1] - 224),
    )

    assert float(np.linalg.norm(vecs[idx_x, 190:256] - vecs[idx_x_near, 190:256])) > 0.8
    assert float(np.linalg.norm(vecs[idx_node, 190:256] - vecs[idx_node_near, 190:256])) > 0.8

    pol = ScorePolicy(tmp_path / "disc", STATE_DIM, ACTION_DIM, seed=13, group_by=pure_action_groups)
    st = encode_visual_state(f_cur, f_prev, zone_kind="atlas")
    for _ in range(15):
        pol.update(st, vecs[idx_x], 2.0, None, None)
        pol.update(st, vecs[idx_x_near], -1.5, None, None)
        pol.update(st, vecs[idx_node], 1.5, None, None)
        pol.update(st, vecs[idx_node_near], -1.5, None, None)

    vals = pol.values(st, vecs)
    assert vals[idx_x] > vals[idx_x_near] + 0.5
    assert vals[idx_node] > vals[idx_node_near] + 0.5


def test_v11520_legacy_384x48_migrates_safely_and_github_sync_validates_new_shape(tmp_path, monkeypatch):
    from play_runtime.github_sync import _validate_policy_npz
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM, pure_action_groups

    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    score_dir = tmp_path / "score_rl"
    score_dir.mkdir(parents=True)
    legacy = ScorePolicy(score_dir, 384, 48, hidden_dim=64, seed=5)
    legacy.update(
        np.zeros(384, np.float32),
        np.eye(48, dtype=np.float32)[0],
        1.0,
        np.zeros(384, np.float32),
        np.eye(48, dtype=np.float32)[:2],
    )
    legacy.save()

    with pytest.raises(ValueError):
        ScorePolicy(score_dir, STATE_DIM, ACTION_DIM, group_by=pure_action_groups)
    with pytest.raises(ValueError):
        _validate_policy_npz(score_dir / "score_policy_v1.npz")

    run = ScoreRun(tmp_path, None, "v11520-migrate")
    assert (run.policy.state_dim, run.policy.action_dim, run.policy.hidden_dim) == (1440, 256, 384)
    assert (score_dir / "score_policy_v1.legacy_384x48.bak").is_file()
    run.policy.save()
    _validate_policy_npz(score_dir / "score_policy_v1.npz")
    run.close()

    import shutil
    old_dir = tmp_path / "second_legacy"
    legacy2 = ScorePolicy(old_dir, 384, 48, hidden_dim=64, seed=6)
    legacy2.save()
    shutil.copyfile(legacy2.path, score_dir / "score_policy_v1.npz")
    run2 = ScoreRun(tmp_path, None, "v11520-migrate-2")
    assert (run2.policy.state_dim, run2.policy.action_dim, run2.policy.hidden_dim) == (1440, 256, 384)
    assert any(p.name.startswith("score_policy_v1.legacy_384x48.") and p.name.endswith(".bak") for p in score_dir.iterdir())
    run2.close()


def test_v11520_online_updates_preserve_offline_high_dim_policy_with_low_lr(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    f_hub = np.full((576, 960, 3), 24, dtype=np.uint8)
    f_hub[220:232, 454:466] = (50, 170, 220)
    bound = {"move_up": "w", "move_down": "s", "mouse_right": "x", "dodge": "space", "flask": "1"}
    opts = pure_options(bound, zone_kind="hideout")
    vecs = pure_features(f_hub, opts, prev_frame=f_hub)
    st = encode_visual_state(f_hub, f_hub, zone_kind="hideout")

    good_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (460, 226))
    corner_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (60, 514))
    move_idx = next(i for i, o in enumerate(opts) if o.kind == "play" and o.keys == ("move_down",))

    pol = ScorePolicy(tmp_path / "online_stab", STATE_DIM, ACTION_DIM, seed=17, group_by=pure_action_groups)
    neg_indices = [corner_idx, move_idx, *range(0, len(opts), 60)]
    for _ in range(10):
        for ni in neg_indices:
            if ni == good_idx:
                continue
            pol.update(st, vecs[good_idx], 2.5, None, None)
            pol.update(st, vecs[ni], -2.0, None, None)
    pol.updates = 5000

    enc_before = pol.encoder.copy()
    w_before = pol.weights.copy()
    p_before = pol.probabilities(st, vecs)
    assert p_before[good_idx] > 0.25

    for _ in range(60):
        pol.update(st, vecs[good_idx], -1.5, st, vecs, online=True)

    p_after = pol.probabilities(st, vecs)
    np.testing.assert_allclose(pol.encoder, enc_before, atol=1e-6)
    assert float(np.max(np.abs(pol.weights - w_before))) < 0.20
    assert p_after[good_idx] > 0.20
    assert p_after[good_idx] > p_after[corner_idx] * 25.0
