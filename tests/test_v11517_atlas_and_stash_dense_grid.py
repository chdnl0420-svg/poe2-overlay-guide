import math
from pathlib import Path
import shutil
import time

import numpy as np


def test_v11517_atlas_dense_grid_and_stash_map_tab_coverage():
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        is_safe_grid_point,
        pure_options,
    )

    assert STATE_DIM == 1440
    assert ACTION_DIM == 256
    bound = {"move_up": "w", "move_right": "d", "dodge": "space", "flask": "1", "mouse_right": "Ice_Shot"}
    opts = pure_options(bound, zone_kind="hideout")
    click_pts = [o.point for o in opts if o.kind == "click"]
    transfer_pts = [o.point for o in opts if o.kind == "transfer"]
    assert len(click_pts) == len(set(click_pts))
    assert len(transfer_pts) == len(set(transfer_pts))
    assert all(is_safe_grid_point(*pt) for pt in click_pts)
    assert all(is_safe_grid_point(*pt) for pt in transfer_pts)

    for tx in range(60, 221, 10):
        if is_safe_grid_point(tx, 62):
            assert (tx, 62) in click_pts
    assert (80, 62) in click_pts

    worst = 0.0
    for ty in range(105, 460, 6):
        for tx in range(100, 630, 6):
            if is_safe_grid_point(tx, ty):
                dist = min(math.hypot(px - tx, py - ty) for px, py in click_pts)
                if dist > worst:
                    worst = dist
    assert worst <= 10.0


def test_v11517_all_click_and_transfer_groups_keep_size_one_and_fast(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    bound = {"move_up": "w", "move_right": "d", "dodge": "space", "flask": "1", "mouse_right": "Ice_Shot"}
    opts = pure_options(bound, zone_kind="atlas")
    f_prev = np.full((576, 960, 3), 24, dtype=np.uint8)
    f_cur = f_prev.copy()
    f_cur[56:68, 74:86] = (40, 190, 230)
    f_cur[215:230, 315:330] = (90, 180, 250)

    mat = pure_features(f_cur, opts, prev_frame=f_prev)
    assert mat.shape == (len(opts), ACTION_DIM)
    assert np.isfinite(mat).all()

    groups = pure_action_groups(mat)
    _, ids, sizes = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
    for i, opt in enumerate(opts):
        if opt.kind in ("click", "transfer"):
            assert int(sizes[ids[i]]) == 1

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True)
    shutil.copy2(src, rl_dir / "score_policy_v1.npz")
    from play_runtime.vision_score_run import ScoreRun
    policy = ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), rl_dir)
    state = encode_visual_state(f_cur, f_prev, zone_kind="atlas")

    t0 = time.perf_counter()
    for _ in range(10):
        vec_mat = pure_features(f_cur, opts, prev_frame=f_prev)
        chosen = policy.choose(state, vec_mat)
        assert 0 <= chosen < len(opts)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms < 50.0
