import math
from pathlib import Path
import shutil
import time

import numpy as np


def test_v11506_dense_grid_covers_modal_close_bars_and_24x14_uniformly():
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
    assert len(click_pts) == len(set(click_pts)) >= 450
    assert len(transfer_pts) == len(set(transfer_pts)) >= 300
    assert all(is_safe_grid_point(*pt) for pt in click_pts)
    assert all(is_safe_grid_point(*pt) for pt in transfer_pts)

    for tx, ty in ((600, 16), (370, 42), (295, 42), (495, 92)):
        best = min(math.hypot(px - tx, py - ty) for px, py in click_pts)
        assert best <= 5.0

    for py in range(120, 460, 45):
        for px in range(100, 860, 55):
            if is_safe_grid_point(px, py):
                assert min(math.hypot(gx - px, gy - py) for gx, gy in transfer_pts) <= 30.0


def test_v11506_pure_features_discriminate_close_bar_pixels_and_compat_fast(tmp_path):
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
    opts = pure_options(bound, zone_kind="hideout")
    f_prev = np.full((576, 960, 3), 24, dtype=np.uint8)
    f_cur = f_prev.copy()
    f_cur[10:22, 594:606] = (30, 30, 235)

    mat = pure_features(f_cur, opts, prev_frame=f_prev)
    assert mat.shape == (len(opts), ACTION_DIM)
    assert np.isfinite(mat).all()

    idx_hit = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (600, 16))
    idx_below = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (600, 42))
    idx_side = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (630, 16))
    assert mat[idx_hit, 204] > mat[idx_below, 204] + 0.1
    assert mat[idx_hit, 204] > mat[idx_side, 204] + 0.1
    assert mat[idx_hit, 234] > mat[idx_below, 234] + 0.05

    assert pure_features(f_cur, (), prev_frame=f_prev).shape == (0, ACTION_DIM)
    bad_mat = pure_features(np.zeros((0, 0, 3), dtype=np.uint8), opts[:5], prev_frame=np.zeros((576, 960, 4), dtype=np.uint8))
    assert bad_mat.shape == (5, ACTION_DIM) and bad_mat.dtype == np.float32 and np.isfinite(bad_mat).all()
    bgra_prev = pure_features(f_cur, opts[:5], prev_frame=np.zeros((576, 960, 4), dtype=np.uint8))
    assert bgra_prev.shape == (5, ACTION_DIM) and np.isfinite(bgra_prev).all()

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    dst = tmp_path / "score_rl"
    dst.mkdir(parents=True)
    shutil.copy2(src, dst / "score_policy_v1.npz")
    from play_runtime.vision_score_run import ScoreRun
    policy = ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), dst)
    before_updates = policy.updates
    if before_updates == 0:
        assert list((dst).glob("score_policy_v1.legacy_384x48*.bak"))
    else:
        assert before_updates > 0
    st = encode_visual_state(f_cur, f_prev, zone_kind="hideout")

    t0 = time.perf_counter()
    for _ in range(10):
        vec_mat = pure_features(f_cur, opts, prev_frame=f_prev)
        chosen = policy.choose(st, vec_mat)
        policy.update(st, vec_mat[chosen], 0.2, st, vec_mat)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    assert policy.updates == before_updates + 10
    assert avg_ms < 50.0
    policy.save()
    reloaded = ScorePolicy(dst, STATE_DIM, ACTION_DIM, seed=7, group_by=pure_action_groups)
    assert reloaded.updates == policy.updates
    assert np.allclose(reloaded.values(st, vec_mat), policy.values(st, vec_mat), atol=1e-5)
