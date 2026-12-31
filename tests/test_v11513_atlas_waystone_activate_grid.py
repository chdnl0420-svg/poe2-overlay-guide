import math
from pathlib import Path
import shutil
import time

import numpy as np


def test_v11513_inventory_row1_and_atlas_move_button_grid_covered():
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

    assert min(math.hypot(px - 693, py - 330) for px, py in transfer_pts) <= 5.0
    assert min(math.hypot(px - 693, py - 330) for px, py in click_pts) <= 5.0
    assert any(680 <= px <= 706 and 318 <= py <= 342 for px, py in transfer_pts)
    for col_x in range(660, 935, 15):
        assert (col_x, 330) in transfer_pts
        assert (col_x, 330) in click_pts

    assert min(math.hypot(px - 415, py - 374) for px, py in click_pts) <= 6.0
    assert any(360 <= px <= 470 and 363 <= py <= 385 for px, py in click_pts)
    for ax in range(360, 480, 10):
        assert (ax, 377) in click_pts

    for tx, ty in ((698, 198), (534, 377), (370, 48), (600, 16), (294.5, 36.4), (944, 15)):
        assert min(math.hypot(px - tx, py - ty) for px, py in click_pts) <= 5.0


def test_v11513_grid_features_and_current_policy_compat_under_100ms(tmp_path):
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
    f_cur[324:336, 684:696] = (40, 200, 230)
    f_cur[371:383, 404:416] = (230, 180, 50)

    mat = pure_features(f_cur, opts, prev_frame=f_prev)
    assert mat.shape == (len(opts), ACTION_DIM)
    assert np.isfinite(mat).all()

    idx_slot = next(i for i, o in enumerate(opts) if o.kind == "transfer" and o.point == (690, 330))
    idx_move = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (410, 377))
    idx_bg = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (220, 226))
    assert float(mat[idx_slot, 232:235].mean()) > float(mat[idx_bg, 232:235].mean()) + 0.05
    assert float(mat[idx_move, 232:235].mean()) > float(mat[idx_bg, 232:235].mean()) + 0.05

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True)
    shutil.copy2(src, rl_dir / "score_policy_v1.npz")
    from play_runtime.vision_score_run import ScoreRun
    policy = ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), rl_dir)
    before = policy.updates
    if before == 0:
        assert list((rl_dir).glob("score_policy_v1.legacy_384x48*.bak"))
    else:
        assert before > 0
    state = encode_visual_state(f_cur, f_prev, zone_kind="atlas")

    t0 = time.perf_counter()
    for _ in range(10):
        vec_mat = pure_features(f_cur, opts, prev_frame=f_prev)
        chosen = policy.choose(state, vec_mat)
        assert 0 <= chosen < len(opts)
        policy.update(state, vec_mat[chosen], 0.1, state, vec_mat)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    assert policy.updates == before + 10
    assert avg_ms < 100.0
