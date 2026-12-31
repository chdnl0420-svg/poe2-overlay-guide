import math
from pathlib import Path
import shutil
import time

import numpy as np


def test_v11511_center_modal_close_and_cancel_rows_covered_within_5px():
    from play_runtime.vision_score_scene import (
        _CENTER_MODAL_CLOSE_BAR_POINTS,
        _TOP_MODAL_BAR_POINTS,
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
    assert len(click_pts) == len(set(click_pts))
    assert all(is_safe_grid_point(*pt) for pt in click_pts)
    click_set = set(click_pts)
    expected_top = {(x, y) for y in (16, 36, 42, 48, 92) for x in range(90, 945, 10) if is_safe_grid_point(x, y)}
    expected_center = {
        (x, y)
        for y, x0, x1 in ((198, 640, 760), (377, 480, 590))
        for x in range(x0, x1 + 1, 10)
        if is_safe_grid_point(x, y)
    }
    assert set(_TOP_MODAL_BAR_POINTS) == expected_top
    assert set(_CENTER_MODAL_CLOSE_BAR_POINTS) == expected_center
    assert expected_top <= click_set
    assert expected_center <= click_set

    for tx, ty in ((698, 198), (534, 377), (370, 48), (600, 16), (294.5, 36.4), (944, 15)):
        assert min(math.hypot(px - tx, py - ty) for px, py in click_pts) <= 5.0

    assert any(498 <= px <= 570 and 368 <= py <= 385 for px, py in click_pts)


def test_v11511_center_modal_features_and_current_layout_compat_under_100ms(tmp_path):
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
    f_cur[192:204, 692:704] = (30, 30, 235)
    f_cur[370:384, 510:558] = (70, 95, 165)

    mat = pure_features(f_cur, opts, prev_frame=f_prev)
    assert mat.shape == (len(opts), ACTION_DIM)
    assert np.isfinite(mat).all()

    idx_x = min(
        (i for i, o in enumerate(opts) if o.kind == "click"),
        key=lambda i: math.hypot(opts[i].point[0] - 698, opts[i].point[1] - 198),
    )
    idx_below = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (700, 226))
    assert mat[idx_x, 204] > mat[idx_below, 204] + 0.1
    assert mat[idx_x, 234] > mat[idx_below, 234] + 0.05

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
    st = encode_visual_state(f_cur, f_prev, zone_kind="hideout")

    t0 = time.perf_counter()
    for _ in range(10):
        vec_mat = pure_features(f_cur, opts, prev_frame=f_prev)
        chosen = policy.choose(st, vec_mat)
        policy.update(st, vec_mat[chosen], 0.1, st, vec_mat)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    assert policy.updates == before + 10
    assert avg_ms < 100.0
