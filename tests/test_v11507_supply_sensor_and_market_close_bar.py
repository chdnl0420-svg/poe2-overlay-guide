import math
from pathlib import Path
import shutil

import numpy as np


def test_v11507_top_modal_bar_y48_10px_covers_market_close_at_zero_error():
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
    assert len(click_pts) == len(set(click_pts))
    assert all(is_safe_grid_point(*pt) for pt in click_pts)

    assert (370, 48) in click_pts
    assert (600, 16) in click_pts
    assert (370, 42) in click_pts
    for tx, ty in ((370, 48), (600, 16), (370, 42), (295, 42), (495, 92), (294.5, 36.4), (944, 15)):
        assert min(math.hypot(px - tx, py - ty) for px, py in click_pts) <= 5.0


def test_v11507_need_waystone_supply_encoded_at_state381_and_vec52():
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import ACTION_DIM, Option, encode_visual_state, reward_net_action_vec

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    prev_flask = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_flask[12] = 1.0

    st_off = encode_visual_state(frame, None, zone_kind="hideout", prev_action_vec=prev_flask, need_waystone_supply=False)
    st_on = encode_visual_state(frame, None, zone_kind="hideout", prev_action_vec=prev_flask, need_waystone_supply=True)
    assert st_off.shape == (1440,) and st_on.shape == (1440,)
    assert st_off[1437] == 0.0 and st_on[1437] == 1.0
    assert st_on[1426] == 0.0 and st_on[1438] == 0.0 and st_on[1439] == 0.0

    opt = Option("panel", label="open_market", duration=0.4)
    vec_off = reward_net_action_vec(frame, opt, need_waystone_supply=False)
    vec_on = reward_net_action_vec(frame, opt, need_waystone_supply=True, dead_hideout_portal=True)
    assert vec_off.shape == (56,) and vec_on.shape == (56,)
    assert vec_off[52] == 0.0 and vec_on[52] == 1.0
    assert vec_on[53] == 1.0 and vec_on[54] == 0.0 and vec_on[55] == 0.0

    full = build_vec_in(vec_on, "hideout")
    assert full.shape == (64,)
    assert full[52] == 1.0 and full[53] == 1.0


def test_v11507_score_run_need_waystone_supply_and_compat(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True)
    shutil.copy2(src, rl_dir / "score_policy_v1.npz")

    calls = []
    audits = []

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            calls.append((act_vec.copy(), zk))
            return 0.2, 0.05, np.zeros(64, dtype=np.float32)

    monkeypatch.setattr(
        "play_runtime.vision_score_run.enqueue_audit_sample",
        lambda audit_dir, bf, af, vec, score, unc, meta: audits.append(dict(meta)),
    )

    run = ScoreRun(tmp_path, None, "v11507-supply")
    assert run.policy.updates >= 0
    if run.policy.updates == 0:
        assert run._bundled_seed_policy_path() is None or (tmp_path / "score_rl" / "score_policy_v1.legacy_384x48.bak").is_file()
    assert (run.policy.state_dim, run.policy.action_dim) == (1440, 256)
    run.reward_net = FakeNet()
    run.book.private_hub = "HideoutShrine:1"
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    from play_runtime.vision_score_scene import Scene
    observed=Scene("hideout",inventory_closed=True,life=1.,signals=("life_confirmed",))
    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert p1 is not None and p1.offered>1
    assert p1.state[1437] == 0.0
    run.ack(p1, True, 10.1)

    run.mark_waystone_supply_needed(True)
    run._audit_counter = 24
    p2 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert p2.state[1437] == 1.0
    assert calls[-1][0][52] == 0.0
    run.wait_audits()
    assert audits[-1]["need_waystone_supply"] is False
    run.ack(p2, True, 12.1)

    run._audit_counter = 24
    p3 = run.offer(frame, captured=14.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert calls[-1][0][52] == 1.0
    run.wait_audits()
    assert audits[-1]["need_waystone_supply"] is True
    assert list(run.last_rewards.keys()) == ["reward_net"]
    run.ack(p3, True, 14.1)

    p_field = run.offer(frame, captured=16.0, zone="Map_New:1", kind="combat", atlas=True, bound=bound)
    assert p_field.state[1437] == 0.0
    run.ack(p_field, True, 16.1)

    run.book.shortage_from = 2
    p_short = run.offer(frame, captured=18.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert p_short.state[1437] == 1.0
