import numpy as np
import pytest


def test_v11515_town_zone_onehot_and_endgame_town_return_cycle(tmp_path, monkeypatch):
    from play_runtime.vision_reward_net import encode_zone_onehot
    from play_runtime.vision_score_run import ScoreRun

    np.testing.assert_array_equal(encode_zone_onehot("town"), encode_zone_onehot("hideout"))

    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    run = ScoreRun(tmp_path, None, "v11515-town-cycle")
    run.book.private_hub = "HideoutShrine:1"
    run.book.seen.update({"MapAlpha:1", "MapBeta:2"})
    run.book.cleared.add("MapAlpha:1")
    run.book.last_clear = "MapAlpha:1"
    run.book.zone = "MapAlpha:1"
    run.book.kind = "combat"

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p_town = run.offer(frame, captured=10.0, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound)
    assert p_town is not None
    assert "MapAlpha:1" in run.book.returned
    assert run.book.private_hub == "HideoutShrine:1"
    run.ack(p_town, True, 10.1)

    p_next = run.offer(frame, captured=12.0, zone="MapGamma:3", kind="combat", atlas=True, bound=bound)
    assert p_next is not None
    assert run.book.cycles == 1
    assert "MapGamma:3" in run.book.play_seconds
    run.close()


def test_v11515_pure_action_groups_has_no_corner_size_bias_over_modal_and_center_clicks(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d", "mouse_right": "x", "dodge": "space", "flask": "1"}
    opts = pure_options(bound, zone_kind="hideout")
    vecs = pure_features(frame, opts, prev_frame=frame)
    groups = pure_action_groups(vecs)
    _, ids, sizes = np.unique(groups, axis=0, return_inverse=True, return_counts=True)

    corner_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (60, 514))
    market_close_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (290, 36))
    header_close_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (530, 16))
    center_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (460, 226))

    assert sizes[ids[corner_idx]] == 1
    assert sizes[ids[market_close_idx]] == 1
    assert sizes[ids[header_close_idx]] == 1
    assert sizes[ids[center_idx]] == 1

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, seed=9, group_by=pure_action_groups)
    st = encode_visual_state(frame, frame, zone_kind="hideout")
    for _ in range(12):
        policy.update(st, vecs[market_close_idx], 0.5, None, None)
        policy.update(st, vecs[corner_idx], 0.0, None, None)
    vals = policy.values(st, vecs)
    probs = policy.probabilities(st, vecs)
    assert vals[market_close_idx] > vals[corner_idx]
    assert probs[market_close_idx] > probs[corner_idx]


def test_v11515_live_score_run_preserves_offline_aligned_policy_under_noisy_negative_rewards(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import (
        ACTION_DIM,
        STATE_DIM,
        encode_visual_state,
        pure_action_groups,
        pure_features,
        pure_options,
    )

    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    score_dir = tmp_path / "score_rl"
    score_dir.mkdir(parents=True)

    f_hub = np.full((576, 960, 3), 24, dtype=np.uint8)
    f_hub[200:260, 420:490] = (50, 170, 220)
    bound = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d", "mouse_right": "x", "dodge": "space", "flask": "1"}
    opts = pure_options(bound, zone_kind="hideout")
    vecs = pure_features(f_hub, opts, prev_frame=f_hub)
    st = encode_visual_state(f_hub, f_hub, zone_kind="hideout")

    good_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (460, 226))
    corner_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (60, 514))
    move_idx = next(i for i, o in enumerate(opts) if o.kind == "play" and o.keys == ("move_down",))

    offline = ScorePolicy(score_dir, STATE_DIM, ACTION_DIM, seed=17, group_by=pure_action_groups)
    neg_indices = [corner_idx, move_idx] + [i for i in range(0, len(opts), 25) if i != good_idx]
    for _ in range(30):
        offline.update(st, vecs[good_idx], 2.5, None, None)
        for ni in neg_indices:
            offline.update(st, vecs[ni], -2.0, None, None)
    offline.updates = 5000
    offline.save()

    baseline_encoder = offline.encoder.copy()
    baseline_weights = offline.weights.copy()
    baseline_probs = offline.probabilities(st, vecs)
    assert baseline_probs[good_idx] > 0.25
    assert baseline_probs[corner_idx] < 0.01

    class NoisyTownRewardNet:
        def predict(self, before, after, cursor, action_vec, zone_kind):
            if cursor and len(cursor) >= 2 and cursor[0] < 100 and cursor[1] > 480:
                return -1.32, 0.1, np.zeros(64, dtype=np.float32)
            return -1.65, 0.1, np.zeros(64, dtype=np.float32)

    run = ScoreRun(tmp_path, None, "v11515-preserve-offline")
    run.reward_net = NoisyTownRewardNet()
    offline_replay_before = len(run.policy.replay)

    for step in range(60):
        t = 10.0 + step * 2.0
        offer = run.offer(f_hub, captured=t, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound)
        assert offer is not None
        run.ack(offer, True, t + 0.02)

    after_probs = run.policy.probabilities(st, vecs)
    assert run.policy.updates == 5059
    np.testing.assert_allclose(run.policy.encoder, baseline_encoder, atol=1e-6)
    assert float(np.max(np.abs(run.policy.weights - baseline_weights))) < 0.5
    assert len(run.policy.replay) >= offline_replay_before
    assert after_probs[good_idx] > 0.20
    assert after_probs[good_idx] > after_probs[corner_idx] * 20.0
    run.close()
