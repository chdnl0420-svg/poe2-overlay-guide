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
    f_hub[220:232, 454:466] = (50, 170, 220)
    bound = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d", "mouse_right": "x", "dodge": "space", "flask": "1"}
    opts = pure_options(bound, zone_kind="hideout")
    vecs = pure_features(f_hub, opts, prev_frame=f_hub)
    st = encode_visual_state(f_hub, f_hub, zone_kind="hideout")

    good_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (460, 226))
    good_transfer_idx = next(i for i, o in enumerate(opts) if o.kind == "transfer" and o.point == (460, 226))
    corner_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point == (60, 514))
    move_idx = next(i for i, o in enumerate(opts) if o.kind == "play" and o.keys == ("move_down",))

    offline = ScorePolicy(score_dir, STATE_DIM, ACTION_DIM, seed=17, group_by=pure_action_groups)
    neg_indices = sorted({
        corner_idx,
        move_idx,
        good_transfer_idx,
        *range(0, len(opts), 40),
        *(len(opts) - k for k in range(1, 6)),
    } - {good_idx})
    for _ in range(12):
        for ni in neg_indices:
            offline.update(st, vecs[good_idx], 2.5, None, None)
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

    from play_runtime.vision_score_scene import Scene
    observed=Scene("town",inventory_closed=True,life=1.,signals=("life_confirmed",))
    for step in range(60):
        t = 10.0 + step * 2.0
        offer = run.offer(f_hub, captured=t, zone="G_Endgame_Town:1", kind="town", atlas=False, scene=observed, bound=bound)
        assert offer is not None and offer.offered>1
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


def test_v11515_anchor_resnapshots_at_freeze_boundary_and_preserves_replay_bootstrap(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy

    pol = ScorePolicy(tmp_path / "anchor", 3, 3, seed=5, hidden_dim=64)
    s = np.array([0.8, -0.4, 0.2], np.float32)
    a = np.eye(3, dtype=np.float32)

    for _ in range(100):
        pol.update(s, a[0], 2.0, None, None, online=True)

    learned_weights_at_99 = pol.weights.copy()
    assert float(np.max(np.abs(learned_weights_at_99))) > 0.5
    val_at_100 = float(pol.values(s, a)[0])

    for _ in range(25):
        pol.update(s, a[1], -0.5, s, a, online=True)

    np.testing.assert_allclose(pol._anchor_weights, learned_weights_at_99, atol=1e-6)
    assert float(pol.values(s, a)[0]) > val_at_100 * 0.7

    pol2 = ScorePolicy(tmp_path / "boot", 3, 3, seed=11)
    s0 = np.array([0.5, 0.5, 0.0], np.float32)
    s1 = np.array([-0.5, 0.5, 0.0], np.float32)
    pol2.update(s1, a[2], 3.0, None, None)
    for _ in range(12):
        pol2.update(s0, a[0], 0.0, s1, a)
    pol2.updates = 200
    seen_boot = []
    orig_train = pol2._train

    def capture_train(rows, **kwargs):
        seen_boot.append(kwargs.get("bootstrap"))
        return orig_train(rows, **kwargs)

    pol2._train = capture_train
    pol2.update(s0, a[1], 0.0, s1, a, online=True)
    assert len(seen_boot) == 1
    boot_flags = seen_boot[0]
    assert isinstance(boot_flags, list)
    assert boot_flags[0] is False
    assert any(flag is True for flag in boot_flags[1:])


def test_v11515_expedition_treats_hub_and_town_move_aliases_as_hub(tmp_path):
    from play_runtime.vision_expedition import Expedition

    for alias in ("hub", "town_move"):
        book = Expedition(tmp_path / alias)
        book.private_hub = "HideoutShrine:1"
        book.seen.add("MapAlias:1")
        book.cleared.add("MapAlias:1")
        book.last_clear = "MapAlias:1"
        book.zone = "MapAlias:1"
        book.kind = "combat"

        rew = book.observe("HideoutShrine:1", alias, False, 0, ("voluntary_return",))
        assert "MapAlias:1" in book.returned
        assert rew.get("return") == 2.0


def test_v11515_endgame_town_as_hideout_kind_with_existing_private_hub_tracks_arrival_and_cycles(tmp_path):
    from play_runtime.vision_expedition import Expedition

    for hub_kind in ("hideout", "hub", "town_move", "town"):
        book = Expedition(tmp_path / f"eg_{hub_kind}")
        book.private_hub = "HideoutFelled:1"
        book.seen.add("MapDone:1")
        book.cleared.add("MapDone:1")
        book.last_clear = "MapDone:1"
        book.zone = "MapDone:1"
        book.kind = "combat"

        rew_ret = book.observe("G_Endgame_Town:1", hub_kind, False, 0, ("voluntary_return",))
        assert "MapDone:1" in book.returned
        assert rew_ret.get("return") == 2.0
        assert book.private_hub == "HideoutFelled:1"

        rew_ent = book.observe("MapNext:2", "combat", True, 0, ("pure_telemetry", "portal_entry", "activation_entry"))
        assert "MapNext:2" in book.play_seconds
        assert book.cycles == 1
        assert rew_ent.get("cycle") == 3.0

    act_book = Expedition(tmp_path / "act_town")
    act_book.private_hub = "HideoutFelled:1"
    act_book.zone = "MapDone:1"
    act_book.kind = "combat"
    assert not act_book._matches_hub("town", "Clearfell_Encampment:1")
    assert not act_book._matches_hub("hideout", "Clearfell_Encampment:1")


def test_v11515_endgame_town_does_not_claim_private_hub_and_frozen_terminal_keeps_encoder(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun

    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    run = ScoreRun(tmp_path / "hub_guard", None, "v11515-hub-guard")
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p_town = run.offer(frame, captured=10.0, zone="G_Endgame_Town:1", kind="hideout", atlas=False, bound=bound)
    assert p_town is not None
    assert run.book.private_hub == ""
    run.ack(p_town, True, 10.1)

    p_hide = run.offer(frame, captured=12.0, zone="HideoutFelled:1", kind="hideout", atlas=False, bound=bound)
    assert p_hide is not None
    assert run.book.private_hub == "HideoutFelled:1"
    run.close()

    pol = ScorePolicy(tmp_path / "term_freeze", 3, 3, seed=7)
    s0 = np.array([0.7, -0.2, 0.3], np.float32)
    s1 = np.array([-0.3, 0.8, 0.1], np.float32)
    a = np.eye(3, dtype=np.float32)
    for _ in range(105):
        pol.update(s0, a[0], 1.0, s1, a)
    assert pol._anchored_frozen is False
    enc_before = pol.encoder.copy()

    seen_rows = []
    orig_train = pol._train

    def capture(rows, **kwargs):
        seen_rows.append((len(rows), kwargs.get("bootstrap")))
        return orig_train(rows, **kwargs)

    pol._train = capture
    pol.update(s0, a[1], 0.2, s1, a, online=True)
    assert pol._anchored_frozen is True
    assert len(seen_rows[-1][1]) == len(pol.replay) + 1 or seen_rows[-1][0] <= 12
    assert seen_rows[-1][1][0] is False
    np.testing.assert_allclose(pol.encoder, enc_before, atol=1e-6)

    pol.update(s1, a[2], -5.0, None, None, online=True)
    pol.learn_terminal()
    np.testing.assert_allclose(pol.encoder, enc_before, atol=1e-6)


def test_v11515_online_replay_beyond_128_records_latest_for_terminal_and_credit_and_public_endgame_helper(tmp_path):
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_score_policy import ScorePolicy

    assert Expedition.is_endgame_town("G_Endgame_Town:1") is True
    assert Expedition.is_endgame_town("Clearfell_Encampment:1") is False

    pol = ScorePolicy(tmp_path / "replay128", 3, 3, seed=13)
    s0 = np.array([0.6, 0.2, -0.4], np.float32)
    s1 = np.array([-0.4, 0.7, 0.1], np.float32)
    s2 = np.array([0.1, -0.8, 0.5], np.float32)
    a = np.eye(3, dtype=np.float32)

    for _ in range(140):
        pol.update(s0, a[0], 0.5, s1, a)
    assert len(pol.replay) == 140
    enc_frozen = pol.encoder.copy()

    pol.update(s0, a[1], 0.1, s1, a, online=True)
    assert len(pol.replay) == 141
    ref_x, ref_a = pol.replay[-1][:2]
    assert np.array_equal(ref_x, s0) and np.array_equal(ref_a, a[1])
    assert pol.credit(ref_x, ref_a, 1.2) is True
    assert pol.replay[-1][2] == pytest.approx(1.3)

    pol.update(s1, a[2], 0.0, s2, a, online=True)
    assert len(pol.replay) == 142
    term_x, term_a = pol.replay[-1][:2]
    assert np.array_equal(term_x, s1) and np.array_equal(term_a, a[2])
    assert pol.correct_terminal(term_x, term_a, -12.0) is True
    assert pol.replay[-1][2] == pytest.approx(-12.0)
    assert pol.learn_terminal() >= 1
    np.testing.assert_allclose(pol.encoder, enc_frozen, atol=1e-6)

