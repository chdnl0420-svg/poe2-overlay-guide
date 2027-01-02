from pathlib import Path

import numpy as np


def test_v11505_open_atlas_tree_removed_from_pure_options_and_dims_preserved():
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM, pure_options

    assert STATE_DIM == 1440
    assert ACTION_DIM == 256
    bound = {"move_up": "w", "move_right": "d", "mouse_right": "Ice_Shot", "dodge": "space", "flask": "1"}
    for zk in ("hideout", "field", "other", "vendor"):
        opts = pure_options(bound, atlas_bound=True, zone_kind=zk)
        assert not any(o.label == "open_atlas_tree" for o in opts)
        assert any(o.kind == "panel" and o.label == "open_tab_map" for o in opts)
        if zk == "field":
            assert not any(o.label in ("open_market", "waystone_search") for o in opts)
        else:
            assert any(o.kind == "panel" and o.label == "open_market" for o in opts)
            assert any(o.kind == "market_text" and o.label == "waystone_search" for o in opts)


def test_v11505_progress_memory_3bits_encoded_in_state_and_reward_net_vec():
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import Option, encode_visual_state, reward_net_action_vec

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    base_st = encode_visual_state(frame, None, zone_kind="hideout")
    dead_st = encode_visual_state(frame, None, zone_kind="hideout", dead_hideout_portal=True)
    clr_st = encode_visual_state(frame, None, zone_kind="field", map_cleared=True)
    ovt_st = encode_visual_state(frame, None, zone_kind="field", map_overtime=True)

    assert base_st.shape == (1440,)
    assert base_st[1426] == 0.0 and base_st[1438] == 0.0 and base_st[1439] == 0.0
    assert dead_st[1426] == 1.0 and dead_st[1438] == 0.0 and dead_st[1439] == 0.0
    assert clr_st[1426] == 0.0 and clr_st[1438] == 1.0 and clr_st[1439] == 0.0
    assert ovt_st[1426] == 0.0 and ovt_st[1438] == 0.0 and ovt_st[1439] == 1.0

    opt = Option("click", point=(480, 288), duration=0.45)
    base_vec = reward_net_action_vec(frame, opt)
    dead_vec = reward_net_action_vec(frame, opt, dead_hideout_portal=True)
    clr_vec = reward_net_action_vec(frame, opt, map_cleared=True)
    ovt_vec = reward_net_action_vec(frame, opt, map_overtime=True)

    assert base_vec.shape == (56,)
    assert base_vec[53] == 0.0 and base_vec[54] == 0.0 and base_vec[55] == 0.0
    assert dead_vec[53] == 1.0 and clr_vec[54] == 1.0 and ovt_vec[55] == 1.0

    full_in = build_vec_in(dead_vec, "hideout")
    assert full_in.shape == (64,)
    assert full_in[53] == 1.0 and full_in[54] == 0.0 and full_in[55] == 0.0


def test_v11505_score_run_progress_sensors_passed_and_dead_portal_audited(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    calls = []
    audits = []

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            calls.append((act_vec.copy(), zk))
            return 0.25, 0.1, np.zeros(64, dtype=np.float32)

    monkeypatch.setattr(
        "play_runtime.vision_score_run.enqueue_audit_sample",
        lambda audit_dir, bf, af, vec, score, unc, meta: audits.append(dict(meta)),
    )

    from play_runtime.vision_score_scene import Scene
    run = ScoreRun(tmp_path, None, "v11505-progress")
    monkeypatch.setattr(run, "observe_choices", lambda frame, kind, *args: Scene(
        "field" if kind == "combat" else kind, inventory_closed=True))
    run.reward_net = FakeNet()
    run.book.private_hub = "HideoutShrine:1"
    run.book.seen.add("Map_A:1")
    run.book.cleared.add("Map_A:1")
    run.book.returned.add("Map_A:1")
    run.book.last_clear = "Map_A:1"
    run._audit_counter = 24

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}
    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[1426] == 1.0 and p1.state[1438] == 0.0 and p1.state[1439] == 0.0
    run.ack(p1, True, 10.1)

    p2 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert len(calls) == 1
    act_vec, zk = calls[0]
    assert zk == "hideout"
    assert act_vec[53] == 1.0 and act_vec[54] == 0.0 and act_vec[55] == 0.0
    assert list(run.last_rewards.keys()) == ["reward_net"]
    run.wait_audits()
    assert audits and audits[-1]["dead_hideout_portal"] is True
    run.ack(p2, True, 12.1)

    run.book.unfinished = "Map_Fresh:4"
    run.book.seen.add("Map_Fresh:4")
    p_live = run.offer(frame, captured=13.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_live.state[1426] == 0.0
    run.ack(p_live, True, 13.1)

    run.book.last_clear = ""
    run.book.unfinished = "Map_B:2"
    run.book.seen.add("Map_B:2")
    run.book.overtime_zones.add("Map_B:2")
    run.book.overtime_return = "Map_B:2"
    p3 = run.offer(frame, captured=14.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[1426] == 1.0
    run.ack(p3, True, 14.1)

    p4 = run.offer(frame, captured=16.0, zone="Map_B:2", kind="combat", atlas=True, bound=bound)
    assert p4.state[1426] == 0.0 and p4.state[1438] == 0.0 and p4.state[1439] == 1.0
    run.ack(p4, True, 16.1)

    run.book.cleared.add("Map_C:3")
    run.book.unfinished = ""
    p5 = run.offer(frame, captured=18.0, zone="Map_C:3", kind="combat", atlas=True, bound=bound)
    assert p5.state[1426] == 0.0 and p5.state[1438] == 1.0 and p5.state[1439] == 0.0


def test_v11505_repeat_streak_triggers_audit_and_records_meta(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene, guided_options

    audits = []

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            return 0.35, 0.05, np.zeros(64, dtype=np.float32)

    monkeypatch.setattr(
        "play_runtime.vision_score_run.enqueue_audit_sample",
        lambda audit_dir, bf, af, vec, score, unc, meta: audits.append(dict(meta)),
    )

    run = ScoreRun(tmp_path, None, "v11505-repeat")
    run.reward_net = FakeNet()
    bound = {"move_up": "w", "flask": "1"}
    hub = Scene("hideout", inventory_closed=True)
    field = Scene("field", inventory_closed=True)
    monkeypatch.setattr(run, "observe_choices", lambda frame, kind, *args: field if kind == "combat" else hub)
    opts = guided_options(hub, bound)
    wait_idx = next(i for i, o in enumerate(opts) if o.kind == "wait")
    move_idx = next(i for i, o in enumerate(opts) if o.kind == "play" and o.keys == ("move_up",))
    chosen_idx = [wait_idx]
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors: chosen_idx[0])

    def mk_frame(step_idx):
        arr = np.full((576, 960, 3), 24, dtype=np.uint8)
        arr[200:360, 300:600] = (int((step_idx * 53) % 180) + 40)
        return arr

    t = 100.0
    for step in range(4):
        prop = run.offer(mk_frame(step), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
        run.ack(prop, True, t + 0.05)
        t += 1.0

    run.wait_audits()
    assert len(audits) == 0
    prop = run.offer(mk_frame(4), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.wait_audits()
    assert len(audits) == 1
    assert audits[-1]["action"] == "wait"
    assert audits[-1]["repeat_streak"] == 4
    assert list(run.last_rewards.keys()) == ["reward_net"]

    run.ack(prop, True, t + 0.05)
    t += 1.0
    prop5 = run.offer(mk_frame(5), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.wait_audits()
    assert len(audits) == 1
    assert run._repeat_streak == 5

    run.ack(prop5, True, t + 0.05)
    t += 1.0
    prop6 = run.offer(mk_frame(6), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.ack(prop6, True, t + 0.05)
    t += 1.0
    prop7 = run.offer(mk_frame(7), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.ack(prop7, True, t + 0.05)
    t += 1.0
    chosen_idx[0] = move_idx
    prop8 = run.offer(mk_frame(8), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.wait_audits()
    assert len(audits) == 2
    assert audits[-1]["repeat_streak"] == 8

    run.ack(prop8, True, t + 0.05)
    t += 1.0
    prop_z = run.offer(mk_frame(9), captured=t, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run._repeat_streak == 1
    run.ack(prop_z, True, t + 0.05)
    t += 1.0
    move_field_idx = next(
        i for i, o in enumerate(guided_options(field, bound))
        if o.kind == "play" and o.keys == ("move_up",)
    )
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors: move_field_idx)
    prop_field = run.offer(mk_frame(10), captured=t, zone="Map_Z:9", kind="combat", atlas=True, bound=bound)
    run.ack(prop_field, True, t + 0.05)
    assert run._repeat_streak == 1
    run.wait_audits()
    assert len(audits) == 2


def test_v11505_bundled_checkpoint_migrates_to_current_layout(tmp_path):
    import shutil
    from play_runtime.vision_score_run import ScoreRun

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    if not src.is_file():
        return
    dst_dir = tmp_path / "score_rl"
    dst_dir.mkdir(parents=True)
    shutil.copy2(src, dst_dir / "score_policy_v1.npz")
    run = ScoreRun(tmp_path, None, "v11505-compat")
    before_updates = run.policy.updates
    assert (run.policy.state_dim, run.policy.action_dim) == (1440, 256)
    if before_updates == 0:
        assert list((dst_dir).glob("score_policy_v1.legacy_384x48*.bak"))
    else:
        assert before_updates > 0

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            return 0.1, 0.1, np.zeros(64, dtype=np.float32)

    run.reward_net = FakeNet()
    run.book.private_hub = "HideoutShrine:1"
    run.book.last_clear = "Map_A:1"
    run.book.cleared.add("Map_A:1")
    run.book.returned.add("Map_A:1")
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}
    from play_runtime.vision_score_scene import Scene
    observed=Scene("hideout",inventory_closed=True,life=1.,signals=("life_confirmed",))
    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert p1 is not None and p1.offered>1
    assert np.isfinite(p1.state).all() and p1.state[1426] == 1.0
    run.ack(p1, True, 10.1)
    p2 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert run.policy.updates == before_updates + 1
    assert p2 is not None
