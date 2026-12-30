import numpy as np
import pytest

from play_runtime.vision_score_policy import ScorePolicy


def test_only_frozen_visual_features_no_demo_predictions_are_exposed(monkeypatch):
    from play_runtime.vision_bridge import Predictor
    worker = object.__new__(Predictor)
    def fake(payload):
        assert payload[:1] == b"E"
        frame = np.frombuffer(payload[1:], np.uint8).reshape(576, 960, 3)
        assert not frame[245:, :435].any()
        assert frame[100, 200].all()
        return [0.1] * 96
    monkeypatch.setattr(worker, "_request", fake)
    assert len(worker.encode(np.ones((576, 960, 3), np.uint8))) == 96
    monkeypatch.setattr(worker, "_request", lambda data: [float("nan")] * 96)
    with pytest.raises(ValueError):
        worker.encode(np.ones((576, 960, 3), np.uint8))


def inputs():
    return np.array([.45, -.3, .1], np.float32), np.eye(3, dtype=np.float32)


def test_observed_field_scores_keep_distinct_durations_and_reverse_without_changing_options(tmp_path):
    from play_runtime.vision_score_policy import InterfaceValue
    for sign in (-1,1):
        memory=InterfaceValue(None)
        for i,duration in enumerate((.58,2.2)):
            row=dict(source="score_policy",screen="field",signals=["tab_map_visible"],labels=["button"],
                     event="decision",session="map",action="click/button",ack=True,captured=i,
                     bars=[],duration=duration)
            memory.observe(row)
            memory.observe(dict(row,event="result",scores={"delay":-.05}))
            memory.observe(dict(row,event="delayed_result",scores={"portal_visible":sign*(2*i-1)*.35}))
        ids=[("click/button",.58),("click/button",2.2),("wait",.58)]
        values,_=memory.estimate("field",["tab_map_visible"],["button"],ids)
        assert values[2]==0 and sign*(values[1]-values[0])>0
        assert memory.estimate("field",["tab_map_visible"],["ring"],ids)==()


def test_ui_outcome_memory_only_matches_confirmed_choices_in_same_context(tmp_path):
    from play_runtime.vision_score_policy import InterfaceValue
    import json
    path=tmp_path/"decisions.jsonl"
    names=("click/close","transfer/stone","hover/unread","wait")
    labels=["close","unread","stone"]
    signals=["stock","personal","bag_unmarked"]
    def event(i,name,phase,score=None,ok=True):
        return dict(ack=ok,source="score_policy",event=phase,session="trial",captured=i,
                    screen="stash",signals=signals,labels=labels,action=name,scores=score or {})
    records=[]
    for i,name in enumerate(names):
        records.append(event(i,name,"decision"))
        if name=="transfer/stone":
            records.append(event(i,name,"delayed_result",{"supplied":1.}))
        else:
            records.append(event(i,name,"result",{"delay":-.04}))
    records.extend([records[3],event(6,names[0],"decision",ok=False),event(6,names[0],"result",{"supplied":3.}),
                    event(7,names[0],"delayed_result",{"supplied":4.})])
    path.with_suffix(".previous.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records[:3]))
    path.write_text("".join(json.dumps(r)+"\n" for r in records[3:]))
    memory=InterfaceValue(path)
    values,weight=memory.estimate("stash",signals,labels+["unread"],names)
    assert np.argmax(values)==1 and 0<weight<.5
    assert memory.estimate("atlas",signals,labels,names)==()
    assert memory.estimate("stash",["stock"],labels,names)==()
    assert memory.estimate("stash",signals,["close","unread"],names)==()
    assert memory.estimate("field",signals,labels,names)==()
    p=ScorePolicy(tmp_path,3,4,seed=4)
    p.weights[-1]=[1.,0.,2.,1.]
    x=np.zeros(3,np.float32)
    a=np.eye(4,dtype=np.float32)
    base=p.probabilities(x,a)
    after=p.probabilities(x,a,values,weight)
    assert after[1]>base[1]+.06 and np.all(after>=.5*base)
    for i in range(8,20):
        memory.observe(event(i,names[1],"decision"))
        memory.observe(event(i,names[1],"result",{"lost_stage":-.6}))
    v2,w2=memory.estimate("stash",signals,labels,names)
    assert p.probabilities(x,a,v2,w2)[1]<after[1]


def test_combat_credit_for_aim_direction_reverses_with_measured_score(tmp_path):
    from play_runtime.vision_score_policy import CombatValue
    for sign in (1,-1):
        m=CombatValue(tmp_path/"decisions.jsonl")
        names=["move_up+mouse_right","move_up+mouse_right"]
        for n in range(30):
            for i,key in enumerate(names):
                m.observe(dict(source="score_policy",event="result",ack=True,session="run",
                               captured=n*2+i,screen="field",bars=[[420,245,66]],action=key,
                               aim_relation="projected" if i else "",scores={"life":sign*(2*i-1)*.25}))
        a,b=m.values(names,aligned=[False,True])
        assert sign*(b-a)>.6
        assert m.samples==60


def test_short_term_advantage_cannot_erase_long_term_policy(tmp_path):
    state, actions = inputs()
    p = ScorePolicy(tmp_path, 3, 3, seed=8)
    baseline = p.probabilities(state, actions)
    biased = p.probabilities(state, actions, np.array([1., -1., 0.]))
    assert biased[0] > baseline[0] > biased[1]
    assert np.all(biased >= baseline * .5)
    assert np.isclose(biased.sum(), 1.)
    np.testing.assert_allclose(p.probabilities(state, actions), baseline)


def test_larger_death_penalty_has_a_stronger_effect_on_the_policy(tmp_path):
    state,actions=inputs()
    values=[]
    for penalty in (-4.,-12.):
        policy=ScorePolicy(tmp_path,3,3,seed=33)
        policy.update(state,actions[0],penalty,None,None)
        assert policy.replay[-1][2]==penalty
        values.append(policy.probabilities(state,actions)[0])
    assert values[1]<values[0]


def test_only_outcome_rewards_change_likelihood_in_same_scene(tmp_path):
    s, a = inputs()
    policies = [ScorePolicy(tmp_path / k, 3, 3, seed=8) for k in ['plus', 'minus', 'none']]
    initial = policies[0].probabilities(s, a)
    for policy, reward in zip(policies, [1., -1., 0.]):
        for _ in range(24):
            policy.update(s, a[1], reward, None, None)
    plus, minus, none = [p.probabilities(s, a) for p in policies]
    assert plus[1] > initial[1] + .3
    assert minus[1] < initial[1] - .15
    np.testing.assert_allclose(none, initial)
    np.testing.assert_allclose(plus[[2, 0, 1]], policies[0].probabilities(s, a[[2, 0, 1]]), rtol=1e-5)


def test_learning_persists_restarts_and_rejects_incompatible_state(tmp_path):
    s, a = inputs()
    policy = ScorePolicy(tmp_path, 3, 3, seed=32)
    for _ in range(12):
        policy.update(s, a[0], 1., s, a)
    policy.save()
    restored = ScorePolicy(tmp_path, 3, 3, seed=9)
    assert restored.updates == policy.updates
    np.testing.assert_allclose(restored.probabilities(s, a), policy.probabilities(s, a))
    assert len(restored.replay) == len(policy.replay)
    with pytest.raises(ValueError):
        ScorePolicy(tmp_path, 4, 3)


def test_bad_rewards_and_stale_data_cannot_train(tmp_path):
    s, a = inputs()
    policy = ScorePolicy(tmp_path, 3, 3, seed=7)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            policy.update(s, a[0], invalid, None, None)
    assert not policy.updates and not policy.replay
    assert 0 <= policy.choose(s, a) < len(a)


def test_visual_context_changes_best_action_and_propagates_delayed_reward(tmp_path):
    s, a = inputs()
    policy = ScorePolicy(tmp_path, 3, 3, seed=4)
    for _ in range(110):
        policy.update(s, a[0], 0., -s, a)
        policy.update(s, a[1], -.3, None, None)
        policy.update(-s, a[0], -.5, None, None)
        policy.update(-s, a[1], 1., None, None)
    assert policy.values(s, a)[0] > .35
    assert np.argmax(policy.values(s, a[:2])) == 0
    assert np.argmax(policy.values(-s, a[:2])) == 1


def test_more_aim_points_do_not_automatically_give_an_action_more_probability(tmp_path):
    policy = ScorePolicy(tmp_path, 3, 3, seed=4, group_by=lambda rows: rows[:, :2])
    s, _ = inputs()
    options = np.array([[1,0,0],[0,1,1],[0,1,.8],[0,1,.4]],np.float32)
    before = policy.probabilities(s,options)
    assert before[0] == pytest.approx(.5)
    assert sum(before[1:]) == pytest.approx(.5)
    for _ in range(16):
        policy.update(s,options[1],1.,None,None)
    after = policy.probabilities(s,options)
    assert after[1] > after[2] > after[3] and sum(after[1:]) > sum(before[1:])


def test_adding_observation_dimensions_retains_weights_and_old_experiences(tmp_path):
    s, a = inputs()
    original = ScorePolicy(tmp_path, 3, 3, seed=11)
    original.update(s,a[0],.7,s,a)
    original.save()
    grown = ScorePolicy(tmp_path, 6, 3, seed=1, previous_dim=3)
    assert grown.updates == 1
    np.testing.assert_allclose(grown.values(np.r_[s,[0.,0.,0.]],a), original.values(s,a), atol=1.e-6)
    assert grown.replay[0][0].shape == grown.replay[0][3].shape == (6,)
    assert not grown.replay[0][0][-3:].any()
    grown.save()
    again = ScorePolicy(tmp_path,6,3,previous_dim=3)
    np.testing.assert_allclose(again.weights,grown.weights)
    with pytest.raises(ValueError):
        ScorePolicy(tmp_path,9,3,previous_dim=4)


def test_zero_score_motion_and_old_distance_records_cannot_steer_the_policy(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from types import SimpleNamespace
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    run=ScoreRun(tmp_path,SimpleNamespace(),"no_distance")
    p=run.policy
    x=np.zeros(p.state_dim,np.float32)
    x[-3:]=1.,.8,0.
    y=x.copy()
    y[-2]=.6
    actions=np.zeros((2,p.action_dim),np.float32)
    actions[0,5]=actions[1,6]=1.
    actions[:,-5]=.29
    for _ in range(40):
        p.update(x,actions[0],0.,y,actions)
        p.update(x,actions[1],0.,x,actions)
    np.testing.assert_allclose(p.probabilities(x,actions),[.5,.5],atol=1e-6)
    run.close()
    with np.load(p.path,allow_pickle=False) as saved:
        baseline=dict(saved)
    baseline.update(gram=np.eye(12),cross=np.ones(12),samples=800,timed=True)
    np.savez(p.path,**baseline)
    resumed=ScoreRun(tmp_path,SimpleNamespace(),"legacy")
    assert resumed.policy.updates==80
    np.testing.assert_allclose(resumed.policy.probabilities(x,actions),[.5,.5],atol=1e-6)
    resumed.close()
    with np.load(p.path,allow_pickle=False) as saved:
        assert {"gram","cross","samples","timed"}.isdisjoint(saved.files)


def test_new_aim_measurement_starts_neutral_and_does_not_change_saved_actions(tmp_path):
    x,a=inputs()
    original=ScorePolicy(tmp_path,3,3,seed=12)
    original.update(x,a[0],.75,x,a)
    original.save()
    wider=ScorePolicy(tmp_path,3,4,previous_action_dim=3)
    padded=np.pad(a,((0,0),(0,1)))
    np.testing.assert_allclose(original.values(x,a),wider.values(x,padded))
    np.testing.assert_array_equal(wider.replay[-1][4],padded)
    np.testing.assert_array_equal(wider.replay[-1][1],padded[0])
    assert not wider.weights[:,-1].any()
    paired=np.stack([padded[0],padded[0]])
    paired[1,-1]=1.
    np.testing.assert_allclose(wider.probabilities(x,paired),[.5,.5])
    for _ in range(8):
        wider.update(x,paired[1],.6,None,None)
    assert wider.probabilities(x,paired)[1]>.5
    wider.save()
    again=ScorePolicy(tmp_path,3,4,previous_action_dim=3)
    np.testing.assert_array_equal(again.weights,wider.weights)
    with pytest.raises(ValueError):
        ScorePolicy(tmp_path,3,6,previous_action_dim=5)


def test_movement_direction_follows_reward_and_reverses_when_reward_reverses(tmp_path):
    x=np.array([1.,.91,-.73],np.float32)
    a=np.eye(4,dtype=np.float32)
    for sign in (1,-1):
        p=ScorePolicy(tmp_path/str(sign),3,4,seed=4)
        for _ in range(12):
            p.update(x,a[0],sign*.6,None,None)
            p.update(x,a[1],-sign*.6,None,None)
        assert (p.values(x,a)[0]-p.values(x,a)[1])*sign>0


def test_combat_sampler_always_receives_normalized_probabilities(tmp_path):
    from play_runtime.vision_score_scene import LEGACY_ACTION_DIM, action_groups, Scene, features, options
    scene=Scene("field",bars=((454,192,23),(510,250,60)))
    pool=options(scene,("move_up","move_down","move_left","move_right","skill_6","skill_8","mouse_right","flask","dodge"))
    x,a=features(np.zeros((576,960,3),np.uint8),scene,pool,[.06]*96,None)
    policy=ScorePolicy(tmp_path,len(x),LEGACY_ACTION_DIM,group_by=action_groups,seed=17)
    for _ in range(16):
        policy.weights[:]=policy.rng.normal(0,.3,policy.weights.shape)
        adv=policy.rng.uniform(-.25,.25,len(a)).astype(np.float32)
        distribution=policy.probabilities(x,a,adv)
        assert abs(float(distribution.sum())-1)<1.e-12
        assert 0<=policy.choose(x,a,adv)<len(a)


def test_aim_uses_same_learned_score_as_other_actions_without_weapon_override(tmp_path):
    from play_runtime.vision_score_policy import CombatValue
    p=ScorePolicy(tmp_path,3,3,seed=11)
    x,a=inputs()
    seen=[]
    p.rng=type("Capture",(),{"choice":lambda self,n,p:seen.append(p.copy()) or 0})()
    for advantage in (np.zeros(3), np.array([.3,-.3,0.]), np.array([-.3,.3,0.])):
        p.choose(x,a,advantage)
        np.testing.assert_allclose(seen[-1],p.probabilities(x,a,advantage))
    assert not hasattr(CombatValue,"bow_aim_probabilities")
    assert seen[1][0]>seen[1][1] and seen[2][1]>seen[2][0]


def test_multistep_outcome_updates_preceding_actions_without_crossing_a_gap_or_replaying_reward(tmp_path):
    a=np.eye(4,dtype=np.float32)
    s=np.array([.8,.1,.4],np.float32)
    n=np.array([.7,.1,.6],np.float32)
    for score in (-12.,5.):
        p=ScorePolicy(tmp_path/str(score),3,4,seed=29)
        p.update(s,a[0],0.,-n,a)
        p.update(s,a[1],0.,n,a)
        p.update(n,a[2],score,None,None)
        before=p.values(s,a)
        assert p.learn_terminal()==1
        after=p.values(s,a)
        assert (after[1]-before[1])*score>0
        assert after[0]==before[0]
        assert p.updates==3 and len(p.replay)==3 and sum(t[2] for t in p.replay)==score
        assert p.learn_terminal()==0
        p.update(s,a[1],0.,n,a)
        assert p.learn_terminal()==0
        p.save()
        fresh=ScorePolicy(tmp_path/str(score),3,4,seed=29)
        fresh.update(n,a[2],score,None,None)
        assert fresh.learn_terminal()==0


def test_dedicated_panel_and_supply_columns_restore_legacy_checkpoints_and_reverse_preference(tmp_path):
    from play_runtime.vision_score_scene import (
        LEGACY_ACTION_DIM as LEG_ACT,
        LEGACY_STATE_DIM as LEG_ST,
        PRE_BAR_ACTION_DIM,
        PRE_MAP_STATE_DIM,
        TARGET_SLICE,
        Scene,
        Target,
        action_groups,
        features,
        options,
    )

    assert PRE_BAR_ACTION_DIM == 42
    assert LEG_ST == 193
    assert LEG_ACT == 56

    frame = np.zeros((576, 960, 3), np.uint8)
    hub = Scene(
        "hideout",
        (Target("device", (420, 220)), Target("supply_vendor", (748, 174))),
        inventory_closed=True,
        signals=("atlas_check_available", "supply_seek_vendor"),
    )
    hub_opts = options(hub, ())
    state, mat = features(frame, hub, hub_opts, [.05] * 96, None)
    assert mat.shape[1] == 56
    open_idx = next(i for i, o in enumerate(hub_opts) if o.label == "open_atlas_tree")
    vendor_idx = next(i for i, o in enumerate(hub_opts) if o.label == "supply_vendor" and o.duration == .58)
    device_idx = next(i for i, o in enumerate(hub_opts) if o.label == "device" and o.duration == .58)
    wait_idx = next(i for i, o in enumerate(hub_opts) if o.kind == "wait")

    assert mat[open_idx, 43] == 1. and not mat[open_idx, 44:49].any()
    assert mat[vendor_idx, 45] == 1.
    groups = action_groups(mat)
    assert not np.array_equal(groups[open_idx], groups[wait_idx])
    assert not np.array_equal(groups[vendor_idx], groups[device_idx])

    tree_scene = Scene("atlas_tree", (Target("atlas_allocate", (400, 210)),), signals=("atlas_close_ready",))
    tree_opts = options(tree_scene, ())
    _, tree_mat = features(frame, tree_scene, tree_opts, [.05] * 96, None)
    close_tree_idx = next(i for i, o in enumerate(tree_opts) if o.label == "close_atlas_tree")
    alloc_idx = next(i for i, o in enumerate(tree_opts) if o.label == "atlas_allocate" and o.duration == .58)
    assert tree_mat[close_tree_idx, 44] == 1.
    assert tree_mat[alloc_idx, 48] == 1.

    dialog_scene = Scene("vendor_dialog", (Target("supply_shop", (520, 500)),))
    dialog_opts = options(dialog_scene, ())
    _, dialog_mat = features(frame, dialog_scene, dialog_opts, [.05] * 96, None)
    shop_idx = next(i for i, o in enumerate(dialog_opts) if o.label == "supply_shop" and o.duration == .58)
    assert dialog_mat[shop_idx, 46] == 1.

    vendor_scene = Scene("vendor", (Target("buy_t1", (188, 161)),))
    vendor_opts = options(vendor_scene, ())
    vendor_state, vendor_mat = features(frame, vendor_scene, vendor_opts, [.05] * 96, None)
    buy_idx = next(i for i, o in enumerate(vendor_opts) if o.label == "buy_t1")
    assert vendor_mat[buy_idx, 47] == 1.

    for legacy_dim in (42, 43, 49):
        root = tmp_path / f"legacy_{legacy_dim}"
        rl_dir = root / "score_rl"
        legacy = ScorePolicy(rl_dir, LEG_ST, legacy_dim, seed=21)
        legacy_actions = mat[:, :legacy_dim]
        legacy.update(state, legacy_actions[device_idx], .8, state, legacy_actions)
        legacy.save()
        expected_vals = legacy.values(state, legacy_actions)

        resumed = ScorePolicy(
            rl_dir, LEG_ST, LEG_ACT, group_by=action_groups, targets=TARGET_SLICE,
            previous_dim=(PRE_MAP_STATE_DIM, PRE_MAP_STATE_DIM + 19, 191),
            previous_action_dim=(PRE_BAR_ACTION_DIM, PRE_BAR_ACTION_DIM + 1, 49, 50),
        )
        assert resumed.updates == legacy.updates
        assert not resumed.weights[:, legacy_dim:LEG_ACT].any()
        neutral_mat = mat.copy()
        neutral_mat[:, legacy_dim:LEG_ACT] = 0.
        np.testing.assert_allclose(resumed.values(state, neutral_mat), expected_vals, atol=1e-6)
        assert resumed.replay[-1][1].shape == (LEG_ACT,)
        assert resumed.replay[-1][4].shape == (len(hub_opts), LEG_ACT)

    strict_dir = tmp_path / "strict_prev_dim"
    old_five = ScorePolicy(strict_dir, 3, 5, seed=3)
    s3 = np.array([.2, -.1, .4], np.float32)
    a5 = np.eye(5, dtype=np.float32)
    old_five.update(s3, a5[0], .5, s3, a5)
    old_five.save()
    with pytest.raises(ValueError):
        ScorePolicy(strict_dir, 3, 7, previous_action_dim=4)
    explicit_five = ScorePolicy(strict_dir, 3, 7, previous_action_dim=(4, 5))
    assert explicit_five.updates == 1

    for sign in (1., -1.):
        pol = ScorePolicy(tmp_path / f"sign_{sign}", LEG_ST, LEG_ACT, seed=15,
                          group_by=action_groups, targets=TARGET_SLICE)
        before_hub = pol.probabilities(state, mat)
        before_device_val = float(pol.values(state, mat)[device_idx])
        for _ in range(20):
            pol.update(state, mat[open_idx], sign * 1.0, None, None)
            pol.update(state, mat[vendor_idx], sign * 1.0, None, None)
            pol.update(vendor_state, vendor_mat[buy_idx], sign * 1.0, None, None)
        after_hub = pol.probabilities(state, mat)
        after_vendor = pol.probabilities(vendor_state, vendor_mat)
        assert sign * (after_hub[open_idx] - before_hub[open_idx]) > .05
        assert sign * (after_hub[vendor_idx] - before_hub[vendor_idx]) > .05
        assert abs(float(pol.values(state, mat)[device_idx]) - before_device_val) < 1e-6
        assert sign * (after_vendor[buy_idx] - .5) > .15


def test_direct_and_projected_aim_and_flask_context_and_186_upgrade_compatibility(tmp_path):
    from play_runtime.vision_score_policy import CombatValue, InterfaceValue
    from play_runtime.vision_score_scene import (
        LEGACY_ACTION_DIM as ACTION_DIM,
        EXTRA_ACTION_START,
        PRE_BAR_ACTION_DIM,
        PRE_MAP_STATE_DIM,
        LEGACY_STATE_DIM as STATE_DIM,
        Scene,
        action_groups,
        aim_relation,
        features,
        options,
    )

    frame = np.zeros((576, 960, 3), np.uint8)
    direct_scene = Scene("field", life=.6, life_lost=.4, signals=("flask_liquid",), bars=((440, 210, 50),))
    proj_scene = Scene("field", life=.6, life_lost=.4, signals=("flask_liquid",), bars=((820, 210, 50),))
    d_opts = options(direct_scene, ("mouse_right",))
    p_opts = options(proj_scene, ("mouse_right",))
    d_vec = features(frame, direct_scene, d_opts, [.05] * 96, None)[1][
        next(i for i, o in enumerate(d_opts) if aim_relation(o, direct_scene.bars) == "direct")
    ]
    p_vec = features(frame, proj_scene, p_opts, [.05] * 96, None)[1][
        next(i for i, o in enumerate(p_opts) if aim_relation(o, proj_scene.bars) == "projected")
    ]
    assert ACTION_DIM == 56
    assert d_vec[PRE_BAR_ACTION_DIM] == 1. and p_vec[PRE_BAR_ACTION_DIM] == 1.
    assert d_vec[49] != p_vec[49]

    s_liquid, _ = features(frame, Scene("field", life=.6, life_lost=.4, signals=("flask_liquid",), offset=(32, -16)), d_opts, [.05] * 96, None)
    s_empty, _ = features(frame, Scene("field", life=.6, life_lost=.4, signals=("flask_empty",), offset=(32, -16)), d_opts, [.05] * 96, None)
    s_no_loss, _ = features(frame, Scene("field", life=.6, life_lost=0., signals=("flask_liquid",), offset=(32, -16)), d_opts, [.05] * 96, None)
    assert STATE_DIM == 193
    assert not np.array_equal(s_liquid, s_empty)
    assert not np.array_equal(s_liquid, s_no_loss)
    np.testing.assert_array_equal(s_liquid[-3:], s_empty[-3:])

    combat_val = CombatValue(None)
    for idx in range(12):
        combat_val.observe(dict(source="score_policy", event="result", ack=True, session="s", captured=float(idx),
                                screen="field", bars=[[440, 210, 50]], action="mouse_right",
                                aim_relation="direct", scores={"damage": 0.5}))
        combat_val.observe(dict(source="score_policy", event="result", ack=True, session="s", captured=float(100 + idx),
                                screen="field", bars=[[820, 210, 50]], action="mouse_right",
                                aim_relation="projected", scores={"damage": 0.0}))
        combat_val.observe(dict(source="score_policy", event="result", ack=True, session="s", captured=float(200 + idx),
                                screen="field", bars=[[440, 210, 50]], action="flask", life=0.96, scores={}))
        combat_val.observe(dict(source="score_policy", event="result", ack=True, session="s", captured=float(300 + idx),
                                screen="field", bars=[[440, 210, 50]], action="flask", life=0.45, scores={"life": 0.5}))
    vals_aim = combat_val.values(["mouse_right", "mouse_right"], aligned=["direct", "projected"])
    assert vals_aim[0] > vals_aim[1]
    vals_full = combat_val.values(["flask"], life=0.96)[0]
    vals_need = combat_val.values(["flask"], life=0.45)[0]
    assert vals_need > vals_full

    iv = InterfaceValue(None)
    for idx, (hp, sc_map) in enumerate(((0.95, {}), (0.45, {"life": 0.4}))):
        row = dict(source="score_policy", event="decision", ack=True, session="s", captured=float(idx + 1),
                   screen="field", signals=["flask_liquid"], labels=["button"], bars=[], duration=.58, action="flask", life=hp, scores={})
        iv.observe(row)
        iv.observe(dict(row, event="result", scores=sc_map))
    v_full, _ = iv.estimate("field", ["flask_liquid"], ["button"], [("flask", .58)], life=0.95)
    v_need, _ = iv.estimate("field", ["flask_liquid"], ["button"], [("flask", .58)], life=0.45)
    assert v_need[0] > v_full[0]

    old_dir = tmp_path / "upgrade_186"
    old_pol = ScorePolicy(old_dir, 186, 49, seed=7)
    old_x = np.r_[s_liquid[:183], s_liquid[-3:]]
    old_a = np.r_[d_vec[:49]]
    old_pol.update(old_x, old_a, .8, old_x, old_a[None, :])
    old_pol.save()
    upgraded = ScorePolicy(
        old_dir, STATE_DIM, ACTION_DIM, group_by=action_groups,
        previous_dim=PRE_MAP_STATE_DIM,
        previous_action_dim=(PRE_BAR_ACTION_DIM, PRE_BAR_ACTION_DIM + 1, 49),
    )
    assert upgraded.updates == 1
    assert upgraded.replay[0][0].shape == (STATE_DIM,)
    assert upgraded.replay[0][1].shape == (ACTION_DIM,)
    np.testing.assert_array_equal(upgraded.replay[0][0][-3:], old_x[-3:])
    padded_x = np.r_[old_x[:183], np.zeros(STATE_DIM - 186, np.float32), old_x[-3:]]
    padded_a = np.pad(old_a, (0, ACTION_DIM - 49))
    np.testing.assert_allclose(upgraded.values(padded_x, padded_a[None, :]), old_pol.values(old_x, old_a[None, :]), atol=1e-6)

    explicit = ScorePolicy(old_dir, STATE_DIM, ACTION_DIM, previous_state_dim=186, previous_action_dim=49)
    assert explicit.updates == 1


def test_credit_crosses_bootstrap_blocked_entry_without_recalibrating_blocked_row(tmp_path):
    s0, a = inputs()
    s1 = np.array([-.2, .5, -.4], np.float32)
    policy = ScorePolicy(tmp_path, 3, 3, seed=5)
    policy.update(s0, a[0], 0., s1, a)
    normal_ref = policy.replay[-1][:2]
    policy.update(s1, a[1], -1.0, None, None, bootstrap_blocked=True)
    blocked_ref = policy.replay[-1][:2]

    assert not policy.credit(*blocked_ref, .5)
    assert policy.replay[-1][2] == pytest.approx(-1.0)
    assert policy.credit(*normal_ref, .5)
    assert policy.replay[-2][2] == pytest.approx(.5)
    assert policy.replay[-1][2] == pytest.approx(-1.0)


def test_credit_stops_at_episode_trace_start_and_terminal_boundary(tmp_path):
    s0, a = inputs()
    s1 = np.array([-.2, .5, -.4], np.float32)
    s2 = np.array([.1, -.6, .3], np.float32)
    policy = ScorePolicy(tmp_path, 3, 3, seed=6)
    policy.update(s0, a[0], 0., s1, a)
    ep1_ref = policy.replay[-1][:2]
    policy.update(s1, a[1], -12.0, None, None)
    policy.update(s2, a[2], 0., s0, a)
    assert not policy.credit(*ep1_ref, .5)

    policy2 = ScorePolicy(tmp_path / "trace", 3, 3, seed=6)
    policy2.update(s0, a[0], 0., s1, a)
    old_ref = policy2.replay[-1][:2]
    policy2.update(s1, a[1], -12.0, None, None)
    policy2.learn_terminal()
    policy2.update(s2, a[2], 0., s0, a)
    ep2_ref = policy2.replay[-1][:2]
    policy2.update(s0, a[0], -1.0, None, None, bootstrap_blocked=True)
    assert not policy2.credit(*old_ref, .5)
    assert policy2.credit(*ep2_ref, .5)

    policy3 = ScorePolicy(tmp_path / "area", 3, 3, seed=6)
    policy3.update(s0, a[0], 0., s1, a)
    cross_area_ref = policy3.replay[-1][:2]
    policy3.begin_area()
    policy3.update(s2, a[2], 0., s0, a)
    assert not policy3.credit(*cross_area_ref, .5)
    assert policy3.credit(*cross_area_ref, .5, allow_cross_area=True)
    policy3.update(s0, a[0], -12.0, None, None)
    policy3.learn_terminal()
    policy3.update(s1, a[1], 0., s2, a)
    assert not policy3.credit(*cross_area_ref, .5, allow_cross_area=True)

