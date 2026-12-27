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


def test_learned_distance_values_follow_measured_results_not_a_fixed_key(tmp_path):
    from play_runtime.vision_score_policy import DistanceValue
    head = DistanceValue(slice(0,4))
    actions=np.eye(4,dtype=np.float32)
    def state(x,y):
        return np.array([1.,x/160.,y/160.],np.float32)
    np.testing.assert_allclose(head.values(state(100,0),actions),0.)
    for _ in range(40):
        for ix,dx in enumerate((24,-24)):
            for start in (-120,120):
                s, t=state(start,0),state(start+dx,0)
                head.observe(s,actions[ix],t)
    assert np.argmax(head.values(state(100,0),actions))==1
    assert np.argmax(head.values(state(-100,0),actions))==0
    assert not head.values(np.zeros(3),actions).any()
    count=head.samples
    head.observe(state(60,80),actions[0],state(-130,-110))
    head.observe(state(60,80),actions[1],np.zeros(3))
    assert head.samples==count


def test_duration_and_heading_predict_only_measured_progress_and_preserve_legacy_replay(tmp_path):
    actions=np.array([[0,1,0,0,.29],[0,1,0,0,.8],[1,0,0,0,.29],[1,0,0,0,.8]],np.float32)
    x=np.array([1.,0.,1.],np.float32)
    policy=ScorePolicy(tmp_path,3,5,movement=slice(0,4),seed=17)
    for _ in range(8):
        for start in (x,x*[1.,1.,-1.]):
            for row,change in zip(actions,(.11,.30,-.11,-.30)):
                policy.update(start,row,0.,start-[0.,0.,change],actions)
    policy.save()
    def restored():
        return ScorePolicy(tmp_path,3,5,movement=slice(0,4),duration=4)
    full=restored()
    assert full.updates==policy.updates==full.distance.samples
    np.testing.assert_array_equal(policy.weights,full.weights)
    q=full.distance.values(x,actions)
    assert q[1]>q[0]*1.9>0>q[2]*1.9>q[3]
    np.testing.assert_allclose(full.distance.values(x*.0,actions),0.)
    assert np.argmax(full.distance.values([1.,0.,-.5],actions))==3
    full.save()
    np.testing.assert_allclose(restored().distance.values(x,actions),q)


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


def test_local_progress_calibrates_repeated_failures_only_in_same_place_and_scene(tmp_path):
    p=ScorePolicy(tmp_path,5,5,movement=slice(0,4),duration=4,seed=8)
    a=np.array([[0,0,0,1,.29],[0,0,1,0,.29],[0,0,0,1,.8]],np.float32)
    x=np.array([1.,0.,1.,.7,-.15],np.float32)
    for i in range(60):
        p.update(x,a[0],0.,x-[0,0,0,.14,0],a)
    p.begin_area(2)
    initial=p.values(x,a)
    assert initial[0]>.2
    for _ in range(4):
        p.update(x,a[0],0.,x,a)
    blocked=p.values(x,a)
    assert blocked[0]<initial[0]*.3 and blocked[2]<initial[2]*.55
    assert abs(blocked[1]-initial[1])<1.e-6
    other=x.copy()
    other[:2]=[0.,1.]
    assert p.values(other,a)[0]>blocked[0]*2
    far=x.copy()
    far[-2]=1.9
    assert p.values(far,a)[0]>blocked[0]*2
    p.begin_area(2)
    assert p.values(x,a)[0]>blocked[0]*2
    assert len(p.replay)==64 and sum(row[2]for row in p.replay)==0.


def test_travel_cost_values_learn_which_input_explains_progress_not_a_key_table(tmp_path):
    a=np.array([[1,0,0,0,.29],[0,1,0,0,.29],[0,0,1,0,.29]],np.float32)
    class Measured:
        def gain(self,delta):
            return delta[1]
    x=np.array([1.,1.,.9,0.],np.float32)
    for sign in (1,-1):
        p=ScorePolicy(tmp_path,4,5,seed=7,movement=slice(0,4),duration=4)
        p.set_surface(Measured())
        np.testing.assert_allclose(p.probabilities(x,a),np.full(3,1/3),atol=1e-5)
        for _ in range(20):
            for j,d in enumerate([sign,-sign]):
                p.update(x,a[j],0.,x-[0,0,0,d*.15],a)
        p.set_surface(Measured())
        result=p.probabilities(x,a)
        assert result[int(sign<0)]>result[int(sign>0)] and result[int(sign<0)]>.5
        assert all(t[2]==0 for t in p.replay)
        p.set_surface(None)
        np.testing.assert_allclose(*p.probabilities(x,a)[:2],atol=.01)


def test_combat_sampler_always_receives_normalized_probabilities(tmp_path):
    from play_runtime.vision_score_scene import ACTION_DIM,action_groups,Scene,features,options
    scene=Scene("field",bars=((454,192,23),(510,250,60)))
    pool=options(scene,("move_up","move_down","move_left","move_right","skill_6","skill_8","mouse_right","flask","dodge"))
    x,a=features(np.zeros((576,960,3),np.uint8),scene,pool,[.06]*96,None)
    policy=ScorePolicy(tmp_path,len(x),ACTION_DIM,group_by=action_groups,seed=17,aim_index=-1)
    for _ in range(16):
        policy.weights[:]=policy.rng.normal(0,.3,policy.weights.shape)
        adv=policy.rng.uniform(-.25,.25,len(a)).astype(np.float32)
        distribution=policy.probabilities(x,a,adv)
        assert abs(float(distribution.sum())-1)<1.e-12
        assert 0<=policy.choose(x,a,adv)<len(a)


def test_alternative_aim_counts_do_not_dilute_learned_direction_or_other_actions(tmp_path):
    from play_runtime.vision_score_scene import ACTION_DIM,action_groups,Scene,features,options
    def distribution(extra,sign):
        scene=Scene("field",bars=((515,175,50),),motion=extra)
        choices=options(scene,("dodge","mouse_right","flask","move_up"))
        x,a=features(np.zeros((576,960,3),np.uint8),scene,choices,[0.]*96,None)
        policy=ScorePolicy(tmp_path,len(x),ACTION_DIM,group_by=action_groups,seed=4,aim_index=-1)
        scores=np.where(a[:,-1],sign*.22,0.)
        p=policy.probabilities(x,a,scores)
        policy.aim_index=None
        baseline=policy.probabilities(x,a,scores)
        assert np.isclose(p.sum(),1.) and np.all(p>0)
        for keys in {o.keys for o in choices}:
            selection=[o.keys==keys for o in choices]
            np.testing.assert_allclose(p[selection].sum(),baseline[selection].sum(),atol=1.e-6)
        targeted=a[:,-1]>0
        shots=["mouse_right"in c.keys for c in choices]
        return p[targeted].sum()/p[shots].sum()
    extra=((540,141),(545,210),(552,168),(467,234))
    for direction in (-1,1):
        np.testing.assert_allclose(distribution((),direction),distribution(extra,direction),atol=.002)
    assert distribution(extra,1)>.5>distribution(extra,-1)


def test_bow_aim_learns_relative_reward_and_preserves_movement_and_exploration(tmp_path):
    from play_runtime.vision_score_policy import CombatValue
    names = ("mouse_right", "mouse_right", "move_left+mouse_right", "move_left+mouse_right", "dodge", "wait")
    aligned = np.array([True, False, True, False, False, False])
    base = np.array([.05, .15, .10, .20, .30, .20])
    memory = CombatValue(tmp_path / "decisions.jsonl")
    np.testing.assert_array_equal(memory.bow_aim_probabilities(base, names, aligned), base)
    for sign in (1., -1.):
        for is_aimed in (True, False):
            key = "mouse_right", is_aimed
            memory.counts[key] = 120
            memory.sums[key] = 60 * sign * (1 if is_aimed else -1)
        p = memory.bow_aim_probabilities(base, names, aligned)
        np.testing.assert_allclose([p[:2].sum(), p[2:4].sum(), *p[4:]], [.2, .3, .3, .2])
        assert (p[0] > p[1]) == (sign > 0)
        assert (p[2] > p[3]) == (sign > 0)
        assert np.all(p > 0) and np.isclose(p.sum(), 1.)
    masked = base.copy()
    masked[0], masked[1] = 0., .2
    np.testing.assert_array_equal(memory.bow_aim_probabilities(masked, names, aligned)[:2], masked[:2])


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


def test_roll_gain_is_learnt_from_observed_motion_and_never_adjusts_active_evasion(tmp_path):
    class Surface:
        def gain(self,delta):
            return delta[0]
    actions=np.array([[0,0,0,0,1,-.2,0.,.3],
                      [0,0,0,0,1, .2,0.,.3],
                      [0,0,0,0,0, .2,0.,.3]],np.float32)
    s=np.array([1.,.94,.11],np.float32)
    for sign in (-1,1):
        policy=ScorePolicy(tmp_path,3,8,seed=35,movement=slice(0,4),duration=7,roll=4)
        policy.set_surface(Surface())
        np.testing.assert_allclose(policy.values(s,actions),0.)
        for _ in range(20):
            for j,d in enumerate((-sign,sign)):
                policy.update(s,actions[j],0.,s-[0.,d*.24,0.],actions)
        policy.set_surface(Surface())
        q=policy.values(s,actions)
        assert sign*(q[1]-q[0])>.4 and q[2]==0.
        assert all(row[2]==0 for row in policy.replay)
        policy.distance_enabled=False
        np.testing.assert_allclose(policy.values(s,actions),0.)


def test_position_head_is_cumulative_without_extra_replay_rewards(tmp_path):
    p=ScorePolicy(tmp_path,3,4,seed=3,movement=slice(0,4))
    actions=np.eye(4,dtype=np.float32)
    for i in range(40):
        p.update([1.,.8,0.],actions[1],0.,[1.,.6,0.],actions)
        p.update([1.,.6,0.],actions[0],0.,[1.,.8,0.],actions)
    assert sum(row[2] for row in p.replay)==0.
    p.save()
    q=ScorePolicy(tmp_path,3,4,seed=1,movement=slice(0,4))
    np.testing.assert_allclose(p.probabilities([1.,.7,0.],actions),q.probabilities([1.,.7,0.],actions))
    assert q.distance.samples == p.distance.samples == 80
