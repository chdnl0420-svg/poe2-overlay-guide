from threading import Event

import numpy as np
import pytest

from play_runtime.vision_score_scene import Option,pure_features,encode_visual_state,pure_action_groups
from play_runtime.vision_score_policy import ScorePolicy


def fixture_choices():
    frame=np.full((576,960,3),60,np.uint8)
    opts=[Option("wait"),Option("click",point=(440,180),label="first"),Option("click",point=(440,180),label="other")]
    return encode_visual_state(frame,zone_kind="hideout"),pure_features(frame,opts)


def test_archived_entry_requires_bound_input_and_an_independent_live_area_observation():
    from tools.reviewed_outcomes import verify_entry
    first=dict(event="decision",source="score_policy",session="s",action="click/ring",
               point=[512,330],duration=.58,capture_to_ack_ms=400,visual="a",labels=["ring"],
               ack=True,reason="",instance="HideoutA:1",screen="hideout",captured=5.,t=65.4)
    result=dict(first,event="result",t=66.8)
    arrival=dict(first,action="wait",instance="MapMeadow:12",screen="field",visual="b",life=.9,
                 point=[],labels=[],captured=6.5,t=66.9,ack=False,reason="prediction_stale")
    second=dict(arrival,ack=True,reason="",visual="c",captured=7.5,t=67.9)
    rows=[first,result,arrival,second]
    assert verify_entry(rows)
    pending=dict(arrival,captured=7.2,t=67.6,visual="d")
    assert verify_entry([first,result,arrival,pending,second])
    assert not verify_entry([first,result,arrival,dict(pending,captured=7.6,t=68.),second])
    for i,k,v in ((0,"point",[430,292]),(0,"action","click/device"),(0,"ack",False),
                  (0,"labels",[]),(1,"visual","x"),(2,"session","other"),(2,"life",0.),
                  (2,"instance","MapOther:2"),(2,"ack",True),(2,"visual","c"),(2,"captured",5.1),
                  (3,"captured",10.),(3,"screen","hideout"),(3,"ack",False),(3,"t",88.)):
        damaged=[r.copy() for r in rows]
        damaged[i][k]=v
        assert not verify_entry(damaged)


def test_entry_requires_archived_terminal_state_and_the_selected_portal_vector():
    import hashlib
    import io
    from tools.reviewed_outcomes import _verify_vector
    states=np.zeros((3,172),np.float32)
    states[1,98]=states[2,96]=states[2,3]=1.
    following=np.zeros_like(states)
    following[0]=states[1]
    actions=np.zeros((3,43),np.float32)
    actions[1,[2,21]]=1.
    actions[1,38]=.29
    choices=actions[1:2].copy()
    sizes=np.array([1,0,0])
    def check():
        out=io.BytesIO()
        np.savez(out,states=states,following=following,actions=actions,choices=choices,sizes=sizes)
        return _verify_vector(out.getvalue(),1,prior,after,entry=True)
    def digest(i):
        return hashlib.sha256(states[i,:96].tobytes()).hexdigest()[:16]
    prior=dict(visual=digest(1),offered=1,point=[480,264],duration=.58)
    after=dict(visual=digest(2))
    assert check()[0]=="ring"
    for array,ix in ((choices,(0,2)),(actions,(1,21)),(states,(2,11)),(following,(1,1)),(states,(1,53))):
        array[ix]+=1.
        with pytest.raises(ValueError):
            check()
        array[ix]-=1.
    prior["point"][0]+=1
    with pytest.raises(ValueError):
        check()


def test_online_outcomes_reverse_overconfident_choices_only_in_observed_context(tmp_path):
    from play_runtime.vision_choice_model import ChoiceHead
    x,_=fixture_choices()
    opts=[Option("play",keys=(key,),duration=.58) for key in ("move_left","move_right")]
    actions=pure_features(np.zeros((576,960,3),np.uint8),opts)
    labels=["",""]
    for selected in range(2):
        p=ScorePolicy(tmp_path/str(selected),1440,256,seed=12)
        p.set_choice_head(ChoiceHead.learn([(x,actions,labels,selected,1.)],[],[],Event()))
        p.begin_guided_replay()
        p.pretrained=True
        assert p.choice_distribution(x,actions,labels)[selected]>.99
        for _ in range(6):
            p.update(x,actions[selected],-2.5,x,actions,online=True)
        assert p.choice_distribution(x,actions,labels)[selected]<.5
        other=x.copy()
        other[:1008]+=1.
        assert p.choice_distribution(other,actions,labels)[selected]>.99
        p.begin_area()
        assert p.choice_distribution(x,actions,labels)[selected]>.99
        for _ in range(6):
            p.update(x,actions[selected],-2.5,x,actions,online=True)
        assert p.choice_distribution(x,actions,labels)[selected]<.5
        for _ in range(12):
            p.update(x,actions[selected],3.,x,actions,online=True)
        assert p.choice_distribution(x,actions,labels)[selected]>.5
        assert np.isfinite(p.choice_distribution(x,actions,labels)).all()


@pytest.mark.parametrize("target",["device","stash","ring"])
def test_online_feedback_follows_a_single_observation_across_small_camera_shifts(tmp_path,target):
    from play_runtime.vision_choice_model import ChoiceHead
    state,_=fixture_choices()
    frame=np.full((576,960,3),60,np.uint8)
    def options(*xs):
        return pure_features(frame,[Option("wait")]+[Option("click",point=(x,190),label=target) for x in xs])
    values=options(444)
    labels=["",target]
    p=ScorePolicy(tmp_path,1440,256,seed=12)
    p.set_choice_head(ChoiceHead.learn([(state,values,labels,1,1.)],[],[],Event(),version=2))
    for _ in range(6):
        p.update(state,values[1],-2.,state,values,online=True,label=target,unique_target=True)
    def verdict(x,*points):
        return p.choice_distribution(x,options(*points),[""]+[target]*len(points))[0]
    assert verdict(state,445)>.9 and verdict(state,458)>.9
    assert verdict(state,445,452)<.1 and verdict(state,775)<.1
    changed=state.copy()
    changed[:1008]+=.5
    assert verdict(changed,445)<.1
    changed=state.copy()
    changed[-3]=1.
    assert verdict(changed,445)<.1
    assert verdict(changed,444)<.1
    p.begin_area()
    for _ in range(6):
        p.update(state,values[1],-2.,state,values,online=True,label=target,unique_target=False)
    assert verdict(state,445)<.1
    assert verdict(state,444)>.9


def test_same_pixels_learn_different_outcomes_without_priority_or_order_bias(tmp_path):
    from play_runtime.vision_choice_model import ChoiceHead
    state,options=fixture_choices()
    assert np.array_equal(options[1],options[2])
    stop=Event()
    labels=["","device","ring"]
    for target in (1,2):
        rows=[(state,options,labels,target,1.2)]
        head=ChoiceHead.learn(rows,[],[],stop)
        policy=ScorePolicy(tmp_path/str(target),1440,256,group_by=pure_action_groups,seed=65)
        policy.set_choice_head(head)
        original=policy.choice_distribution(state,options,labels)
        assert np.isfinite(original).all() and original.sum()==pytest.approx(1.)
        assert original.argmax()==target
        flip=policy.choice_distribution(state,options,["","ring","device"])
        np.testing.assert_allclose(original,flip[[0,2,1]])
        policy.save()
        restored=ScorePolicy(tmp_path/str(target),1440,256,group_by=pure_action_groups,seed=65)
        np.testing.assert_allclose(original,restored.choice_distribution(state,options,labels))
        with pytest.raises(ValueError):
            restored.choose(state,options)
        field=encode_visual_state(np.zeros((576,960,3),np.uint8),zone_kind="field")
        np.testing.assert_allclose(restored.choice_distribution(field,options,labels),
                                   restored.probabilities(field,options))


@pytest.mark.parametrize("panel,version",[("stash",1),("waypoint",1),("death",2)])
def test_unseen_panel_can_adapt_without_changing_other_domains(tmp_path,panel,version):
    from play_runtime.vision_choice_model import ChoiceHead
    p=ScorePolicy(tmp_path,1440,256,seed=42)
    x,m=fixture_choices()
    p.set_choice_head(ChoiceHead.learn([(x,m,["","ring","device"],2,1.)],[],[],Event(),version=version))
    other=encode_visual_state(np.zeros((576,960,3),np.uint8),zone_kind=panel)
    labels=["","close"]
    choices=m[:2]
    p.pretrained=True
    initial=p.choice_distribution(other,choices,labels)
    for _ in range(6):
        p.update(other,m[0],-1.,other,choices,online=True)
    assert p.choice_distribution(other,choices,labels)[0]<initial[0]/2
    assert p.choice_distribution(x,m,["","ring","device"]).argmax()==2


def test_verified_outcomes_also_affect_the_visited_field_and_terminal_corrections(tmp_path):
    from play_runtime.vision_choice_model import ChoiceHead
    p=ScorePolicy(tmp_path,1440,256,seed=43)
    x,m=fixture_choices()
    p.set_choice_head(ChoiceHead.learn([(x,m,["","ring","device"],2,1.)],[],[],Event(),version=2))
    frame=np.full((576,960,3),80,np.uint8)
    field=encode_visual_state(frame,zone_kind="field")
    options=pure_features(frame,[Option("play",keys=(k,)) for k in ("move_up","move_down")])
    labels=["",""]
    p.pretrained=True
    before=p.choice_distribution(field,options,labels)
    chosen=int(np.argmax(before))
    p.update(field,options[chosen],2.,field,options,online=True)
    assert p.choice_distribution(field,options,labels)[chosen]>before[chosen]
    assert len(p.observations)==1
    assert p.correct_terminal(*p.replay[-1][:2],-12.)
    assert p.choice_distribution(field,options,labels)[chosen]<.05
    p.begin_area()
    assert not p.observations


def test_online_feedback_is_independent_of_unseen_panel_value_origin(tmp_path,monkeypatch):
    from play_runtime.vision_choice_model import ChoiceHead
    p=ScorePolicy(tmp_path,1440,256,seed=42)
    x,m=fixture_choices()
    p.set_choice_head(ChoiceHead.learn([(x,m,["","ring","device"],2,1.)],[],[],Event(),version=2))
    panel=encode_visual_state(np.zeros((576,960,3),np.uint8),zone_kind="stash")
    labels=["","close"]
    p.observations.extend([(panel,m[0],"",-1.48,False)]*12)
    def observe(origin):
        monkeypatch.setattr(p,"values",lambda *args:np.array([-.2,-1.6])+origin)
        return p.choice_distribution(panel,m[:2],labels)
    initial=observe(0.)
    np.testing.assert_allclose(initial,observe(-12.))
    np.testing.assert_allclose(initial,observe(12.))
    assert initial[0]<initial[1]


def test_identical_extra_candidates_do_not_reduce_the_learned_class_mass(tmp_path):
    from play_runtime.vision_choice_model import ChoiceHead
    x,m=fixture_choices()
    p=ScorePolicy(tmp_path,1440,256,seed=3)
    p.set_choice_head(ChoiceHead.learn([(x,m,["","ring","device"],2,1.)],[],[],Event()))
    single=p.choice_distribution(x,m,["","unread","close"])
    duplicate=p.choice_distribution(x,m[[0,1,1,2]],["","unread","unread","close"])
    assert single[1]==pytest.approx(duplicate[1]+duplicate[2],rel=1.e-7)
    np.testing.assert_allclose(single[[0,2]],duplicate[[0,3]])


def test_key_choice_is_conditioned_on_view_not_global_reward_or_masked_chat_pixels():
    from play_runtime.vision_choice_model import ChoiceHead
    frame=np.full((576,960,3),70,np.uint8)
    x=encode_visual_state(frame,zone_kind="hideout")
    actions=pure_features(frame,[Option("play",keys=(key,))for key in ("move_left","move_right")])
    for chosen in range(2):
        head=ChoiceHead.learn([(x,actions,["",""],chosen,.9)],[],[],Event(),version=2)
        known=head.logits(x,actions,["",""])
        assert known.argmax()==chosen
        novel=encode_visual_state(255-frame,zone_kind="hideout")
        scores=head.logits(novel,actions,["",""])
        assert scores[0]==pytest.approx(scores[1],abs=1.e-7)
        privacy=frame.copy()
        privacy[230:495,:384]=0
        masked=encode_visual_state(privacy,zone_kind="hideout")
        np.testing.assert_allclose(known,head.logits(masked,actions,["",""]),atol=1.e-6)


def test_counterexample_only_teaches_from_the_measured_outcome():
    from play_runtime.vision_choice_model import ChoiceHead
    state,options=fixture_choices()
    zero=np.zeros_like(options[1])
    zero[2]=1.
    near=zero.copy()
    far=zero.copy()
    far[21]=-.7
    for label in ("device","stash"):
        for target,wrong in [(near,far),(far,near)]:
            head=ChoiceHead.learn([(state,np.stack((options[0],target)),["",label],1,1.)],
                                  [(label,wrong[21:23],-1.)],[],Event())
            def score_for(point):
                logits=head.logits(state,np.stack((options[0],point)),["",label])
                return logits[1]-logits[0]
            assert score_for(target)>score_for(wrong)


def test_scoped_visual_comparisons_do_not_rank_unrelated_objects():
    from play_runtime.vision_choice_model import ChoiceHead
    state,options=fixture_choices()
    example=(state,options,["","device","ring"],1,.4)
    frame=np.full((576,960,3),70,np.uint8)
    frame[175:186,435:446]=198
    m=pure_features(frame,[Option("click",label="node",point=pt) for pt in ((440,180),(240,210))])
    comparison=(m,["node","node"],0,1.5)
    old=ChoiceHead.learn([example],[],[comparison],Event(),version=2)
    assert np.ptp(old.logits(state,m,["unread"]*2))>0
    head=ChoiceHead.learn([example],[],[comparison],Event(),version=3,observed_returns=[2.])
    restored=ChoiceHead.unpack(head.packed())
    assert restored.version==3
    assert np.ptp(restored.logits(state,m,["unread"]*2))==0
    assert np.argmax(restored.logits(state,m,["node"]*2))==0
    assert np.argmax(restored.logits(state,m[::-1],["node"]*2))==1
    full=ChoiceHead.learn([(*example[:-1],2.)],[],[],Event(),version=2)
    np.testing.assert_allclose(restored.value,full.value)
    for invalid in (None,[],[0.],[np.inf],[.2],[1.,1.]):
        with pytest.raises(ValueError):
            ChoiceHead.learn([example],[],[],Event(),version=3,observed_returns=invalid)


def test_invalid_or_canceled_choice_learning_cannot_generate_policy():
    from play_runtime.vision_choice_model import ChoiceHead
    state,options=fixture_choices()
    stop=Event()
    with pytest.raises(ValueError):
        ChoiceHead.learn([(state,options,["","stash"],1,2.)],[],[],stop)
    stop.set()
    with pytest.raises(InterruptedError):
        ChoiceHead.learn([(state,options,["","device","ring"],1,1.)],[],[],stop)


def test_legacy_transfer_requires_two_outcomes_and_uninterrupted_identity():
    from tools.reviewed_outcomes import verify_insertion
    from copy import deepcopy
    def sample(t,action,tags):
        return dict(event="decision",source="score_policy",screen="atlas",session="test",
                    instance="HideoutA:1",action=action,ack=True,visual=str(t),captured=t,t=t+.1,capture_to_ack_ms=100,
                    signals=["selected","atlas",*tags],reason="")
    rows=[sample(1,"transfer/stone",[]),sample(2,"wait",["occupied"]),
          sample(2.6,"hover/unread",["occupied","inserted"])]
    assert verify_insertion(rows)
    before_ack=deepcopy(rows)
    before_ack[0].update(t=1.8,capture_to_ack_ms=800)
    before_ack[1].update(captured=1.2,t=1.9,capture_to_ack_ms=700)
    assert not verify_insertion(before_ack)
    missing=deepcopy(rows)
    missing[0].pop("capture_to_ack_ms")
    assert not verify_insertion(missing)
    for i,change in ((0,dict(ack=False)),(1,dict(action="click/close")),(2,dict(session="other")),
                     (1,dict(instance="HideoutA:2")),(2,dict(captured=5.)),
                     (2,dict(signals=["occupied"])),(2,dict(visual=rows[1]["visual"]))):
        damaged=deepcopy(rows)
        damaged[i].update(change)
        assert not verify_insertion(damaged)


def test_archived_markers_teach_appearance_only_never_enable_a_click_or_alter_role_values():
    from play_runtime.vision_choice_model import ChoiceHead
    from play_runtime.vision_score_scene import Scene,Target,guided_options,inventory_boundary
    state,options=fixture_choices()
    example=(state,options,["","device","ring"],1,1.)
    points=((395,168),(609,191))
    image=np.full((576,960,3),65,np.uint8)
    image[186:196,604:614]=185
    actions=pure_features(image,[Option("click",label="node",point=pt) for pt in points])
    extra=(actions,["node"]*2,1,1.5)
    plain=ChoiceHead.learn([example],[],[],Event())
    trained=ChoiceHead.learn([example],[],[extra],Event())
    np.testing.assert_array_equal(trained.value,plain.value)
    assert not np.array_equal(trained.marker,plain.marker)
    view=Scene("atlas",tuple(Target("node",pt)for pt in points),frame=image,
               inventory_left=inventory_boundary(960,576))
    offered=guided_options(view,())
    assert points[1] not in [x.point for x in offered]


def test_verified_run_reads_approved_weights_and_only_updates_a_separate_copy(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_choice_model import ChoiceHead
    import hashlib
    source=tmp_path/"trial"
    model=ScorePolicy(source,1440,256,seed=32)
    x,m=fixture_choices()
    labels=["","ring","device"]
    model.set_choice_head(ChoiceHead.learn([(x,m,labels,2,1.)],[],[],Event()))
    model.save()
    old=model.path.read_bytes()
    sig=hashlib.sha256(old).hexdigest()
    live=tmp_path/"training"/"score_rl"
    live.mkdir(parents=True)
    initial=live/model.path.name
    initial.write_bytes(b"protected")
    copy=ScoreRun.reviewed_copy(live,model.path,sig)
    assert copy.choice_distribution(x,m,labels).argmax()==2
    copy.update(x,m[2],1.,None,None,online=True)
    copy.save()
    assert copy.path.is_file() and copy.path not in (model.path,initial)
    assert initial.read_bytes()==b"protected" and model.path.read_bytes()==old
    with pytest.raises(ValueError):
        ScoreRun.reviewed_copy(live,model.path,"0"*64)


def test_supplementary_proof_detects_replacement_or_untrusted_path(tmp_path):
    import json
    import hashlib
    from tools.reviewed_outcomes import verify_sources
    path=tmp_path/"evidence"
    path.mkdir()
    entry=dict(basis="observed_change",archive="historical.npz",session="source",split="training",row=1,index=1)
    checks={}
    for f in ("historical.npz","decisions.jsonl"):
        (path/f).write_bytes(b"profile")
        checks[f]=hashlib.sha256(b"profile").hexdigest()
    idx=path/"sources.json"
    def metadata():
        idx.write_text(json.dumps(dict(schema=1,sources=[entry],checksums=checks)))
        return {"sources.json":hashlib.sha256(idx.read_bytes()).hexdigest()}
    approved=metadata()
    verify_sources(tmp_path,approved)
    (path/"historical.npz").write_bytes(b"other")
    with pytest.raises(ValueError):
        verify_sources(tmp_path,approved)
    entry["archive"]="../historical.npz"
    with pytest.raises(ValueError):
        verify_sources(tmp_path,metadata())
