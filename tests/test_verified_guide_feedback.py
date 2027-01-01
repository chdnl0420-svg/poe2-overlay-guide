import hashlib
import json

import cv2
import numpy as np
import pytest


def recording(root):
    key="b"*32
    bucket=root/key
    bucket.mkdir()
    item=dict(version=1,source="guide_computer_use_demo",autonomous=False,step="move_up",
              input="press_key",key="W",holdMs=180,zone="HideoutA:1",request_id=key,series=key,
              observed=19.9,issued=20.,completed=20.25,released=20221,outcome="needs_review",
              game=[1,2,10.],created_at=200.)
    for phase,name,stamp in (("before","before.png",19.5),("proof","observed.png",19.9),("after","after.png",20.6)):
        raw=np.zeros((576,960,3),np.uint8)
        raw[35:41,125:170]=int(stamp*5)
        data=cv2.imencode(".png",raw)[1].tobytes()
        (bucket/name).write_bytes(data)
        item[phase]=dict(file=name,sha256=hashlib.sha256(data).hexdigest(),cursor=[400,201],captured=stamp)
    (bucket/"evidence.json").write_text(json.dumps(item))
    return bucket,item


def test_only_actual_matching_inputs_can_be_replayed(tmp_path):
    from tools.verified_guide_feedback import proof
    folder,row=recording(tmp_path)
    digest=lambda:hashlib.sha256((folder/"evidence.json").read_bytes()).hexdigest()
    original=digest()
    check=proof(folder,original)
    with pytest.raises(ValueError):
        proof(folder,"0"*64)
    assert check.row["released"]==20221 and len(check.digests)==6
    assert check.frame.shape==(576,960,3)
    for change in (dict(outcome="unverified"),dict(autonomous=True),dict(key="S"),dict(released=1),
                   dict(observed=19.),dict(ctrl=True),dict(source="other"),dict(issued=22.),dict(game=None),
                   dict(released=19995),dict(released=20100),
                   dict(after=dict(row["after"],cursor=[501,50])),dict(before=dict(row["before"],file="../x"))):
        (folder/"evidence.json").write_text(json.dumps(dict(row,**change)))
        with pytest.raises(ValueError):
            proof(folder,digest())
    (folder/"evidence.json").write_text(json.dumps(row))
    (folder/"observed.png").write_bytes(b"changed")
    with pytest.raises(ValueError):
        proof(folder,original)


def test_stationary_external_cursor_is_not_a_wasd_target(tmp_path):
    from tools.verified_guide_feedback import proof
    folder,row=recording(tmp_path)
    for field in ("before","proof","after"):
        row[field]["cursor"]=[1034,-18]
    def inspect():
        source=folder/"evidence.json"
        source.write_text(json.dumps(row))
        return proof(folder,hashlib.sha256(source.read_bytes()).hexdigest())
    assert inspect().row["input"]=="press_key"
    row["after"]["cursor"]=[1034,-19]
    with pytest.raises(ValueError):
        inspect()
    row["after"]["cursor"]=[1034,-18]
    row.update(input="mouse_curve",step="point_device",point=[434,185],outcome="pointed")
    row.pop("key")
    row["after"]["cursor"]=[434,185]
    with pytest.raises(ValueError):
        inspect()
    row["after"]["cursor"]=[1034,-18]
    row.update(input="click",step="open_device",point=[1034,-18],button="left",clicks=1,outcome="atlas")
    with pytest.raises(ValueError):
        inspect()


def test_no_duplicate_actions_or_screen_leakage_into_validation():
    from tools.verified_guide_feedback import check_split
    from types import SimpleNamespace
    def event(key,series,hashes):
        return SimpleNamespace(row=dict(request_id=key,series=series),digests=hashes)
    train=event("1","a",["A","B"])
    check_split([train],[event("2","b",["C","D"])])
    for test in (event("1","b",["C"]),event("2","a",["E"]),event("3","c",["B"])):
        with pytest.raises(ValueError):
            check_split([train],[test])
    with pytest.raises(ValueError):
        check_split([train,train],[event("2","b",["C"])])


def test_a_click_cannot_borrow_the_cursor_or_approval_of_another_session():
    from tools.verified_guide_feedback import paired
    original=dict(input="mouse_curve",point=[34,78],step="point_device",series="one",completed=44.,
                  zone="HideoutA:1",game=[1,4,33.],outcome="pointed")
    click=dict(input="click",point=[34,78],step="open_device",series="one",zone="HideoutA:1",
               game=[1,4,33.],before={"captured":50.},outcome="atlas")
    assert paired(original,click)
    assert not paired(dict(original,game=None),dict(click,game=None))
    for change in (dict(point=[33,78]),dict(step="point_close"),dict(game=[1,4,34.]),dict(series="two"),
                   dict(zone="HideoutB:1"),dict(completed=51.),dict(outcome="unverified")):
        assert not paired(dict(original,**change),click)


def test_incomplete_or_repeated_progress_is_not_a_positive_training_example():
    from tools.verified_guide_feedback import credited_rows
    evidence=[dict(key="m",step="move_up",source="hideout",destination="hideout",
                   zone="HideoutA:1",before=[("device",420,100)],after=[("device",420,150)],
                   shift=(0,50,50),raw_score=-1.2,issued=15.),
              dict(key="o",step="open_device",source="hideout",destination="atlas",
                   zone="HideoutA:1",target=("device",420,150),raw_score=1.2,issued=24.)]
    assert not credited_rows(evidence[:1])
    credit=credited_rows(evidence)
    assert credit["m"]>0 and credit["o"]>0
    assert abs(sum(credit.values())-1.2)<1e-6
    assert credited_rows(evidence+[dict(evidence[1],key="o2",issued=30.)])==credit
    assert not credited_rows([evidence[0],dict(evidence[1],destination="unknown")])
    assert "m" not in credited_rows([dict(evidence[0],episode="a"),dict(evidence[1],episode="b")])


def test_independent_demonstrations_count_once_each_without_mixing_travel_or_replaying_ids():
    from tools.verified_guide_feedback import credited_rows
    def click(episode,key,t):
        return dict(key=key,step="open_device",source="hideout",destination="atlas",
                    zone="HideoutA:1",target=("device",420,150),episode=episode,raw_score=1.2,issued=t)
    rows=[click("episode1","original",1.),click("episode1","same",4.),
          click("episode2","second",10.),click("episode1","again",12.)]
    assert credited_rows(rows)=={"original":1.2,"second":1.2}
    with pytest.raises(ValueError):
        credited_rows(rows+[click("episode3","original",16.)])


def test_brief_occlusion_preserves_only_verified_net_progress_not_the_hidden_steps():
    from tools.verified_guide_feedback import credited_rows
    def move(key,t,y,end,shift):
        targets=lambda a:[("device",480,a)] if a else []
        return dict(key=key,step="move_up",source="hideout",destination="hideout",zone="HideoutA:1",
                    before=targets(y),after=targets(end),shift=(0,shift,abs(shift)),raw_score=-1.,
                    episode="a",issued=t,continuous=True)
    a=move("approach",1,110,155,45)
    b=move("hidden",2,155,None,25)
    c=move("back",3,None,145,-35)
    click=dict(key="opened",step="open_device",source="hideout",destination="atlas",
               zone="HideoutA:1",target=("device",480,145),episode="a",raw_score=1.4,issued=4.,continuous=True)
    scores=credited_rows([a,b,c,click])
    assert set(scores)=={"approach","opened"} and abs(sum(scores.values())-1.4)<1e-6
    assert scores["approach"]==pytest.approx(1.4*35/154)
    for broken in (dict(b,continuous=False),dict(b,episode="b"),dict(b,shift=(30.,30.,42.4))):
        assert credited_rows([a,broken,c,click])=={"opened":1.4}
    with pytest.raises(ValueError):
        credited_rows([a,b,c,dict(click,split="validation")])


def test_verified_walk_gains_before_first_marker_only_after_bound_arrival():
    from tools.verified_guide_feedback import credited_rows
    marker=lambda y:[("device",480,y)] if y else []
    def walk(n,before,after,shift):
        return dict(key=str(n),issued=n,step="move_up",source="hideout",destination="hideout",
                    before=marker(before),after=marker(after),shift=(0.,shift,abs(shift)),zone="A",
                    raw_score=2.,episode="one",continuous=n>1,game=[1,2,3])
    first=walk(1,None,None,60.)
    reveal=walk(2,None,120,50.)
    approach=walk(3,120,165,45.)
    click=dict(key="open",step="open_device",source="hideout",destination="atlas",zone="A",
               target=("device",480,165),episode="one",raw_score=2.,issued=4.,continuous=True,game=[1,2,3])
    assert not credited_rows([first,reveal,approach])
    score=credited_rows([first,reveal,approach,click])
    assert all(score.get(key,0)>0 for key in ("1","2","3","open"))
    assert sum(score.values())==pytest.approx(2.)
    loss=walk(3,120,None,60.)
    back=walk(4,None,165,-15.)
    interrupted=credited_rows([first,reveal,loss,back,dict(click,issued=5.)])
    assert set(interrupted)=={"1","2","open"}
    assert sum(interrupted.values())==pytest.approx(2.)
    for bad in (dict(reveal,continuous=False),dict(first,game=[2,1,3]),dict(first,shift=(0.,0.,0.)),
                dict(first,shift=(0.,-60.,60.))):
        rows=[first,bad] if bad["key"]=="2" else [bad,reveal]
        assert "1" not in credited_rows(rows+[approach,click])


def test_archived_positive_cannot_teach_a_misopened_stash_or_replace_an_existing_checkpoint(monkeypatch,tmp_path):
    import cv2
    from tools import pretrain_pure_score_policy as prep
    from play_runtime import vision_score_scene as scene
    f=np.full((576,960,3),50,np.uint8)
    image=tmp_path/"sample.png"
    cv2.imwrite(str(image),f)
    checkpoint=tmp_path/"score_policy_v1.npz"
    checkpoint.write_bytes(b"existing")
    log=tmp_path/"history.jsonl"
    data=dict(actions=["click/stash"],cursor=[.31,.34],api_score=1.5,kind="hideout",
              before_path=str(image),after_path=str(image))
    log.write_text(json.dumps(data)+"\n")
    monkeypatch.setattr(scene,"personal_stash_visible",lambda f:False)
    with pytest.raises(ValueError):
        prep.bootstrap_pure_policy(tmp_path,scored_files=[log],epochs=1)
    assert checkpoint.read_bytes()==b"existing"
    assert prep.checked_panel_action(data["actions"],data["cursor"],.5,f,f,1.5) is None
    assert prep.checked_panel_action(["transfer/stone"],data["cursor"],.5,f,f,1.5) is None
    monkeypatch.setattr(scene,"personal_stash_visible",lambda frame:frame is not f)
    candidate=prep.checked_panel_action(data["actions"],data["cursor"],.5,f,f.copy(),1.5)
    assert candidate.label=="stash" and candidate.point==(298,196)


def test_pinned_reviews_and_offline_training_leave_the_active_model_untouched(tmp_path):
    from play_runtime.vision_score_scene import STATE_DIM,ACTION_DIM
    from play_runtime.vision_score_policy import ScorePolicy
    from tools.verified_guide_feedback import reviewed_study,train_copy
    plan=tmp_path/"plan.json"
    plan.write_text(json.dumps(dict(game=[1,2,3],episodes=[{"split":"training"}])))
    sha=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    fingerprint=sha(plan)
    assert reviewed_study(plan,fingerprint)["game"]==[1,2,3]
    plan.write_text("{}")
    with pytest.raises(ValueError):
        reviewed_study(plan,fingerprint)
    model=ScorePolicy(tmp_path/"existing",STATE_DIM,ACTION_DIM,seed=2)
    model.save()
    initial=sha(model.path)
    item=dict(key="e",source="hideout",destination="atlas",issued=32,step="open_device",
              raw_score=1.6,target=("device",512,228),episode="A",zone="HideoutNew:1",index=1)
    state=np.ones(STATE_DIM,dtype=np.float32)
    candidates=np.eye(2,ACTION_DIM,dtype=np.float32)
    training=[(item,state,candidates,candidates[1])]
    evaluation=[(dict(item,key="b",episode="B"),state*.8,candidates,candidates[1])]
    with pytest.raises(ValueError):
        train_copy(training,evaluation,model.path,tmp_path/"bad",1,expected="0"*64)
    with pytest.raises(ValueError):
        train_copy(training,training,model.path,tmp_path/"bad2",1,expected=initial)
    report=train_copy(training,evaluation,model.path,tmp_path/"study",2,expected=initial)
    assert report["activated"] is False
    assert report["updates_after"]==2 and report["updates_before"]==0
    assert report["sha256"]==sha(tmp_path/"study"/"candidate"/"score_policy_v1.npz")!=initial
    assert sha(model.path)==initial
