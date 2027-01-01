import json
from threading import Event

import numpy as np
import pytest


def test_rejection_continues_on_another_candidate_and_keeps_unresolved_cases(tmp_path):
    from play_runtime.offline_review import run_cycle
    calls=[]
    def attempt(name,folder):
        calls.append(name)
        return {"failed":["old:device","old:node"] if name=="first" else ["old:node"],
                "tested":3,"model":"a"*64}
    args=(tmp_path,"c"*64,("first","second"),attempt,Event())
    result=run_cycle(*args)
    assert calls==["first","second"]
    assert result["stage"]=="needs_evidence" and not result["activated"]
    assert result["best"]["failed"]==["old:node"]
    assert result["attempts"][0]["failed"]==["old:device","old:node"]
    assert run_cycle(*args)==result
    assert len(calls)==2
    run_cycle(tmp_path,"d"*64,("first","second"),attempt,Event())
    assert len(calls)==4


def test_interrupted_cycle_resumes_without_repeating_finished_work(tmp_path):
    from play_runtime.offline_review import run_cycle
    calls=[]
    cancel=Event()
    def attempt(name,folder):
        calls.append(name)
        return {"failed":["old:stone"] if name=="first" else [],"tested":3,"model":"a"*64}
    def stop_after_save(status):
        if status["attempts"]==1:
            cancel.set()
    args=(tmp_path,"d"*64,("first","second"),attempt)
    assert run_cycle(*args,cancel,publish=stop_after_save)["stage"]=="stopped"
    assert calls==["first"]
    assert run_cycle(*args,cancel)["stage"]=="stopped"
    result=run_cycle(*args,Event())
    assert calls==["first","second"] and result["stage"]=="review_passed"
    assert not result["activated"]


def test_candidate_exception_does_not_hide_the_failed_case_or_prevent_recovery(tmp_path):
    from play_runtime.offline_review import run_cycle
    def attempt(name,folder):
        if name=="bad":
            raise ValueError("invalid replay")
        return {"failed":["old:stash"],"tested":2,"model":"a"*64}
    result=run_cycle(tmp_path,"e"*64,("bad","good"),attempt,Event())
    assert result["stage"]=="incomplete"
    assert len(result["attempts"])==2 and result["attempts"][0]["error"]=="ValueError"
    assert result["best"]["tested"]==2
    calls=[]
    def retry(name,folder):
        calls.append(name)
        return {"failed":[],"tested":2,"model":"c"*64}
    assert run_cycle(tmp_path,"e"*64,("bad","good"),retry,Event())["stage"]=="review_passed"
    assert calls==["bad"]


def test_ties_and_mismatched_recordings_never_pass():
    from play_runtime.offline_review import evaluate
    class Model:
        def probabilities(self,x,options):
            return np.array([.5,.5])
    trial={"id":"old:device","target":0,"avoid":False,"state":np.zeros(2),"options":np.eye(2)}
    assert evaluate(Model(),[trial])["failed"]==["old:device"]
    assert evaluate(Model(),[dict(trial,avoid=True)])["failed"]==["old:device"]
    with pytest.raises(ValueError):
        evaluate(Model(),[trial,trial])
    with pytest.raises(ValueError):
        evaluate(Model(),[])


def test_observed_identity_separates_matching_pixels_and_responds_to_opposite_feedback():
    from play_runtime.offline_review import observed_features, fit_preferences
    from play_runtime.vision_score_scene import Option,pure_features
    frame=np.full((576,960,3),55,np.uint8)
    actions=[Option("click",point=(448,210),label=name) for name in ("device","ring")]
    base=pure_features(frame,actions)
    np.testing.assert_array_equal(*base)
    distinct=observed_features(base,["device","ring"])
    assert not np.array_equal(*distinct)
    for index in (0,1):
        x=np.ones(4,dtype=np.float32)
        sample={"key":"example","index":index,"labels":["device","ring"]}
        w=fit_preferences([(sample,x,base,base[index])],{"example":1.4},Event())
        assert (distinct@w).argmax()==index
        assert (observed_features(base,["ring","device"])@w).argmax()!=index
    with pytest.raises(ValueError):
        observed_features(base,["device"])


def test_locked_cases_require_the_original_row_action_and_session():
    from play_runtime.offline_review import locked_trials
    row=dict(sample="s1",sid="v",actual=1,label="node",actions=[["wait","wait",[]],["node","click",[93,112]]])
    expected=dict(sample="s1",session="v",name="node",given=1,expected_result="reach")
    states=np.zeros((1,1440))
    features=np.zeros((2,256))
    trials=locked_trials([row],states,features,[expected])
    assert len(trials)==1 and trials[0]["labels"]==["wait","node"]
    for change in (dict(sample="missing"),dict(session="x"),dict(given=0),dict(name="stash"),dict(expected_result="pass")):
        with pytest.raises(ValueError):
            locked_trials([row],states,features,[dict(expected,**change)])
    with pytest.raises(ValueError):
        locked_trials([row],states,features,[expected,expected])


def test_recovery_checkpoint_is_bound_to_its_plan_and_does_not_authorize_input(tmp_path):
    from play_runtime.offline_review import run_cycle, summary
    def attempt(name,folder):
        return {"failed":["old:node"],"tested":3,"model":"a"*64}
    out=run_cycle(tmp_path,"b"*64,("a","b"),attempt,Event())
    assert summary(out)["remaining"]==1
    assert summary(out)["stage"]=="needs_evidence"
    assert summary(out)["activated"] is False
    with pytest.raises(ValueError):
        run_cycle(tmp_path,"b"*64,("c",),attempt,Event())


def test_cached_model_and_audit_must_still_exist_and_match(tmp_path):
    import hashlib
    from play_runtime.offline_review import run_cycle
    calls=[]
    def attempt(name,folder):
        calls.append(name)
        folder.mkdir()
        (folder/"preferences.npz").write_bytes(b"candidate")
        return dict(tested=2,failed=["held/test"],artifact="preferences.npz",
                    model=hashlib.sha256(b"candidate").hexdigest())
    args=(tmp_path,"7"*64,["a","b"],attempt,Event())
    state=run_cycle(*args)
    first=tmp_path/("7"*64)/state["attempts"][0]["run"]
    (first/"preferences.npz").write_bytes(b"corrupt")
    updated=run_cycle(*args)
    assert calls==["a","b","a"]
    assert updated["stage"]=="needs_evidence" and not updated["activated"]
    assert updated["attempts"][-1]["run"]!=first.name
    assert run_cycle(*args)==updated


def test_failed_candidate_is_not_a_license_to_start_or_to_replay_the_same_error_forever(tmp_path):
    from play_runtime.offline_review import run_cycle,summary
    def attempt(name,folder):
        if name=="broken":
            raise RuntimeError
        return dict(tested=2,failed=[],model="c"*64)
    args=tmp_path,"1"*64,["broken","good"],attempt,Event()
    outcome=summary(run_cycle(*args))
    assert outcome["next"]=="resume_review" and outcome["stage"]=="incomplete"
    assert not outcome.get("verified_policy")
    assert not outcome["activated"]


def test_cancel_during_last_trial_cannot_turn_into_a_pass_on_restart(tmp_path):
    from play_runtime.offline_review import run_cycle
    cancel=Event()
    def attempt(name,folder):
        cancel.set()
        return dict(tested=1,failed=[],model="c"*64)
    args=tmp_path,"2"*64,["interrupted"]
    stopped=run_cycle(*args,attempt,cancel)
    assert stopped["best"] is None and not stopped["attempts"] and stopped["stage"]=="stopped"
    resumed=run_cycle(*args,lambda *a: dict(tested=1,failed=["miss"]),Event())
    assert resumed["stage"]=="needs_evidence"


def test_recoverable_error_after_a_permanent_error_gets_retried_even_after_perfect_result(tmp_path):
    from play_runtime.offline_review import run_cycle
    calls=[]
    def trial(name,folder):
        calls.append(name)
        if name=="permanent" or name=="once" and calls.count(name)==1:
            raise ValueError
        return dict(tested=1,failed=[],model="d"*64)
    args=tmp_path,"f"*64,["permanent","once","perfect"],trial,Event()
    assert run_cycle(*args)["stage"]=="incomplete"
    assert run_cycle(*args)["stage"]=="incomplete"
    assert calls==["permanent","once","perfect","permanent","once"]


def test_only_a_complete_reproducible_score_policy_can_pass_the_gate(tmp_path,monkeypatch):
    import hashlib
    from play_runtime import offline_review as review
    root=tmp_path/"training"
    folder=tmp_path/"guide_studies"/"local"
    folder.mkdir(parents=True)
    study={"policy":"a"*64,"game":[1,2],"reward":"b"*64,
           "episodes":[dict(split="validation",records=[dict(step="open_device",request_id="x")])]}
    source=folder/"check.json"
    source.write_text(json.dumps(study))
    plan={"reviews":["check.json"],"checksums":{"check.json":hashlib.sha256(source.read_bytes()).hexdigest()}}
    payload=json.dumps(plan).encode()
    (folder/"offline-review.json").write_bytes(payload)
    fp=hashlib.sha256(payload).hexdigest()
    review.register_request(root,"local",fp)
    monkeypatch.setattr(review,"read_controls",lambda *a: ("a"*64,[{"id":"archive/device/y"}]))
    def attempt(name,path):
        artifact="candidate/score_policy_v1.npz"
        (path/"candidate").mkdir(parents=True)
        (path/artifact).write_bytes(b"policy")
        return dict(tested=2,archive_total=1,archive_passed=1,held_total=1,held_passed=1,
                    cases={"archive/device/y":{"correct":True},"held/open_device/x":{"correct":True}},
                    simulation=dict(tested=200,passed=200,repeats=100,counts={"archive/device/y":100,"held/open_device/x":100}),
                    failed=[],artifact=artifact,source="check.json",reward="b"*64,
                    model=hashlib.sha256(b"policy").hexdigest())
    result=review.run_cycle(root/"offline_reviews",review._identity(fp),["feedback-1"],attempt,Event())
    report=review.summary(result)
    assert review.valid_pass(root,report)
    review.publish_status(root/"offline_review.json",report)
    approved=review.reviewed_policy(root)
    assert approved==(root/"offline_reviews"/report["identity"]/result["best"]["run"]/"candidate"/"score_policy_v1.npz")
    assert approved.read_bytes()==b"policy"
    for field in ("identity","passed","verified_policy","verified_reward","archive_total"):
        assert not review.valid_pass(root,dict(report,**{field:None}))
    directory=root/"offline_reviews"/report["identity"]/result["best"]["run"]
    (directory/"result.json").write_bytes(b"{}")
    assert not review.valid_pass(root,report)
    with pytest.raises(ValueError):
        review.reviewed_policy(root)


def test_different_supply_context_is_only_used_for_the_authenticated_training_episode(tmp_path):
    import hashlib
    from play_runtime.offline_review import training_contexts
    contents=json.dumps(dict(zone="HideoutA:1",kind="hideout",need_supply=True,supplied=False)).encode()
    key=hashlib.sha256(contents).hexdigest()
    path=tmp_path/"contexts"/(key+".json")
    path.parent.mkdir()
    path.write_bytes(contents)
    group=dict(split="training",progress=key,records=[dict(request_id="a"*32)])
    hold=dict(split="validation",records=[dict(request_id="b"*32)])
    out=training_contexts(tmp_path,[group,hold],"HideoutA:1")
    assert set(out)=={"a"*32} and out["a"*32]["need_waystone_supply"]
    with pytest.raises(ValueError):
        training_contexts(tmp_path,[group,dict(hold,progress=key)],"HideoutA:1")
    with pytest.raises(ValueError):
        training_contexts(tmp_path,[group],"HideoutB:1")
    path.write_bytes(contents+b" ")
    with pytest.raises(ValueError):
        training_contexts(tmp_path,[group],"HideoutA:1")


def test_next_work_is_derived_from_verified_training_only_and_preserves_failures():
    from play_runtime.offline_review import _coverage,diagnose,review_notice
    rows=[dict(labels=["","node","node"],index=2,key="n",split="training"),
          dict(labels=["","stash"],index=1,key="s",split="training")]
    cases={
        "a":dict(correct=False,reason="different_action",label="stone"),
        "b":dict(correct=False,reason="same_label",label="node"),
        "c":dict(correct=False,reason="incorrect_target",label="stash"),
        "d":dict(correct=True,reason="",label="stone"),
    }
    work=diagnose(cases,_coverage(rows,{"n":1.2,"s":2.}))
    from play_runtime.offline_review import summary
    first=dict(cases=cases,failed=["a","b","c"],tested=4,support={"s":"stash"})
    second=dict(support={"s":"stash","n":"node"})
    joined=summary(dict(stage="needs_evidence",identity="e"*64,attempts=[first,second,second],best=first))
    assert joined["work"]==work
    assert [(r["label"],r["next"],r["support"])for r in work]==[
        ("stone","missing_outcome",0),("node","distinguish_choices",1),("stash","verify_counterexamples",1)]
    assert all(r["failures"]==1 for r in work)
    text=review_notice(dict(work=work,archive_passed=9,archive_total=12,held_passed=2,held_total=2,remaining=3))
    assert all(t in text for t in ("경로석","지도 지점","보관함","9/12","2/2"))
    with pytest.raises(ValueError):
        _coverage(rows+[dict(rows[0],split="validation")],{"n":1.2})


def test_a_perfect_diagnostic_never_hides_a_policy_failure_or_ends_policy_review(tmp_path):
    import hashlib
    from play_runtime.offline_review import run_cycle,summary,review_notice
    calls=[]
    def candidate(name,folder):
        calls.append(name)
        diagnostic=name=="debug"
        artifact="preferences.npz" if diagnostic else "candidate/score_policy_v1.npz"
        path=folder/artifact
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode())
        failed=[] if diagnostic else ["archive/stash/1"]
        return dict(tested=3,failed=failed,archive_total=2,archive_passed=2-len(failed),held_total=1,held_passed=1,
                    model=hashlib.sha256(path.read_bytes()).hexdigest(),artifact=artifact,
                    cases={"archive/stash/1":dict(label="stash",correct=diagnostic,reason="incorrect_target")})
    args=(tmp_path,"8"*64,["debug","policy"],candidate,Event())
    result=run_cycle(*args,require_artifact=True)
    assert calls==["debug","policy"]
    assert result["best"]["method"]=="policy" and result["stage"]=="needs_evidence"
    assert run_cycle(*args,require_artifact=True)==result
    assert calls==["debug","policy"]
    report=summary(result)
    assert report["passed"]==2 and report["diagnostic"]["passed"]==3 and not report["verified_policy"]
    notice=review_notice(report)
    assert "진단" in notice and "3/3" in notice and "실전 후보" in notice


def test_perfect_top_choice_but_repeated_wrong_input_never_unlocks_or_skips_next_candidate(tmp_path):
    from play_runtime.offline_review import evaluate,simulate_choices,run_cycle,summary
    class Model:
        def __init__(self,stable):
            self.i=0
            self.stable=stable
        def probabilities(self,x,actions):
            return np.array([.9,.1])
        def choose(self,x,actions):
            self.i+=1
            return int(not self.stable and self.i%10==0)
    tests=[dict(id="archive/stash/x",target=1,avoid=True,state=np.zeros(2),
                labels=["wait","stash"],options=np.eye(2))]
    def attempt(name,folder):
        model=Model(name=="stable")
        score=evaluate(model,tests)
        assert not score["failed"]
        score["simulation"]=simulate_choices(model,tests,Event())
        return score
    result=run_cycle(tmp_path,"a"*64,["variable","stable"],attempt,Event())
    assert result["attempts"][0]["simulation"]["passed"]==90
    assert len(result["attempts"])==2 and result["best"]["method"]=="stable"
    assert summary(result)["simulation"]["passed"]==100
    failed=run_cycle(tmp_path,"b"*64,["variable"],attempt,Event())
    assert failed["stage"]=="needs_evidence" and not failed["activated"]
    assert summary(failed)["passed"]==1 and summary(failed)["remaining"]==1


def test_supplemented_study_cannot_pass_from_an_earlier_unaugmented_policy(tmp_path):
    from play_runtime.offline_review import run_cycle
    methods=["baseline","feedback-1","observed-1"]
    def trial(method,path):
        return dict(tested=1,failed=["wrong"] if method=="observed-1" else [])
    result=run_cycle(tmp_path,"3"*64,methods,trial,Event(),require_observed=True)
    assert [v["method"] for v in result["attempts"]]==methods
    assert result["stage"]=="needs_evidence" and result["best"]["method"]=="observed-1"
    assert run_cycle(tmp_path,"3"*64,methods,trial,Event(),require_observed=True)==result


def test_supplement_rejects_a_different_sample_from_a_held_session(tmp_path):
    from play_runtime.offline_review import _reserved_sessions
    from tools.reviewed_outcomes import reviewed_outcomes
    import hashlib
    plan=dict(controls="control.json",reviews=["study.json"],checksums={})
    def add(name,record):
        p=tmp_path/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text(json.dumps(record))
        plan["checksums"][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    add("control.json",{"baseline":{"records":[dict(session="frozen",sample="c")]}})
    add("recordings/held/evidence.json",dict(request_id="held",series="series",session_id="original"))
    add("study.json",dict(game=[1,2,3],episodes=[dict(split="validation",session_id="outer",
        records=[dict(request_id="held",session="inner",sha256=plan["checksums"]["evidence.json"])])]))
    record=dict(schema=1,sources=[dict(split="training",session="original",sample="new")])
    add("evidence/sources.json",record)
    blocked=_reserved_sessions(tmp_path,plan)
    assert {"frozen","c","held","outer","inner","series","original"}<=blocked
    with pytest.raises(ValueError,match="held out"):
        reviewed_outcomes(tmp_path,plan["checksums"],blocked,Event())


def test_verified_choice_training_tracks_outcomes_and_preserves_encoder(tmp_path):
    from play_runtime.offline_review import train_choices
    from play_runtime.vision_score_policy import ScorePolicy
    x=np.ones(4,np.float32)
    options=np.eye(3,dtype=np.float32)
    model=ScorePolicy(tmp_path,4,3,seed=3,hidden_dim=6)
    encoder=model.encoder.copy()
    for idx in (1,2):
        row=dict(key="receipt",split="training",index=idx)
        train_choices(model,[(row,x,options,options[idx])],{"receipt":1.},Event())
        assert model.probabilities(x,options).argmax()==idx
        assert np.array_equal(encoder,model.encoder)
    model.save()
    restored=ScorePolicy(tmp_path,4,3,seed=3,hidden_dim=6)
    assert restored.probabilities(x,options).argmax()==2
    with pytest.raises(ValueError):
        train_choices(model,[(dict(row,split="validation"),x,options,options[2])],{"receipt":1.},Event())
